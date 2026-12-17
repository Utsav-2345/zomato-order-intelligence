import json

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, make_scorer, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits
from xgboost import DMatrix, XGBClassifier

from src.features import LEAKAGE, load_splits, model_pipeline, preprocessing
from src.paths import MODELS, REPORTS, SEED
from src.reporting import frame_table, markdown_table, sha256, write_report
from src.risk import compare_risk, cost_sweep, threshold_metrics

TARGET = "cancelled"


def approaches(freq, weight):
    transform = preprocessing(freq, linear=True)
    return {
        "Logistic": model_pipeline(LogisticRegression(max_iter=1000), freq, linear=True),
        "Weighted logistic": model_pipeline(LogisticRegression(class_weight="balanced", max_iter=1000), freq, linear=True),
        "SMOTE logistic": SamplingPipeline([*transform.steps, ("smote", SMOTE(random_state=SEED)),
                                            ("model", LogisticRegression(max_iter=1000))]),
        "Weighted forest": model_pipeline(RandomForestClassifier(n_estimators=160, min_samples_leaf=15,
                                                                   class_weight="balanced", random_state=SEED,
                                                                   n_jobs=2), freq),
        "Weighted XGBoost": model_pipeline(XGBClassifier(n_estimators=180, max_depth=3, learning_rate=.04,
                                                          subsample=.9, scale_pos_weight=weight, n_jobs=2,
                                                          random_state=SEED), freq),
    }


def cross_validate_models(models, train, folds):
    score = dict(precision=make_scorer(precision_score, zero_division=0),
                 recall=make_scorer(recall_score, zero_division=0), F1="f1",
                 PR_AUC="average_precision", ROC_AUC="roc_auc")
    rows = []
    for name, model in models.items():
        result = cross_validate(model, train, train[TARGET], cv=folds, scoring=score)
        rows.append({"model": name, **{key: result[f"test_{key}"].mean() for key in score},
                     "PR_AUC_SD": result["test_PR_AUC"].std()})
        print(f"Cancellation CV completed for {name}", flush=True)
    return pd.DataFrame(rows).sort_values("PR_AUC", ascending=False)


def logistic_checks(models, train, test):
    rows = []
    examples = pd.DataFrame({"order_id": test.order_id.head(5), "actual": test[TARGET].head(5)})
    for name in ("Logistic", "Weighted logistic"):
        model = clone(models[name]).fit(train, train[TARGET])
        probability = model.predict_proba(test)[:, 1]
        result = threshold_metrics(test[TARGET], probability, .5)
        tp, fp, fn = (result[key] for key in ("TP", "FP", "FN"))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        np.testing.assert_allclose([precision, recall, f1], [result["precision"], result["recall"], result["f1"]])
        examples[name + " probability"] = probability[:5]
        examples[name + " class"] = model.predict(test.iloc[:5])
        rows.append({"model": name, **result})
    print("Hand precision, recall and F1 assertions passed.")
    return pd.DataFrame(rows), examples


def tree_checks(train, test, freq):
    rows = []
    for name, params in [("Unpruned", {}), ("Pruned", {"max_depth": 4, "min_samples_leaf": 40})]:
        tree = model_pipeline(DecisionTreeClassifier(random_state=SEED, **params), freq).fit(train, train[TARGET])
        train_ap = average_precision_score(train[TARGET], tree.predict_proba(train)[:, 1])
        test_ap = average_precision_score(test[TARGET], tree.predict_proba(test)[:, 1])
        rows.append((name, train_ap, test_ap, train_ap - test_ap))
    shares = train[TARGET].value_counts(normalize=True).to_numpy()
    gini = 1 - np.square(shares).sum()
    np.testing.assert_allclose(gini, tree["model"].tree_.impurity[0], atol=1e-9, rtol=0)
    rules = export_text(tree["model"], feature_names=list(tree["preprocess"].get_feature_names_out()))
    print(f"Root Gini assertion passed ({gini:.6f}).")
    return pd.DataFrame(rows, columns=["Tree", "Train PR-AUC", "Test PR-AUC", "Gap"]), gini, rules


def shap_report(model, test):
    design = model[:-1].transform(test)
    estimator = model["model"]
    margins = estimator.predict(design, output_margin=True)
    try:
        explainer = shap.TreeExplainer(estimator)
        values = explainer.shap_values(design)
        base = float(np.asarray(explainer.expected_value).item())
        engine = "SHAP TreeExplainer"
    except ImportError:
        contributions = estimator.get_booster().predict(DMatrix(design), pred_contribs=True)
        values = contributions[:, :-1]
        base = float(contributions[0, -1])
        np.testing.assert_allclose(contributions[:, -1], base, atol=1e-6, rtol=0)
        engine = "XGBoost's exact Tree SHAP because the SHAP native extension could not load"
    names = model["preprocess"].get_feature_names_out()
    importance = pd.Series(np.abs(values).mean(axis=0), index=names).nlargest(5)
    risk_order = np.argsort(margins)
    local = []
    prose = []
    probability = estimator.predict_proba(design)[:, 1]
    for label, i in zip(("Highest", "Median", "Lowest"), (risk_order[-1], risk_order[len(risk_order)//2], risk_order[0])):
        reconstructed = base + values[i].sum()
        np.testing.assert_allclose(reconstructed, margins[i], atol=1e-4, rtol=0)
        top = np.argsort(-abs(values[i]))[:3]
        contributions = ", ".join(f"{names[j]} {values[i, j]:+.5f}" for j in top)
        local.append((label, test.iloc[i].order_id, f"{probability[i]:.5f}", f"{base:.5f}", contributions,
                      f"{reconstructed:.5f}", f"{margins[i]:.5f}"))
        leading = top[0]
        direction = "raises" if values[i, leading] > 0 else "lowers"
        prose.append(f"Order {test.iloc[i].order_id} is in the {label.lower()} risk example. "
                     f"Its {names[leading].replace('_', ' ')} signal {direction} the model's estimated cancellation risk most.")
    print("SHAP additivity assertions passed for all three orders.")
    return engine, frame_table(importance.rename("Mean absolute SHAP").rename_axis("Feature").reset_index()), local, prose


def main():
    train, test = load_splits()
    y, y_test = train[TARGET], test[TARGET]
    freq = train["restaurant_id"].value_counts().to_dict()
    weight = y.eq(0).sum() / y.eq(1).sum()
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = approaches(freq, weight)
    comparison = cross_validate_models(models, train, folds)
    winner = comparison.iloc[0]["model"]
    near = comparison.iloc[0]["PR_AUC"] - comparison.iloc[1]["PR_AUC"] < comparison.iloc[0]["PR_AUC_SD"]
    chosen = models[winner]
    oof = cross_val_predict(chosen, train, y, cv=folds, method="predict_proba")[:, 1]
    sweep, threshold = cost_sweep(y, oof)
    higher = sweep[(sweep.threshold > threshold) & ((sweep.FP + sweep.TP) <= (oof >= threshold).sum() / 3)]
    if higher.empty:
        higher = sweep[sweep.threshold > threshold]
    human_threshold = float(higher.sort_values(["cost_per_1000", "threshold"]).threshold.iloc[0]) if len(higher) else 1.
    path = MODELS / "cancel_threshold.json"
    MODELS.mkdir(exist_ok=True)
    path.write_text(json.dumps({"threshold": threshold, "human_threshold": human_threshold}, indent=2) + "\n",
                    encoding="utf-8")
    model = clone(chosen).fit(train, y)
    probability = model.predict_proba(test)[:, 1]
    heldout = pd.DataFrame([compare_risk(y_test, probability, value) for value in (threshold, .5)])
    model_path = MODELS / "cancel_pipeline.joblib"
    joblib.dump(model, model_path, compress=3)
    assert model_path.stat().st_size < 25_000_000

    leak_cols = ["refund_issued", "delivery_time_min"]
    leak = LogisticRegression().fit(train[leak_cols], y)
    leak_roc = roc_auc_score(y_test, leak.predict_proba(test[leak_cols])[:, 1])
    logistic, examples = logistic_checks(models, train, test)
    trees, gini, rules = tree_checks(train, test, freq)
    xgb = model if winner == "Weighted XGBoost" else clone(models["Weighted XGBoost"]).fit(train, y)
    engine, shap_global, shap_local, interpretations = shap_report(xgb, test)
    counts = pd.DataFrame([("Train", y.eq(0).sum(), y.eq(1).sum()), ("Test", y_test.eq(0).sum(), y_test.eq(1).sum())],
                          columns=["Split", "Completed", "Cancelled"])
    print(f"Cancellation {winner}: test PR-AUC {heldout.iloc[0].PR_AUC:.5f}, threshold {threshold:.2f}, "
          f"cost INR {heldout.iloc[0].cost_per_1000:,.2f}/1000.")
    write_report(
        REPORTS / "partB_cancel_risk.md",
        "# Cancellation-risk modelling",
        "A positive label means that the order was cancelled. The model supports proactive confirmation before dispatch.",
        frame_table(counts),
        f"Never-cancelled dummy accuracy is {1-y_test.mean():.5f}. No-skill PR-AUC equals prevalence ({y_test.mean():.5f}). "
        "Accuracy is dominated by completed orders and ROC-AUC can hide the number of false alarms in a large negative class. "
        "Average precision summarises the precision–recall curve and measures how efficiently the model finds the rare cancellations.",
        f"Demonstration only: using delivery_time_min and refund_issued gives test ROC-AUC {leak_roc:.5f}. "
        "Both are downstream outcomes and are removed before modelling.",
        markdown_table(["Column", "Decision", "Reason"], LEAKAGE),
        "## Logistic predictions at 0.50",
        frame_table(logistic), frame_table(examples),
        "Class columns apply the default decision rule. Probability columns retain the ranking signal. "
        "Precision, recall and F1 computed from TP, FP and FN match the library values.",
        "## Model choice",
        frame_table(comparison),
        f"**{winner}** won by mean PR-AUC across five shuffled stratified training folds. "
        + ("The top two are within one fold standard deviation, so the lead is uncertain. " if near else
           "The top two means are separated by at least one fold standard deviation. ")
        + "SMOTE runs inside each training fold via the imbalanced-learn pipeline.",
        "## Pruning",
        frame_table(trees),
        f"The root impurity is {gini:.8f} by hand and in scikit-learn. "
        f"Pruning changes the train–test gap from {trees.iloc[0].Gap:.5f} to {trees.iloc[1].Gap:.5f}.",
        f"```text\n{rules.rstrip()}\n```",
        "## Operating threshold",
        f"Each missing cancellation costs INR 120 and each false alarm costs INR 15. "
        f"The training out-of-fold minimum occurs at **{threshold:.2f}**, with the lower threshold breaking ties. "
        f"The cost sweep also supplies the human-call cutoff {human_threshold:.2f}. "
        "The latter minimises sweep cost among higher cutoffs within a third of the primary alert volume, when feasible.",
        "Held-out comparison\n\n" + frame_table(heldout),
        "Out-of-fold sweep (cost in INR per 1,000 orders)\n\n" + frame_table(sweep),
        "## Tree SHAP",
        f"Contributions explain XGBoost's log-odds margin via {engine}. The three reconstructed margins agree within 0.0001.",
        shap_global,
        markdown_table(["Risk", "Order", "Probability", "Base margin", "Top signed contributions",
                        "Reconstructed margin", "Raw margin"], shap_local),
        *interpretations,
        f"Saved pipeline: {model_path.stat().st_size:,} bytes. SHA-256: `{sha256(model_path)}`."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
