import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error as rmse
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from scripts.partB_eta_baseline import TARGET, training_mean_baseline
from src.features import CATEGORICAL, LEAKAGE, load_splits, model_pipeline
from src.paths import DATA, EXPERIMENTS, MODELS, REPORTS, SEED
from src.reporting import frame_table, markdown_table, sha256, write_report

SCORING = "neg_root_mean_squared_error"


def experiment(train, fit, validation, freq):
    folds = KFold(5, shuffle=True, random_state=SEED)
    rows = []
    candidates = []
    alphas = np.logspace(-4, 2, 8).tolist()
    specs = [
        ("Linear", LinearRegression(), True, {}),
        ("kNN", KNeighborsRegressor(), False, {"n_neighbors": list(range(3, 32, 2))}),
        ("Ridge", Ridge(), True, {"alpha": alphas}),
        ("Lasso", Lasso(max_iter=5000), True, {"alpha": alphas}),
        ("ElasticNet", ElasticNet(l1_ratio=.5, max_iter=5000), True, {"alpha": alphas}),
        ("Random forest", RandomForestRegressor(n_estimators=160, min_samples_leaf=10,
                                                 oob_score=True, random_state=SEED, n_jobs=2), False, {}),
        ("XGBoost", XGBRegressor(objective="reg:squarederror", random_state=SEED, n_jobs=2), False,
         {"n_estimators": [100, 180, 300], "max_depth": [2, 3, 4, 5],
          "learning_rate": [.035, .065, .1], "subsample": [.8, 1.]}),
    ]
    for name, estimator, linear, grid in specs:
        pipe = model_pipeline(estimator, freq, linear)
        if grid:
            params = {f"model__{k}": v for k, v in grid.items()}
            if name == "XGBoost":
                search = RandomizedSearchCV(pipe, params, n_iter=20, random_state=SEED,
                                            cv=folds, scoring=SCORING, refit=False)
            else:
                search = GridSearchCV(pipe, params, cv=folds, scoring=SCORING, refit=False)
            cv = search.fit(train, train[TARGET]).cv_results_
            configs = zip(cv["params"], -cv["mean_test_score"], cv["std_test_score"])
        else:
            score = -cross_val_score(pipe, train, train[TARGET], cv=folds, scoring=SCORING)
            configs = [({}, score.mean(), score.std())]
        for params, mean, std in configs:
            configured = clone(pipe).set_params(**params)
            val_model = clone(configured).fit(fit, fit[TARGET])
            row = dict(run_id=f"ETA-{len(rows)+1:03}", model=name, params_json=json.dumps(params),
                       cv_rmse_mean=mean, cv_rmse_std=std, val_rmse=rmse(validation[TARGET], val_model.predict(validation)),
                       notes="Train-only cross-validation and fixed ETA validation split")
            rows.append(row)
            candidates.append((row, configured, val_model))
        print(f"ETA search completed for {name}", flush=True)

    random_rows = [entry for entry in candidates if entry[0]["model"] == "XGBoost"]
    xgb_config = min(random_rows, key=lambda entry: entry[0]["cv_rmse_mean"])[1]
    transform = clone(xgb_config[:-1]).fit(fit, fit[TARGET])
    stopped = clone(xgb_config["model"]).set_params(n_estimators=700, early_stopping_rounds=25)
    stopped.fit(transform.transform(fit), fit[TARGET], eval_set=[(transform.transform(validation), validation[TARGET])],
                verbose=False)
    stopped_pipe = model_pipeline(clone(xgb_config["model"]).set_params(n_estimators=stopped.best_iteration + 1), freq)
    row = dict(run_id=f"ETA-{len(rows)+1:03}", model="XGBoost early stopping",
               params_json=json.dumps(stopped_pipe["model"].get_params()),
               cv_rmse_mean=np.nan, cv_rmse_std=np.nan,
               val_rmse=rmse(validation[TARGET], stopped.predict(transform.transform(validation))),
               notes="Fixed validation only. Iteration count selected before full training refit.")
    rows.append(row)
    candidates.append((row, stopped_pipe, None))
    return rows, candidates, stopped.best_iteration


def linear_report(train, freq, candidates):
    model = model_pipeline(LinearRegression(), freq, linear=True).fit(train, train[TARGET])
    design = model[:-1].transform(train)
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(train)), design]))
    assert rank == design.shape[1] + 1, (rank, design.shape[1] + 1)
    names = model["preprocess"].get_feature_names_out()
    encoder = model["preprocess"].named_transformers_["category"]["encode"]
    cat_info = dict(zip(CATEGORICAL, [values[0] for values in encoder.categories_]))
    coefficients = pd.Series(model["model"].coef_, index=names)
    largest = coefficients.reindex(coefficients.abs().nlargest(3).index)
    descriptions = []
    for name, minutes in largest.items():
        category = next((c for c in cat_info if name.startswith(c + "_")), None)
        meaning = (f"Difference versus {cat_info[category]} with other inputs fixed" if category else
                   "Change per training standard deviation with other inputs fixed")
        descriptions.append((name, f"{minutes:+.3f}", meaning))
    lasso = min((c for c in candidates if c[0]["model"] == "Lasso"), key=lambda c: c[0]["cv_rmse_mean"])
    lasso_fit = lasso[1].fit(train, train[TARGET])
    zero = names[lasso_fit["model"].coef_ == 0]
    print(f"Linear design rank {rank}/{design.shape[1]+1}. Lasso zero coefficients {len(zero)}.")
    return [
        f"Linear design rank with intercept **{rank}/{design.shape[1]+1}**. Linear-family encoders drop the first category.",
        markdown_table(["Feature", "Effect (minutes)", "Interpretation"], descriptions),
        f"Lasso set {len(zero)} coefficients exactly to zero ({', '.join(zero) or 'none'}). "
        "Its absolute-value penalty can push coefficients to zero, while the squared Ridge penalty shrinks them continuously. "
        "A zeroed dummy is treated like its baseline category.",
    ]


def segment_table(test, predicted, labels, name):
    values = pd.DataFrame({"group": labels, "actual": test[TARGET], "predicted": predicted})
    rows = []
    for segment, group in values.groupby("group", sort=False):
        residual = group.actual - group.predicted
        rows.append((segment, len(group), rmse(group.actual, group.predicted), residual.std()))
    return pd.DataFrame(rows, columns=[name, "Orders", "RMSE", "Residual SD"])


def main():
    start = time.perf_counter()
    train, test = load_splits()
    freq = train["restaurant_id"].value_counts().to_dict()
    fit, validation = train_test_split(train, test_size=.2, random_state=SEED)
    rows, candidates, best_iteration = experiment(train, fit, validation, freq)
    families = dict.fromkeys(row["model"] for row in rows)
    finalists = [min((entry for entry in candidates if entry[0]["model"] == family),
                     key=lambda entry: entry[0]["cv_rmse_mean"]) for family in families]
    winner, pipe, _ = min(finalists, key=lambda entry: entry[0]["val_rmse"])
    model = clone(pipe).fit(train, train[TARGET])
    model.validation_rmse_ = winner["val_rmse"]
    predicted = model.predict(test)
    _, baseline_rmse = training_mean_baseline(train, test)
    metrics = dict(test_rmse=rmse(test[TARGET], predicted), test_mae=mean_absolute_error(test[TARGET], predicted),
                   test_r2=r2_score(test[TARGET], predicted))
    improvement = 1 - metrics["test_rmse"] / baseline_rmse
    path = MODELS / "eta_pipeline.joblib"
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, path, compress=3)
    assert path.stat().st_size < 25_000_000
    np.testing.assert_allclose(joblib.load(path).predict(test.iloc[:5]), predicted[:5], atol=1e-9, rtol=0)
    log = pd.DataFrame([*rows, {**winner, "run_id": "FINAL", **metrics, "notes": "Refit on all training rows"}])
    log["data_version"] = sha256(DATA / "train.csv")
    log_columns = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std",
                   "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
    EXPERIMENTS.mkdir(exist_ok=True)
    log[log_columns].to_csv(EXPERIMENTS / "experiment_log.csv", index=False, lineterminator="\n")

    forest = next(entry[2] for entry in candidates if entry[0]["model"] == "Random forest")
    forest_estimator = forest["model"]
    x_val = forest[:-1].transform(validation)
    importance = permutation_importance(forest_estimator, x_val, validation[TARGET],
                                        scoring=SCORING, n_repeats=3, random_state=SEED)
    forest_names = forest["preprocess"].get_feature_names_out()
    impurity = pd.Series(forest_estimator.feature_importances_, index=forest_names).nlargest(5)
    permutation = pd.Series(importance.importances_mean, index=forest_names).nlargest(5)
    distance = pd.cut(test["distance_km"], [0, 3, 7, np.inf],
                      labels=["short (0–3 km)", "medium (>3–7 km)", "long (>7 km)"])
    by_distance = segment_table(test, predicted, distance.astype(object).fillna("distance missing"), "Distance")
    by_city = segment_table(test, predicted, test["city"], "City")
    distance_sd = by_distance.set_index("Distance")["Residual SD"]
    widening = distance_sd["long (>7 km)"] > distance_sd["short (0–3 km)"]
    worst = by_distance.sort_values("RMSE").iloc[-1]["Distance"]
    comparisons = log.loc[log["model"].isin(["kNN", "Ridge", "Lasso", "ElasticNet"]) & log.run_id.ne("FINAL")].copy()
    comparisons["CV parameters"] = comparisons["params_json"].map(lambda value: next(iter(json.loads(value).values())))
    cv_winners = comparisons.loc[comparisons.groupby("model").cv_rmse_mean.idxmin(), ["model", "CV parameters", "cv_rmse_mean"]]
    residual = test[TARGET] - predicted
    write_report(
        REPORTS / "partB_eta_model.md",
        "# Delivery-time regression",
        "The ETA is a point estimate of delivery_time_min at checkout. RMSE is measured in minutes and penalises large misses. "
        f"The training-mean baseline has test RMSE {baseline_rmse:.3f}. The target is a reduction of at least 30%.",
        f"Validation selected **{winner['model']}** ({winner['run_id']}). Test RMSE {metrics['test_rmse']:.3f}, "
        f"MAE {metrics['test_mae']:.3f} and R² {metrics['test_r2']:.4f}. The reduction is {improvement:.1%} "
        f"({'target met' if improvement >= .30 else 'target missed'}). A typical absolute miss is {metrics['test_mae']:.1f} minutes.",
        "## Features and leakage",
        markdown_table(["Column", "Decision", "Reason"], LEAKAGE),
        "Restaurant frequency uses all training IDs without labels. Imputation, scaling and category encoding are fitted within each fold. "
        "The fixed 80/20 ETA validation split is seeded at 42. XGBoost early stopping uses that split alone and no cross-validated model has early stopping.",
        *linear_report(train, freq, candidates),
        "## Cross-validation and tuning",
        f"The experiment log records {len(rows)} train-only runs and one FINAL evaluation. Grid search checks every k and penalty strength. "
        "Randomised search samples 20 XGBoost configurations. Cross-validation chooses the settings within each family. "
        "Fixed-split validation RMSE then compares those family winners and the separately early-stopped XGBoost candidate.",
        frame_table(cv_winners), frame_table(comparisons[["model", "CV parameters", "cv_rmse_mean", "cv_rmse_std"]]),
        "## Tree models",
        f"The forest out-of-bag R² is {forest_estimator.oob_score_:.4f}, validation R² is "
        f"{forest.score(validation, validation[TARGET]):.4f}, and descriptive test R² is {forest.score(test, test[TARGET]):.4f}. "
        f"XGBoost stopped with best zero-based iteration {best_iteration}.",
        frame_table(impurity.rename("Impurity importance").rename_axis("Feature").reset_index()),
        frame_table(permutation.rename("Validation permutation importance").rename_axis("Feature").reset_index()),
        "Impurity can reward frequently available split points, while permutation measures validation error when each input is scrambled. "
        "Correlated distance features can substitute for one another.",
        "## Errors and limitations",
        f"Residuals are actual minus predicted. Mean {residual.mean():.3f} minutes, sample SD {residual.std():.3f} minutes.",
        frame_table(by_city), frame_table(by_distance),
        f"Residuals {'spread more' if widening else 'do not spread more'} in the long-distance band than in the short band. "
        f"The least reliable distance segment is {worst}. Display a range where uncertainty is high. "
        "Synthetic data omits disruptions such as road closures and widespread restaurant outages.",
        f"Saved pipeline: {path.stat().st_size:,} bytes. SHA-256: `{sha256(path)}`. "
        "Only load joblib model files from a trusted source."
    )
    print(f"ETA {winner['model']}: test RMSE {metrics['test_rmse']:.3f}, improvement {improvement:.1%}, "
          f"artifact {path.stat().st_size:,} bytes ({time.perf_counter()-start:.0f}s).")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
