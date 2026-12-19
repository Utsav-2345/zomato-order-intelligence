import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, mean_absolute_error, r2_score, root_mean_squared_error

from mlops.drift import compare, shift
from src.features import RAW_FEATURES, load_splits
from src.paths import DATA, DOCS, MODELS, REPORTS
from src.reporting import frame_table, markdown_table, sha256, write_report
from src.risk import FN_COST, FP_COST, compare_risk

PRIVACY = {
    "orders.csv": {
        "Direct identifier": "order_id, customer_id",
        "Quasi-identifier": "restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, payment_mode",
        "Non-identifying": "weather, promo_used, delivery_time_min, cancelled, refund_issued",
    },
    "restaurants.csv": {"Quasi-identifier": "restaurant_id", "Non-identifying": "cuisine, rating, avg_prep_min, price_tier"},
    "customers.csv": {
        "Direct identifier": "customer_id",
        "Quasi-identifier": "city, monthly_orders, avg_order_value_inr, promo_share, late_night_share",
    },
    "anomaly_truth.csv": {"Direct identifier": "order_id"},
    "interactions.csv": {"Direct identifier": "user_id", "Quasi-identifier": "restaurant_id", "Non-identifying": "rating"},
    "tickets.csv": {"Direct identifier": "ticket_id", "Quasi-identifier": "text", "Non-identifying": "category"},
    "help_center.json": {"Non-identifying": "doc_id, text"},
    "golden_set.json": {"Non-identifying": "question, expected_doc_id"},
}


def fairness(test, probabilities, threshold):
    rows = []
    for city, data in test.assign(flag=probabilities >= threshold).groupby("city"):
        tn, fp, fn, tp = confusion_matrix(data.cancelled, data.flag, labels=[0, 1]).ravel()
        rows.append((city, len(data), fn + tp, data.flag.mean(), tp / max(tp+fn, 1),
                     fp / max(fp+tn, 1), tp / max(fp+tp, 1)))
    return pd.DataFrame(rows, columns=["City", "Orders", "Positives", "Selection rate", "TPR", "FPR", "Precision"])


def privacy_report():
    rows = []
    for file, groups in PRIVACY.items():
        fields = (list(pd.read_csv(DATA / file, nrows=0).columns) if file.endswith(".csv")
                  else list(json.loads((DATA / file).read_text(encoding="utf-8"))[0]))
        reverse = {name: group for group, fields in groups.items() for name in fields.split(", ")}
        assert set(fields) == set(reverse), (file, fields, reverse)
        rows.extend((file, name, reverse[name]) for name in fields)
    return markdown_table(["Source", "Column or JSON key", "Classification"], rows)


def oversight(probability, y, threshold, human_cutoff):
    volume = []
    for name, mask, action in [
        (f"p < {threshold:.2f}", probability < threshold, "No action"),
        (f"{threshold:.2f} ≤ p < {human_cutoff:.2f}",
         (probability >= threshold) & (probability < human_cutoff), "Proactive confirmation message"),
        (f"p ≥ {human_cutoff:.2f}", probability >= human_cutoff, "Human support call"),
    ]:
        if action == "No action":
            cost = int(y[mask].sum()) * FN_COST * 1000 / len(y)
            detail = f"Missed cancellations at INR {FN_COST} each"
        else:
            cost = int((y[mask] == 0).sum()) * FP_COST * 1000 / len(y)
            detail = f"False alerts at INR {FP_COST} each under the shared cost model"
        volume.append((name, action, 1000 * mask.mean(), cost, detail))
    return pd.DataFrame(volume, columns=["Band", "Intervention", "Orders per 1,000", "Proxy INR per 1,000", "Cost implication"])


def cards(train, test, eta, cancel, etas, probs, cutoff, city_table):
    eta_rows = []
    for city, frame in test.assign(prediction=etas).groupby("city"):
        eta_rows.append((city, len(frame), root_mean_squared_error(frame.delivery_time_min, frame.prediction)))
    all_eta = root_mean_squared_error(test.delivery_time_min, etas)
    write_report(
        DOCS / "model_card_eta.md",
        "# ETA model card",
        f"Model **{type(eta['model']).__name__}**. Version `{sha256(MODELS / 'eta_pipeline.joblib')[:12]}`.",
        "## Intended use\n\nEstimate delivery time at checkout with contemporaneous kitchen and rider estimates.",
        f"## Training data\n\n{len(train):,} synthetic training orders and {len(test):,} held-out orders. "
        "Preprocessing is part of the saved pipeline.",
        f"## Metrics\n\nTest RMSE {all_eta:.5f} minutes. MAE {mean_absolute_error(test.delivery_time_min, etas):.5f} minutes. "
        f"R² {r2_score(test.delivery_time_min, etas):.5f}.",
        frame_table(pd.DataFrame(eta_rows, columns=["City", "Orders", "RMSE minutes"])),
        "## Limitations and ethics\n\nMissing sensor data weakens estimates. Validate that upstream prep time and rider load "
        "are available at scoring. Display uncertainty and avoid using ETA to adjudicate worker performance. "
        "The synthetic results do not establish real-world performance.",
    )
    risk = compare_risk(test.cancelled, probs, cutoff)
    write_report(
        DOCS / "model_card_cancel_risk.md",
        "# Cancellation-risk model card",
        f"Model **{type(cancel['model']).__name__}**. Version `{sha256(MODELS / 'cancel_pipeline.joblib')[:12]}`.",
        "## Intended use\n\nPrioritise proactive confirmation and human review for orders with elevated risk.",
        f"## Training data\n\n{len(train):,} synthetic training orders and {len(test):,} held-out orders. "
        f"Training positives {train.cancelled.sum():,}. The operating cutoff comes from training out-of-fold cost.",
        f"## Metrics\n\nTest PR-AUC {risk['PR_AUC']:.5f}. At threshold {cutoff:.2f}, "
        f"precision {risk['precision']:.5f}, recall {risk['recall']:.5f}, and cost INR {risk['cost_per_1000']:.2f} per 1,000 orders.",
        frame_table(city_table),
        "## Limitations and ethics\n\nScores are model estimates and may be poorly calibrated. City-level positives are few. "
        "Monitor false alarms, validate costs on live outcomes and require staff judgement before intervening. "
        "Never automatically deny service from this score.",
    )


def main():
    train, test = load_splits()
    eta = joblib.load(MODELS / "eta_pipeline.joblib")
    cancel = joblib.load(MODELS / "cancel_pipeline.joblib")
    thresholds = json.loads((MODELS / "cancel_threshold.json").read_text(encoding="utf-8"))
    threshold, human = thresholds["threshold"], thresholds["human_threshold"]
    etas, probs = eta.predict(test), cancel.predict_proba(test)[:, 1]
    city = fairness(test, probs, threshold)
    parity = city["Selection rate"].max() - city["Selection rate"].min()
    opportunity = city.TPR.max() - city.TPR.min()
    ratio = city["Selection rate"].min() / city["Selection rate"].max() if city["Selection rate"].max() else 1.
    shifted, changed = shift(test)
    regular_drift, shifted_drift = compare(train, test), compare(train, shifted)
    assert shifted_drift.set_index("Feature").loc["distance_km", "PSI"] > .2
    assert regular_drift.PSI.max() <= .2
    cards(train, test, eta, cancel, etas, probs, threshold, city)
    write_report(
        REPORTS / "partE_serving_and_responsible_ai.md",
        "# Serving and responsible AI",
        "The FastAPI service loads both pipelines once and uses their fitted training transformations. "
        "The assistant uses the evaluated local index and threshold. The verification log records API parity, the release gates "
        "and local latency.",
        markdown_table(["Operation", "Method and path"], [
            ("Welcome", "GET /"), ("Health", "GET /health"), ("Metadata", "GET /info"),
            ("ETA", "POST /predict/eta"), ("Cancel risk", "POST /predict/cancel-risk"), ("Support", "POST /support/ask"),
        ]),
        f"The ETA and cancellation request exposes {len(RAW_FEATURES)} order-time features. "
        "ETA log confidence is a bounded relative-error proxy from fixed validation RMSE. "
        "Cancellation log confidence is the score mass assigned to the action class and may be uncalibrated. "
        "The support log keeps only the refusal outcome.",
        "## Drift",
        "PSI uses reference quantiles with duplicate edges removed and extends the first and last bins to infinity. "
        "For numeric features the KS tests omit missing values. Weather PSI preserves missingness as a category.",
        f"Training weather missing {train.weather.isna().sum()}. Test weather missing {test.weather.isna().sum()}. "
        f"The shift adds 4 km to present distances and relabels {changed} weather rows to reach "
        f"{shifted.weather.eq('heavy_rain').sum()}/{len(shifted)} heavy-rain rows.",
        "### Train versus held-out test",
        frame_table(regular_drift.fillna("—")),
        "### Train versus shifted test",
        frame_table(shifted_drift.fillna("—")),
        "Investigate significant PSI on a model input over two consecutive batches once acquisition and sample size checks pass. "
        "Retrain only when held-out performance or operating cost has degraded, then re-run the release and city checks.",
        "## Fairness by city",
        frame_table(city),
        f"Demographic parity difference **{parity:.5f}**. Equal-opportunity difference **{opportunity:.5f}**. "
        f"Selection ratio **{ratio:.5f}** ({'flagged below 0.80' if ratio < .80 else 'at or above 0.80'}).",
        f"Positives range from {city.Positives.min()} to {city.Positives.max()} per city, so a few orders can move the city rates. "
        "Collect more labelled positives in underrepresented locations and assess group calibration before rollout. "
        "This increases labelling effort and leaves short-term gaps unresolved.",
        "## Privacy",
        "Direct IDs below identify synthetic records or panel users and could enable linkage in a real equivalent. "
        "Free ticket text may contain personal details and is treated as sensitive. Pseudonymisation replaces identifying "
        "values with recoverable or linkable substitutes. Anonymisation removes reasonable means of re-identifying individuals. "
        "Exclude identifiers entirely from prediction logs because latency and aggregated operating metrics do not need linkage.",
        privacy_report(),
        "## Human oversight",
        "The primary cutoff minimises out-of-fold cost. The higher cutoff limits the human-review queue. "
        "Staff can verify the situation and override the recommendation. No band cancels an order automatically. "
        "The shared false-alert proxy does not price message and call staffing separately.",
        frame_table(oversight(probs, test.cancelled.to_numpy(), threshold, human)),
    )
    ap = average_precision_score(test.cancelled, probs)
    print(f"Drift tables and model cards written. Test PR-AUC {ap:.5f}. City selection ratio {ratio:.5f}.")


if __name__ == "__main__":
    main()
