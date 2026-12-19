import argparse
import json

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import RAW_FEATURES, load_splits
from src.paths import MODELS

EXPECTED_RAW_COUNT = 11
EXPECTED_ENGINEERED_COUNT = 20


def data_gate(train, model, minimum_share):
    reasons = []
    present = set(RAW_FEATURES) & set(train.columns)
    if len(present) != EXPECTED_RAW_COUNT:
        return False, [f"Expected {EXPECTED_RAW_COUNT} raw feature columns, found {len(present)}"]
    inputs = model[:-1].transform(train)
    engineered = model["features"].transform(train)
    if engineered.shape[1] != EXPECTED_ENGINEERED_COUNT:
        reasons.append(f"Expected {EXPECTED_ENGINEERED_COUNT} engineered columns, found {engineered.shape[1]}")
    if not np.isfinite(inputs).all():
        reasons.append("Training transformation did not produce finite imputed features")
    target = train["cancelled"]
    if set(target) != {0, 1}:
        reasons.append("The cancellation target must contain both binary classes")
    share = target.value_counts(normalize=True).min()
    if share < minimum_share:
        reasons.append(f"Minority share {share:.2%} is below {minimum_share:.2%}")
    constant = sorted(set(train[RAW_FEATURES].columns[train[RAW_FEATURES].nunique() <= 1])
                      | set(engineered.columns[engineered.nunique() <= 1]))
    if constant:
        reasons.append(f"Constant features: {', '.join(constant)}")
    return not reasons, reasons or [f"{len(present)} raw and {engineered.shape[1]} engineered columns. "
                                    f"{inputs.shape[1]} encoded columns are finite. Minority share {share:.2%}."]


def model_gate(actual_eta, predicted_eta, mean_eta, labels, probabilities):
    reasons = []
    if not np.isfinite(probabilities).all():
        reasons.append("Cancellation probabilities contain NaN or infinity")
    else:
        ap = average_precision_score(labels, probabilities)
        if ap < 2 * labels.mean():
            reasons.append(f"PR-AUC {ap:.5f} is below twice prevalence ({2*labels.mean():.5f})")
    if not np.isfinite(predicted_eta).all():
        reasons.append("ETA predictions contain NaN or infinity")
    else:
        baseline = root_mean_squared_error(actual_eta, np.full(len(actual_eta), mean_eta))
        error = root_mean_squared_error(actual_eta, predicted_eta)
        if error > .70 * baseline:
            reasons.append(f"ETA RMSE {error:.5f} does not beat baseline {baseline:.5f} by 30%")
    return not reasons, reasons or [f"ETA RMSE {error:.5f} vs baseline {baseline:.5f}. PR-AUC {ap:.5f}."]


def output_gate(eta, flags):
    reasons = []
    if not set(np.unique(flags)).issubset({0, 1}):
        reasons.append("Cancellation labels must be 0 or 1")
    if not (np.isfinite(eta) & (eta > 0)).all():
        reasons.append("Every ETA must be finite and positive")
    return not reasons, reasons or ["ETAs are positive and cancellation labels are binary."]


def main():
    parser = argparse.ArgumentParser(description="Check data, model performance and service outputs.")
    parser.add_argument("--min-share", type=float, default=.05)
    parser.add_argument("--demo-failure", action="store_true")
    args = parser.parse_args()
    if not 0 < args.min_share <= .5:
        parser.error("--min-share must be in (0, 0.5]")
    train, test = load_splits()
    eta = joblib.load(MODELS / "eta_pipeline.joblib")
    cancel = joblib.load(MODELS / "cancel_pipeline.joblib")
    threshold = json.loads((MODELS / "cancel_threshold.json").read_text(encoding="utf-8"))["threshold"]
    predictions = eta.predict(test)
    probabilities = cancel.predict_proba(test)[:, 1]
    flagged = (probabilities >= threshold).astype(int)
    checked = train.assign(promo_used=0) if args.demo_failure else train
    checks = {
        "Data": data_gate(checked, cancel, args.min_share),
        "Model": model_gate(test.delivery_time_min, predictions, train.delivery_time_min.mean(), test.cancelled, probabilities),
        "Output": output_gate(predictions, flagged),
    }
    for name, (passed, reasons) in checks.items():
        print(f"{name} gate {'PASS' if passed else 'FAIL'} | {' '.join(reasons)}")
    return int(not all(passed for passed, _ in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
