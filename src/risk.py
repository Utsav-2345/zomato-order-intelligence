import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score

FN_COST = 120
FP_COST = 15


def threshold_metrics(labels, scores, threshold):
    flags = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, flags, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "precision": precision_score(labels, flags, zero_division=0),
        "recall": recall_score(labels, flags, zero_division=0),
        "f1": f1_score(labels, flags, zero_division=0),
        "cost_per_1000": (FN_COST * fn + FP_COST * fp) * 1000 / len(labels),
    }


def cost_sweep(labels, scores):
    sweep = pd.DataFrame([threshold_metrics(labels, scores, value / 100) for value in range(5, 96)])
    best = sweep.sort_values(["cost_per_1000", "threshold"]).iloc[0]
    return sweep, float(best["threshold"])


def compare_risk(labels, scores, threshold):
    result = threshold_metrics(labels, scores, threshold)
    result["PR_AUC"] = average_precision_score(labels, scores)
    return result
