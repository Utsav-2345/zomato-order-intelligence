import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import RAW_FEATURES, load_splits
from src.paths import SEED

NUMERICS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def psi(expected_counts, actual_counts):
    expected = expected_counts / expected_counts.sum()
    actual = actual_counts / actual_counts.sum()
    expected = np.where(expected == 0, 1e-4, expected)
    actual = np.where(actual == 0, 1e-4, actual)
    return float(np.dot(actual - expected, np.log(actual / expected)))


def drift_level(value):
    if value > .2:
        return "Significant drift"
    if value >= .1:
        return "Monitor"
    return "No drift"


def compare(reference, current):
    rows = []
    for feature in NUMERICS:
        base = reference[feature].dropna().to_numpy()
        actual = current[feature].dropna().to_numpy()
        edges = np.unique(np.quantile(base, np.linspace(0, 1, 11)))
        bins = np.r_[-np.inf, edges[1:-1], np.inf]
        result = ks_2samp(base, actual)
        stability = psi(np.histogram(base, bins)[0], np.histogram(actual, bins)[0])
        rows.append((feature, feature in RAW_FEATURES, len(bins) - 1, result.statistic, result.pvalue,
                     stability, drift_level(stability)))
    counts = [frame["weather"].fillna("missing").value_counts().reindex(WEATHER, fill_value=0).to_numpy()
              for frame in (reference, current)]
    weather = psi(*counts)
    rows.append(("weather", "weather" in RAW_FEATURES, len(WEATHER), np.nan, np.nan, weather, drift_level(weather)))
    return pd.DataFrame(rows, columns=["Feature", "Model input", "Bins", "KS statistic", "KS p-value", "PSI", "Decision"])


def shift(test):
    shifted = test.copy()
    shifted["distance_km"] += 4
    heavy = shifted["weather"].eq("heavy_rain")
    needed = round(len(test) * .25) - int(heavy.sum())
    chosen = np.random.default_rng(SEED).choice(shifted.index[~heavy], size=needed, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    assert shifted["weather"].eq("heavy_rain").sum() == round(len(test) * .25)
    return shifted, needed


if __name__ == "__main__":
    train, test = load_splits()
    shifted, count = shift(test)
    for title, frame in [("Held-out test", test), ("Shifted test", shifted)]:
        print(title)
        print(compare(train, frame).round(5).to_string(index=False))
    print(f"Weather rows relabelled: {count}.")
