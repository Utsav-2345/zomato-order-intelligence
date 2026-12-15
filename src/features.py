from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.paths import DATA

RAW_FEATURES = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                "prep_time_min", "rider_load", "weather", "payment_mode", "promo_used"]
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
           "rating", "avg_prep_min", "restaurant_frequency", "hour", "peak_hour", "hour_sin",
           "hour_cos", "rain_distance"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "price_tier", "distance_band"]

LEAKAGE = [
    ("order_id", "Excluded", "Order identity has no reusable predictive meaning."),
    ("customer_id", "Excluded", "Customer identity is unnecessary and can encourage memorisation."),
    ("delivery_time_min", "Excluded", "ETA target and an outcome unavailable to cancellation scoring."),
    ("cancelled", "Excluded", "Cancellation target, recorded after the prediction."),
    ("refund_issued", "Excluded", "Recorded after the outcome and nearly reveals cancellation."),
    ("is_value_outlier", "Excluded", "Post-cleaning audit flag that duplicates basket information."),
    ("prep_time_min", "Kept", "Interpreted as the kitchen estimate available at checkout in this exercise. Actual elapsed prep time must never enter the service."),
    ("rider_load", "Kept", "Interpreted as an order-time dispatch load snapshot. Do not use a snapshot refreshed after dispatch."),
]


@lru_cache(maxsize=1)
def restaurants():
    return pd.read_csv(DATA / "restaurants.csv")


def build_features(df, freq_counts):
    features = df[RAW_FEATURES].copy().merge(restaurants(), how="left", on="restaurant_id",
                                            validate="many_to_one", sort=False)
    hour = pd.to_datetime(features["order_ts"], format="ISO8601").dt.hour
    features["hour"] = hour
    features["peak_hour"] = hour.between(19, 21).astype(int)
    angle = hour * (2 * np.pi / 24)
    features["hour_sin"], features["hour_cos"] = np.sin(angle), np.cos(angle)
    features["restaurant_frequency"] = features["restaurant_id"].map(freq_counts).fillna(0)
    features["rain_distance"] = features["distance_km"] * features["weather"].isin(["rain", "heavy_rain"])
    features["distance_band"] = pd.cut(features["distance_km"], [0, 3, 7, np.inf],
                                       labels=["short", "medium", "long"]).astype(object)
    categories = features[CATEGORICAL].astype(object)
    features[CATEGORICAL] = categories.where(categories.notna(), np.nan)
    return features[NUMERIC + CATEGORICAL]


def preprocessing(freq_counts, linear=False):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([("numeric", numeric, NUMERIC), ("category", categorical, CATEGORICAL)],
                                verbose_feature_names_out=False)
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("preprocess", columns),
    ])


def model_pipeline(estimator, freq_counts, linear=False):
    return Pipeline([*preprocessing(freq_counts, linear).steps, ("model", estimator)])


def load_splits():
    return tuple(pd.read_csv(DATA / f"{name}.csv") for name in ("train", "test"))
