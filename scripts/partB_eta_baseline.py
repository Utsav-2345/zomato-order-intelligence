from sklearn.dummy import DummyRegressor
from sklearn.metrics import root_mean_squared_error

from src.features import RAW_FEATURES, load_splits

TARGET = "delivery_time_min"


def training_mean_baseline(train, test):
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(train[RAW_FEATURES], train[TARGET])
    predictions = baseline.predict(test[RAW_FEATURES])
    return float(baseline.constant_.item()), root_mean_squared_error(test[TARGET], predictions)


def main():
    train, test = load_splits()
    mean_eta, error = training_mean_baseline(train, test)
    print(f"Training mean ETA {mean_eta:.3f} minutes.")
    print(f"Held-out baseline RMSE {error:.3f} minutes.")


if __name__ == "__main__":
    main()
