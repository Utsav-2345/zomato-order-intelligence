from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders, flag_outliers, impute_train_test


def split_orders(cleaned):
    train, test = train_test_split(
        cleaned, test_size=0.2, random_state=42, stratify=cleaned["cancelled"]
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    assert set(train["order_id"]).isdisjoint(test["order_id"])
    return flag_outliers(train, test)


def main():
    data = Path("data")
    raw = pd.read_csv(data / "orders.csv", keep_default_na=False, na_values=[""])
    train, test = split_orders(clean_orders(raw))
    train_imputed, test_imputed = impute_train_test(train, test)
    for name, frame in (
        ("train", train), ("test", test),
        ("train_imputed", train_imputed), ("test_imputed", test_imputed),
    ):
        frame.to_csv(data / f"{name}.csv", index=False, lineterminator="\n")
    print(f"Training orders {len(train):,}. Test orders {len(test):,}.")
    print(f"Outliers flagged in train/test: {train.is_value_outlier.sum()}/{test.is_value_outlier.sum()}.")


if __name__ == "__main__":
    main()
