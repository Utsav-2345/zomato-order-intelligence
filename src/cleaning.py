import pandas as pd

CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
WEATHER = ["clear", "rain", "heavy_rain"]
MISSING_NUMERIC = ["distance_km", "prep_time_min", "rider_load"]
MISSING_COLUMNS = [*MISSING_NUMERIC, "weather"]


def audit_row(stage, frame):
    return stage, len(frame), int(frame[MISSING_COLUMNS].isna().sum().sum())


def clean_orders(df, audit=None):
    if audit is None:
        audit = []
    audit.append(audit_row("Raw", df))
    df = df.drop_duplicates().copy()
    audit.append(audit_row("1. Exact duplicates removed", df))
    for column in ["order_ts", "city", "order_value_inr", "weather", "payment_mode"]:
        if pd.api.types.is_string_dtype(df[column]):
            df[column] = df[column].str.strip()
    df["city"] = df["city"].str.title().replace("Bangalore", "Bengaluru")
    df["weather"] = df["weather"].replace("NA", pd.NA)
    audit.append(audit_row("2. Strings standardised", df))

    money = df["order_value_inr"].astype("string").str.replace(r"^INR\s*|,", "", regex=True)
    df["order_value_inr"] = pd.to_numeric(money, errors="raise").astype(float)
    time = df["order_ts"]
    first = time.str.match(r"^\d{4}-", na=False)
    parsed = pd.to_datetime(time[first], format="%Y-%m-%d %H:%M")
    parsed = pd.concat([parsed, pd.to_datetime(time[~first], format="%d/%m/%Y %H:%M")])
    df["order_ts"] = parsed.reindex(df.index)
    audit.append(audit_row("3. Currency and dates parsed", df))

    df = df.loc[(df["items"] >= 1) & (df["distance_km"].isna() | (df["distance_km"] > 0))].copy()
    audit.append(audit_row("4. Impossible rows removed", df))
    assert_clean(df)
    return df


def assert_clean(df):
    assert not df.duplicated().any(), "Duplicate rows remain"
    assert df["order_id"].is_unique, "Repeated order IDs remain"
    assert set(df["city"]) == set(CITIES), "Unexpected city values"
    assert df["items"].ge(1).all(), "Items must be positive"
    assert df["distance_km"].dropna().gt(0).all(), "Distance must be positive"
    assert df["order_ts"].between("2026-01-01", "2026-04-30 23:59").all(), "Invalid timestamp"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "Basket value must be numeric"


def iqr_fences(values):
    q1, q3 = values.quantile([0.25, 0.75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def flag_outliers(train, test):
    low, high = iqr_fences(train["order_value_inr"])
    return tuple(frame.assign(is_value_outlier=(~frame["order_value_inr"].between(low, high)).astype(int))
                 for frame in (train, test))


def impute_train_test(train, test):
    values = train[MISSING_NUMERIC].median().to_dict()
    values["weather"] = train["weather"].mode().iloc[0]
    outputs = tuple(frame.fillna(values) for frame in (train, test))
    assert all(not frame.isna().any().any() for frame in outputs), "Imputation left missing data"
    return outputs


if __name__ == "__main__":
    raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    audit = []
    clean_orders(raw, audit)
    print(pd.DataFrame(audit, columns=["Stage", "Rows", "Missing cells"]).to_string(index=False))
