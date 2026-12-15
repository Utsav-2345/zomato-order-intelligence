import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import CITIES, WEATHER, audit_row, clean_orders, impute_train_test, iqr_fences
from src.paths import DATA, REPORTS, SEED
from src.reporting import frame_table, markdown_table, write_report
from src.splits import split_orders


def grouped_analysis(train):
    merged = train.merge(pd.read_csv(DATA / "restaurants.csv"), how="left", on="restaurant_id",
                         indicator="_merge_restaurant", validate="many_to_one")
    customers = pd.read_csv(DATA / "customers.csv").drop(columns="city")
    merged = merged.merge(customers, how="left", on="customer_id", indicator="_merge_customer",
                          validate="many_to_one")
    for column in ["_merge_restaurant", "_merge_customer"]:
        assert (merged[column] == "both").all(), f"Unmatched rows in {column}"

    grouped = merged.groupby(["city", "weather"]).agg(mean_eta=("delivery_time_min", "mean"),
                                                     orders=("order_id", "size"),
                                                     cancellation_rate=("cancelled", "mean"))
    by_city = merged.assign(late=merged["delivery_time_min"].gt(60)).groupby("city")["late"].mean() * 100
    eta = merged["delivery_time_min"].to_numpy()
    city = merged["city"].to_numpy()[:, None] == np.array(CITIES)
    weather = merged["weather"].to_numpy()[:, None] == np.array(WEATHER)
    group_mask = city[:, :, None] & weather[:, None, :]
    city_late = (city & (eta[:, None] > 60)).sum(axis=0) / city.sum(axis=0) * 100
    group_mean = (group_mask * eta[:, None, None]).sum(axis=0) / group_mask.sum(axis=0)
    gaps = [np.max(abs(city_late - by_city.loc[CITIES].to_numpy())),
            np.max(abs(group_mean - grouped["mean_eta"].unstack().loc[CITIES, WEATHER].to_numpy()))]
    assert max(gaps) < 1e-6
    return grouped.reset_index(), by_city.rename("above_60_percent").reset_index(), max(gaps)


def tests_report(train):
    samples = [train.loc[train["weather"].eq(w), "delivery_time_min"] for w in WEATHER[:2]]
    normal = [stats.shapiro(s.sample(500, random_state=SEED)) for s in samples]
    normal_enough = all(result.pvalue >= .05 for result in normal)
    if normal_enough:
        weather_name, weather_test = "Welch t-test", stats.ttest_ind(*samples, equal_var=False)
        city_name, city_test = "ANOVA", stats.f_oneway
        target = "means"
    else:
        weather_name, weather_test = "Mann–Whitney U", stats.mannwhitneyu(*samples, alternative="two-sided")
        city_name, city_test = "Kruskal–Wallis", stats.kruskal
        target = "rank distributions"

    cities = [g["delivery_time_min"] for _, g in train.groupby("city")]
    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    stat, p, _, expected = stats.chi2_contingency(observed)
    rows = []
    for name, result in zip(WEATHER, normal):
        decision = "The sample departs from normality." if result.pvalue < .05 else "The sample does not give evidence of non-normality."
        rows.append((f"Shapiro–Wilk ({name})", "ETA is normal", "ETA is non-normal",
                     f"{result.statistic:.5f}", f"{result.pvalue:.5g}", decision))
    for test_name, result, scope in [(weather_name, weather_test, "Clear and rain"),
                                     (city_name, city_test(*cities), "The five cities")]:
        decision = "show a delivery-time difference" if result.pvalue < .05 else "show insufficient evidence of a delivery-time difference"
        rows.append((test_name, f"{scope} share {target}", f"{scope} differ in {target}",
                     f"{result.statistic:.5f}", f"{result.pvalue:.5g}", f"{scope} {decision}."))
    rows.append(("Chi-square", "Payment and cancellation are independent", "They are associated",
                 f"{stat:.5f}", f"{p:.5g}", "Payment method is associated with cancellation." if p < .05
                 else "Payment method has insufficient evidence of association with cancellation."))
    eta = train["delivery_time_min"]
    margin = 1.96 * eta.std() / np.sqrt(len(eta))
    return [
        "## Hypothesis tests\n\nAll tests use training rows and α = 0.05. "
        f"The Shapiro–Wilk tests determine the comparison method. The weather and city tests compare {target}.",
        markdown_table(["Test", "H0", "H1", "Statistic", "p-value", "Decision"], rows),
        "Observed counts\n\n" + frame_table(observed.reset_index()),
        "Expected counts\n\n" + frame_table(pd.DataFrame(expected, index=observed.index,
                                                             columns=observed.columns).reset_index()),
        "The payment association cannot establish causation because payment selection may share causes with cancellation.",
        f"Mean ETA {eta.mean():.3f} minutes. The 95% interval is [{eta.mean()-margin:.3f}, {eta.mean()+margin:.3f}] minutes "
        f"(mean ± 1.96 × sample SD / √n, n={len(eta)}). Under repeated sampling, about 95% of such intervals cover the population mean.",
        "A Type I weather error claims a clear-versus-rain difference when none exists. A Type II error misses a real difference.",
    ]


def main():
    raw = pd.read_csv(DATA / "orders.csv", keep_default_na=False, na_values=[""])
    audit = []
    cleaned = clean_orders(raw, audit)
    train, test = split_orders(cleaned)
    train_imp, test_imp = impute_train_test(train, test)
    for name, frame in [("train", train), ("test", test), ("train_imputed", train_imp), ("test_imputed", test_imp)]:
        audit.append(audit_row(name, frame))

    groups, late, difference = grouped_analysis(train_imp)
    skew = [(c, train_imp[c].skew(), np.log(train_imp[c]).skew())
            for c in ["delivery_time_min", "order_value_inr"]]
    correlations = train_imp[["delivery_time_min", "items", "distance_km", "prep_time_min",
                              "rider_load", "order_value_inr", "promo_used"]].corr()["delivery_time_min"].drop("delivery_time_min")
    top = correlations.reindex(correlations.abs().nlargest(3).index)
    unique = raw.drop_duplicates()
    invalid = unique["items"].eq(0) | unique["distance_km"].le(0)
    blanks = unique[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1)
    weather_na = unique["weather"].eq("NA")
    dates = unique["order_ts"].str.contains("/")
    city = ~unique["city"].isin(CITIES)
    money = unique["order_value_inr"].astype(str).str.startswith("INR")
    low, high = iqr_fences(train["order_value_inr"])
    filled = train[["distance_km", "prep_time_min", "rider_load"]].median().to_dict()
    filled["weather"] = train["weather"].mode().iloc[0]
    report = [
        "# Data foundation and statistical audit",
        f"Cleaned rows **{len(cleaned):,}**. The 80/20 split is stratified by cancellation with seed {SEED}. "
        "Fences, imputation and all exploratory and hypothesis statistics use training data.",
        markdown_table(["Stage", "Rows", "Missing cells in audited columns"], audit),
        f"The training IQR fences are INR {low:.2f} and {high:.2f}. "
        f"Flagged baskets remain intact ({train.is_value_outlier.sum()} train, {test.is_value_outlier.sum()} test). "
        f"Training imputation values are {filled}. The raw split preserves missing values for cross-validation.",
        "## Data quality",
        markdown_table(["Dimension", "Defect", "Affected unique rows", "Step"], [
            ("Accuracy", "Zero items or nonpositive distance", int(invalid.sum()), 4),
            ("Completeness", "Missing sensor fields or text NA weather", int((blanks | weather_na).sum()), "2, then imputation"),
            ("Consistency", f"Day-first dates ({dates.sum()}), city variants ({city.sum()}), currency text ({money.sum()})",
             int((dates | city | money).sum()), "2 and 3"),
            ("Timeliness", "Timestamps outside the acquisition window", 0, "3 and date assertion"),
        ]),
        "## Training summaries",
        f"Both named merges matched every training order. Maximum NumPy versus pandas difference is {difference:.3g}.",
        frame_table(groups), frame_table(late),
        markdown_table(["Feature", "Raw skew", "Log skew"], [(c, f"{s:.5f}", f"{l:.5f}") for c, s, l in skew]),
        frame_table(top.rename("ETA correlation").rename_axis("Feature").reset_index()),
        *tests_report(train_imp),
    ]
    write_report(REPORTS / "partA_data_audit.md", *report)
    print(f"Cleaned {len(cleaned)} rows. Split {len(train)}/{len(test)}. NumPy maximum difference {difference:.3g}.")


if __name__ == "__main__":
    main()
