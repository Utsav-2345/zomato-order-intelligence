# Data foundation and statistical audit

Cleaned rows **11,960**. The 80/20 split is stratified by cancellation with seed 42. Fences, imputation and all exploratory and hypothesis statistics use training data.

| Stage | Rows | Missing cells in audited columns |
| --- | --- | --- |
| Raw | 12400 | 1245 |
| 1. Exact duplicates removed | 12000 | 1200 |
| 2. Strings standardised | 12000 | 1440 |
| 3. Currency and dates parsed | 12000 | 1440 |
| 4. Impossible rows removed | 11960 | 1437 |
| train | 9568 | 1148 |
| test | 2392 | 289 |
| train_imputed | 9568 | 0 |
| test_imputed | 2392 | 0 |

The training IQR fences are INR -589.00 and 2059.00. Flagged baskets remain intact (124 train, 30 test). Training imputation values are {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0, 'weather': 'clear'}. The raw split preserves missing values for cross-validation.

## Data quality

| Dimension | Defect | Affected unique rows | Step |
| --- | --- | --- | --- |
| Accuracy | Zero items or nonpositive distance | 40 | 4 |
| Completeness | Missing sensor fields or text NA weather | 1382 | 2, then imputation |
| Consistency | Day-first dates (2400), city variants (1438), currency text (1200) | 4408 | 2 and 3 |
| Timeliness | Timestamps outside the acquisition window | 0 | 3 and date assertion |

## Training summaries

Both named merges matched every training order. Maximum NumPy versus pandas difference is 1.07e-13.

| city | weather | mean_eta | orders | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.68303 | 1332 | 0.05931 |
| Bengaluru | heavy_rain | 65.61643 | 140 | 0.16429 |
| Bengaluru | rain | 57.98786 | 420 | 0.05238 |
| Delhi | clear | 51.38773 | 1304 | 0.05215 |
| Delhi | heavy_rain | 64.71409 | 149 | 0.13423 |
| Delhi | rain | 57.2132 | 409 | 0.04645 |
| Hyderabad | clear | 51.41801 | 1249 | 0.05685 |
| Hyderabad | heavy_rain | 65.83866 | 119 | 0.11765 |
| Hyderabad | rain | 56.65041 | 365 | 0.06301 |
| Mumbai | clear | 51.49547 | 1502 | 0.07324 |
| Mumbai | heavy_rain | 64.61129 | 186 | 0.13441 |
| Mumbai | rain | 58.14988 | 431 | 0.07425 |
| Pune | clear | 51.62143 | 1372 | 0.05102 |
| Pune | heavy_rain | 67.69383 | 162 | 0.16049 |
| Pune | rain | 57.21519 | 428 | 0.05607 |

| city | above_60_percent |
| --- | --- |
| Bengaluru | 30.28541 |
| Delhi | 30.71966 |
| Hyderabad | 29.19792 |
| Mumbai | 30.10854 |
| Pune | 30.02039 |

| Feature | Raw skew | Log skew |
| --- | --- | --- |
| delivery_time_min | 0.71726 | -0.08920 |
| order_value_inr | 10.57780 | 0.66719 |

| Feature | ETA correlation |
| --- | --- |
| distance_km | 0.78201 |
| prep_time_min | 0.37028 |
| rider_load | 0.19145 |

## Hypothesis tests

All tests use training rows and α = 0.05. The Shapiro–Wilk tests determine the comparison method. The weather and city tests compare rank distributions.

| Test | H0 | H1 | Statistic | p-value | Decision |
| --- | --- | --- | --- | --- | --- |
| Shapiro–Wilk (clear) | ETA is normal | ETA is non-normal | 0.96582 | 2.1747e-09 | The sample departs from normality. |
| Shapiro–Wilk (rain) | ETA is normal | ETA is non-normal | 0.98234 | 9.2317e-06 | The sample departs from normality. |
| Mann–Whitney U | Clear and rain share rank distributions | Clear and rain differ in rank distributions | 5216525.00000 | 3.2699e-65 | Clear and rain show a delivery-time difference. |
| Kruskal–Wallis | The five cities share rank distributions | The five cities differ in rank distributions | 2.99359 | 0.5589 | The five cities show insufficient evidence of a delivery-time difference. |
| Chi-square | Payment and cancellation are independent | They are associated | 182.22491 | 2.9172e-39 | Payment method is associated with cancellation. |

Observed counts

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.26902 | 126.73098 |
| cod | 1701.85849 | 119.14151 |
| upi | 4577.54139 | 320.45861 |
| wallet | 852.3311 | 59.6689 |

The payment association cannot establish causation because payment selection may share causes with cancellation.

Mean ETA 53.917 minutes. The 95% interval is [53.625, 54.208] minutes (mean ± 1.96 × sample SD / √n, n=9568). Under repeated sampling, about 95% of such intervals cover the population mean.

A Type I weather error claims a clear-versus-rain difference when none exists. A Type II error misses a real difference.
