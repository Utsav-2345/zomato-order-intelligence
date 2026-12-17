# Customer intelligence

## Segmentation

| K | Within-cluster SS | Dunn |
| --- | --- | --- |
| 2 | 3587.04252 | 0.17405 |
| 3 | 900.64265 | 0.33418 |
| 4 | 811.7905 | 0.01084 |
| 5 | 741.75133 | 0.01377 |
| 6 | 702.14866 | 0.02817 |
| 7 | 667.21308 | 0.02817 |

K=3 is the strongest within-cluster sum-of-squares elbow. Its Dunn index is 0.33418 versus the maximum 0.33418. Dunn depends on the closest cross-cluster pair and widest cluster, so use it as a check on separation alongside the reduction in within-cluster variation.

| segment | Customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Profile | Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 338 | 5.07598 | 647.26793 | 0.15012 | 0.4016 | Late-night spenders | Reserve late-night dispatch capacity near high-value restaurants. |
| 1 | 842 | 3.06304 | 280.61848 | 0.10084 | 0.05445 | Routine buyers | Test a repeat-order shortcut for familiar low-cost baskets. |
| 2 | 620 | 9.00789 | 421.31381 | 0.45079 | 0.09742 | Promotion regulars | Offer a limited repeat-order voucher with a margin cap. |

## PCA

| Component | Variance ratio |
| --- | --- |
| 1 | 0.53411 |
| 2 | 0.40457 |
| 3 | 0.0337 |
| 4 | 0.02762 |

3 components keep at least 95% of the variance.

| segment | PC1 | PC2 |
| --- | --- | --- |
| 0 | 1.43396 | 2.23046 |
| 1 | -1.51058 | 0.03981 |
| 2 | 1.26972 | -1.27002 |

The first two components can leave out behavioural differences, including how customers split time of day and promotions. PCA shows linear variance and cannot establish that a segment is stable or that a campaign will work.

## Basket anomalies

The combined clean population has 120 known anomalies. Labels score the methods after the detectors have run.

| Method | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Absolute z > 3 | 120 | 120 | 1.0 | 1.0 | 1.0 |
| IQR | 156 | 120 | 0.76923 | 1.0 | 0.86957 |
| Isolation forest (0.01) | 120 | 117 | 0.975 | 0.975 | 0.975 |

| Contamination | Flagged | True positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.0 | 0.5 | 0.66667 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 0.5 | 1.0 | 0.66667 |

Deploy **Absolute z > 3** for review of baskets like these because it has the highest F1 (1.000) among the three candidates. Training basket value is strongly right-skewed (10.578). The z-score rule can give false alarms under strong skew or miss anomalies when many extreme values inflate the mean and standard deviation. Here its precision is 1.000 and recall is 1.000. The injected separation makes this benchmark easier than everyday abuse detection.
