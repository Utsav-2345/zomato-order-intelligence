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

## Item-based recommendations

The 3,000-user by 80-restaurant panel has 19,694 ratings, 2,996 users with a rating and 91.79% sparsity. Panel user IDs are independent of customer IDs.

On the 20% rating holdout, global mean RMSE is **1.17510** and item-based RMSE is **1.00545**. The personalised fit improves on the mean. High sparsity limits co-ratings, so the user-average fallback matters.

The predictor uses up to 10 positively similar rated restaurants, ranked by mean-centred item cosine, with smaller restaurant IDs breaking ties. It adds the similarity-weighted mean residual to the user's mean. Without positive neighbours it uses the user's mean, or the global training mean for an unseen user.

The lists below refit on all ratings, exclude restaurants already rated and sort by score rounded to six decimals, then restaurant ID.

| User | Rank | Restaurant | Predicted rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |
