# Delivery-time regression

The ETA is a point estimate of delivery_time_min at checkout. RMSE is measured in minutes and penalises large misses. The training-mean baseline has test RMSE 14.750. The target is a reduction of at least 30%.

Validation selected **Lasso** (ETA-027). Test RMSE 4.921, MAE 3.537 and R² 0.8887. The reduction is 66.6% (target met). A typical absolute miss is 3.5 minutes.

## Features and leakage

| Column | Decision | Reason |
| --- | --- | --- |
| order_id | Excluded | Order identity has no reusable predictive meaning. |
| customer_id | Excluded | Customer identity is unnecessary and can encourage memorisation. |
| delivery_time_min | Excluded | ETA target and an outcome unavailable to cancellation scoring. |
| cancelled | Excluded | Cancellation target, recorded after the prediction. |
| refund_issued | Excluded | Recorded after the outcome and nearly reveals cancellation. |
| is_value_outlier | Excluded | Post-cleaning audit flag that duplicates basket information. |
| prep_time_min | Kept | Interpreted as the kitchen estimate available at checkout in this exercise. Actual elapsed prep time must never enter the service. |
| rider_load | Kept | Interpreted as an order-time dispatch load snapshot. Do not use a snapshot refreshed after dispatch. |

Restaurant frequency uses all training IDs without labels. Imputation, scaling and category encoding are fitted within each fold. The fixed 80/20 ETA validation split is seeded at 42. XGBoost early stopping uses that split alone and no cross-validated model has early stopping.

Linear design rank with intercept **33/33**. Linear-family encoders drop the first category.

| Feature | Effect (minutes) | Interpretation |
| --- | --- | --- |
| weather_heavy_rain | +14.085 | Difference versus clear with other inputs fixed |
| distance_km | +10.991 | Change per training standard deviation with other inputs fixed |
| weather_rain | +6.013 | Difference versus clear with other inputs fixed |

Lasso set 4 coefficients exactly to zero (hour_sin, hour_cos, city_Mumbai, cuisine_Pizza). Its absolute-value penalty can push coefficients to zero, while the squared Ridge penalty shrinks them continuously. A zeroed dummy is treated like its baseline category.

## Cross-validation and tuning

The experiment log records 62 train-only runs and one FINAL evaluation. Grid search checks every k and penalty strength. Randomised search samples 20 XGBoost configurations. Cross-validation chooses the settings within each family. Fixed-split validation RMSE then compares those family winners and the separately early-stopped XGBoost candidate.

| model | CV parameters | cv_rmse_mean |
| --- | --- | --- |
| ElasticNet | 0.00072 | 4.79367 |
| Lasso | 0.00518 | 4.79201 |
| Ridge | 1.9307 | 4.79383 |
| kNN | 13.0 | 6.89443 |

| model | CV parameters | cv_rmse_mean | cv_rmse_std |
| --- | --- | --- | --- |
| kNN | 3.0 | 7.64197 | 0.16229 |
| kNN | 5.0 | 7.21944 | 0.18942 |
| kNN | 7.0 | 7.02539 | 0.21094 |
| kNN | 9.0 | 6.93447 | 0.21022 |
| kNN | 11.0 | 6.89939 | 0.2185 |
| kNN | 13.0 | 6.89443 | 0.22622 |
| kNN | 15.0 | 6.89927 | 0.2189 |
| kNN | 17.0 | 6.90057 | 0.23159 |
| kNN | 19.0 | 6.90132 | 0.22437 |
| kNN | 21.0 | 6.90894 | 0.22089 |
| kNN | 23.0 | 6.9236 | 0.23229 |
| kNN | 25.0 | 6.93976 | 0.23426 |
| kNN | 27.0 | 6.94931 | 0.23545 |
| kNN | 29.0 | 6.96854 | 0.22598 |
| kNN | 31.0 | 6.98391 | 0.22814 |
| Ridge | 0.0001 | 4.79385 | 0.14652 |
| Ridge | 0.00072 | 4.79385 | 0.14652 |
| Ridge | 0.00518 | 4.79385 | 0.14652 |
| Ridge | 0.03728 | 4.79385 | 0.14653 |
| Ridge | 0.26827 | 4.79384 | 0.14656 |
| Ridge | 1.9307 | 4.79383 | 0.1468 |
| Ridge | 13.89495 | 4.7959 | 0.14852 |
| Ridge | 100.0 | 4.86476 | 0.15813 |
| Lasso | 0.0001 | 4.79379 | 0.14654 |
| Lasso | 0.00072 | 4.79347 | 0.1467 |
| Lasso | 0.00518 | 4.79201 | 0.14771 |
| Lasso | 0.03728 | 4.79678 | 0.15123 |
| Lasso | 0.26827 | 5.15315 | 0.17461 |
| Lasso | 1.9307 | 6.93395 | 0.16297 |
| Lasso | 13.89495 | 14.5551 | 0.29125 |
| Lasso | 100.0 | 14.5551 | 0.29125 |
| ElasticNet | 0.0001 | 4.79381 | 0.14659 |
| ElasticNet | 0.00072 | 4.79367 | 0.14701 |
| ElasticNet | 0.00518 | 4.79777 | 0.14993 |
| ElasticNet | 0.03728 | 4.92287 | 0.16373 |
| ElasticNet | 0.26827 | 5.59059 | 0.17041 |
| ElasticNet | 1.9307 | 8.75205 | 0.21105 |
| ElasticNet | 13.89495 | 14.1232 | 0.28517 |
| ElasticNet | 100.0 | 14.5551 | 0.29125 |

## Tree models

The forest out-of-bag R² is 0.8655, validation R² is 0.8622, and descriptive test R² is 0.8612. XGBoost stopped with best zero-based iteration 285.

| Feature | Impurity importance |
| --- | --- |
| distance_km | 0.67971 |
| prep_time_min | 0.15032 |
| rain_distance | 0.05953 |
| rider_load | 0.02456 |
| peak_hour | 0.02338 |

| Feature | Validation permutation importance |
| --- | --- |
| distance_km | 10.25062 |
| prep_time_min | 3.36276 |
| rain_distance | 1.60356 |
| peak_hour | 0.71796 |
| rider_load | 0.6603 |

Impurity can reward frequently available split points, while permutation measures validation error when each input is scrambled. Correlated distance features can substitute for one another.

## Errors and limitations

Residuals are actual minus predicted. Mean -0.042 minutes, sample SD 4.921 minutes.

| City | Orders | RMSE | Residual SD |
| --- | --- | --- | --- |
| Hyderabad | 426 | 4.93585 | 4.94125 |
| Bengaluru | 518 | 4.62063 | 4.62495 |
| Pune | 473 | 5.46617 | 5.46111 |
| Delhi | 450 | 4.74387 | 4.74719 |
| Mumbai | 525 | 4.82404 | 4.82861 |

| Distance | Orders | RMSE | Residual SD |
| --- | --- | --- | --- |
| medium (>3–7 km) | 1021 | 4.20264 | 4.19762 |
| short (0–3 km) | 950 | 3.59325 | 3.59514 |
| long (>7 km) | 330 | 5.58659 | 5.59124 |
| distance missing | 91 | 13.79474 | 13.84512 |

Residuals spread more in the long-distance band than in the short band. The least reliable distance segment is distance missing. Display a range where uncertainty is high. Synthetic data omits disruptions such as road closures and widespread restaurant outages.

Saved pipeline: 3,568 bytes. SHA-256: `8a8b7b88e55006bf4127ac60880c7527730e39ac6e928a7e188ff805b1eb4d2a`. Only load joblib model files from a trusted source.
