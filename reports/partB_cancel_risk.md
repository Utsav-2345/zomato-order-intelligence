# Cancellation-risk modelling

A positive label means that the order was cancelled. The model supports proactive confirmation before dispatch.

| Split | Completed | Cancelled |
| --- | --- | --- |
| Train | 8942 | 626 |
| Test | 2235 | 157 |

Never-cancelled dummy accuracy is 0.93436. No-skill PR-AUC equals prevalence (0.06564). Accuracy is dominated by completed orders and ROC-AUC can hide the number of false alarms in a large negative class. Average precision summarises the precision–recall curve and measures how efficiently the model finds the rare cancellations.

Demonstration only: using delivery_time_min and refund_issued gives test ROC-AUC 0.99750. Both are downstream outcomes and are removed before modelling.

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

## Logistic predictions at 0.50

| model | threshold | TN | FP | FN | TP | precision | recall | f1 | cost_per_1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.5 | 2229 | 6 | 143 | 14 | 0.7 | 0.08917 | 0.15819 | 7211.53846 |
| Weighted logistic | 0.5 | 1656 | 579 | 44 | 113 | 0.16329 | 0.71975 | 0.2662 | 5838.2107 |

| order_id | actual | Logistic probability | Logistic class | Weighted logistic probability | Weighted logistic class |
| --- | --- | --- | --- | --- | --- |
| 100376 | 0 | 0.02025 | 0 | 0.19598 | 0 |
| 105045 | 0 | 0.18989 | 0 | 0.77078 | 1 |
| 105272 | 0 | 0.01186 | 0 | 0.13867 | 0 |
| 104708 | 0 | 0.00677 | 0 | 0.08704 | 0 |
| 101619 | 1 | 0.54125 | 1 | 0.94108 | 1 |

Class columns apply the default decision rule. Probability columns retain the ranking signal. Precision, recall and F1 computed from TP, FP and FN match the library values.

## Model choice

| model | precision | recall | F1 | PR_AUC | ROC_AUC | PR_AUC_SD |
| --- | --- | --- | --- | --- | --- | --- |
| Weighted XGBoost | 0.16542 | 0.64378 | 0.26305 | 0.27213 | 0.7799 | 0.02792 |
| Logistic | 0.46087 | 0.0479 | 0.08655 | 0.26216 | 0.77986 | 0.03398 |
| Weighted logistic | 0.15263 | 0.68217 | 0.24937 | 0.24987 | 0.77725 | 0.0297 |
| SMOTE logistic | 0.15536 | 0.6838 | 0.25314 | 0.24971 | 0.77516 | 0.02697 |
| Weighted forest | 0.24339 | 0.40109 | 0.30214 | 0.24742 | 0.77541 | 0.03391 |

**Weighted XGBoost** won by mean PR-AUC across five shuffled stratified training folds. The top two are within one fold standard deviation, so the lead is uncertain. SMOTE runs inside each training fold via the imbalanced-learn pipeline.

## Pruning

| Tree | Train PR-AUC | Test PR-AUC | Gap |
| --- | --- | --- | --- |
| Unpruned | 1.0 | 0.07731 | 0.92269 |
| Pruned | 0.215 | 0.21434 | 0.00067 |

The root impurity is 0.12229161 by hand and in scikit-learn. Pruning changes the train–test gap from 0.92269 to 0.00067.

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.10
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.10
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.16
|   |   |   |--- prep_time_min <= 0.01
|   |   |   |   |--- class: 0
|   |   |   |--- prep_time_min >  0.01
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.16
|   |   |   |--- hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- hour >  -0.76
|   |   |   |   |--- class: 0
```

## Operating threshold

Each missing cancellation costs INR 120 and each false alarm costs INR 15. The training out-of-fold minimum occurs at **0.60**, with the lower threshold breaking ties. The cost sweep also supplies the human-call cutoff 0.76. The latter minimises sweep cost among higher cutoffs within a third of the primary alert volume, when feasible.

Held-out comparison

| threshold | TN | FP | FN | TP | precision | recall | f1 | cost_per_1000 | PR_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6 | 1918 | 317 | 69 | 88 | 0.21728 | 0.56051 | 0.31317 | 5449.41472 | 0.33213 |
| 0.5 | 1734 | 501 | 50 | 107 | 0.17599 | 0.68153 | 0.27974 | 5650.08361 | 0.33213 |

Out-of-fold sweep (cost in INR per 1,000 orders)

| threshold | TN | FP | FN | TP | precision | recall | f1 | cost_per_1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 93 | 8849 | 1 | 625 | 0.06597 | 0.9984 | 0.12376 | 13885.34699 |
| 0.06 | 193 | 8749 | 2 | 624 | 0.06657 | 0.99681 | 0.12481 | 13741.11622 |
| 0.07 | 322 | 8620 | 2 | 624 | 0.0675 | 0.99681 | 0.12644 | 13538.8796 |
| 0.08 | 449 | 8493 | 5 | 621 | 0.06814 | 0.99201 | 0.12752 | 13377.40385 |
| 0.09 | 589 | 8353 | 7 | 619 | 0.06899 | 0.98882 | 0.12899 | 13183.00585 |
| 0.1 | 736 | 8206 | 10 | 616 | 0.06983 | 0.98403 | 0.1304 | 12990.17559 |
| 0.11 | 932 | 8010 | 10 | 616 | 0.07141 | 0.98403 | 0.13316 | 12682.90134 |
| 0.12 | 1120 | 7822 | 14 | 612 | 0.07256 | 0.97764 | 0.1351 | 12438.33612 |
| 0.13 | 1306 | 7636 | 19 | 607 | 0.07364 | 0.96965 | 0.13688 | 12209.44816 |
| 0.14 | 1495 | 7447 | 23 | 603 | 0.07491 | 0.96326 | 0.139 | 11963.31522 |
| 0.15 | 1680 | 7262 | 26 | 600 | 0.07632 | 0.95847 | 0.14138 | 11710.91137 |
| 0.16 | 1912 | 7030 | 30 | 596 | 0.07815 | 0.95208 | 0.14445 | 11397.36622 |
| 0.17 | 2116 | 6826 | 32 | 594 | 0.08005 | 0.94888 | 0.14765 | 11102.63378 |
| 0.18 | 2323 | 6619 | 35 | 591 | 0.08197 | 0.94409 | 0.15084 | 10815.73997 |
| 0.19 | 2525 | 6417 | 39 | 587 | 0.08381 | 0.9377 | 0.15387 | 10549.22659 |
| 0.2 | 2719 | 6223 | 47 | 579 | 0.08512 | 0.92492 | 0.1559 | 10345.42224 |
| 0.21 | 2917 | 6025 | 49 | 577 | 0.0874 | 0.92173 | 0.15966 | 10060.09615 |
| 0.22 | 3126 | 5816 | 50 | 576 | 0.09011 | 0.92013 | 0.16415 | 9744.98328 |
| 0.23 | 3320 | 5622 | 56 | 570 | 0.09205 | 0.91054 | 0.1672 | 9516.09532 |
| 0.24 | 3507 | 5435 | 62 | 564 | 0.09402 | 0.90096 | 0.17026 | 9298.18144 |
| 0.25 | 3694 | 5248 | 65 | 561 | 0.09657 | 0.89617 | 0.17436 | 9042.64214 |
| 0.26 | 3876 | 5066 | 74 | 552 | 0.09826 | 0.88179 | 0.17681 | 8870.19231 |
| 0.27 | 4054 | 4888 | 76 | 550 | 0.10114 | 0.87859 | 0.1814 | 8616.22074 |
| 0.28 | 4215 | 4727 | 77 | 549 | 0.10406 | 0.877 | 0.18604 | 8376.3587 |
| 0.29 | 4381 | 4561 | 81 | 545 | 0.10674 | 0.87061 | 0.19016 | 8166.28344 |
| 0.3 | 4538 | 4404 | 90 | 536 | 0.1085 | 0.85623 | 0.1926 | 8033.02676 |
| 0.31 | 4713 | 4229 | 100 | 526 | 0.11062 | 0.84026 | 0.1955 | 7884.09281 |
| 0.32 | 4874 | 4068 | 105 | 521 | 0.11353 | 0.83227 | 0.19981 | 7694.39799 |
| 0.33 | 4999 | 3943 | 108 | 518 | 0.11612 | 0.82748 | 0.20366 | 7536.05769 |
| 0.34 | 5133 | 3809 | 115 | 511 | 0.11829 | 0.81629 | 0.20663 | 7413.77508 |
| 0.35 | 5254 | 3688 | 121 | 505 | 0.12044 | 0.80671 | 0.20959 | 7299.3311 |
| 0.36 | 5380 | 3562 | 128 | 498 | 0.12266 | 0.79553 | 0.21255 | 7189.5903 |
| 0.37 | 5521 | 3421 | 134 | 492 | 0.12573 | 0.78594 | 0.21679 | 7043.79181 |
| 0.38 | 5636 | 3306 | 139 | 487 | 0.12839 | 0.77796 | 0.22041 | 6926.21237 |
| 0.39 | 5749 | 3193 | 146 | 480 | 0.13068 | 0.76677 | 0.22331 | 6836.85201 |
| 0.4 | 5852 | 3090 | 152 | 474 | 0.133 | 0.75719 | 0.22625 | 6750.62709 |
| 0.41 | 5951 | 2991 | 155 | 471 | 0.13605 | 0.7524 | 0.23043 | 6633.04766 |
| 0.42 | 6048 | 2894 | 161 | 465 | 0.13843 | 0.74281 | 0.23338 | 6556.2291 |
| 0.43 | 6165 | 2777 | 164 | 462 | 0.14264 | 0.73802 | 0.23907 | 6410.4306 |
| 0.44 | 6291 | 2651 | 170 | 456 | 0.14677 | 0.72843 | 0.24431 | 6288.14799 |
| 0.45 | 6392 | 2550 | 180 | 446 | 0.14887 | 0.71246 | 0.24627 | 6255.22575 |
| 0.46 | 6509 | 2433 | 189 | 437 | 0.15226 | 0.69808 | 0.25 | 6184.67809 |
| 0.47 | 6615 | 2327 | 196 | 430 | 0.15597 | 0.6869 | 0.25421 | 6106.29181 |
| 0.48 | 6710 | 2232 | 211 | 415 | 0.15678 | 0.66294 | 0.25359 | 6145.48495 |
| 0.49 | 6817 | 2125 | 217 | 409 | 0.1614 | 0.65335 | 0.25886 | 6052.98913 |
| 0.5 | 6910 | 2032 | 223 | 403 | 0.1655 | 0.64377 | 0.26331 | 5982.44147 |
| 0.51 | 7011 | 1931 | 230 | 396 | 0.17018 | 0.63259 | 0.2682 | 5911.89381 |
| 0.52 | 7115 | 1827 | 234 | 392 | 0.17666 | 0.6262 | 0.27557 | 5799.01756 |
| 0.53 | 7205 | 1737 | 245 | 381 | 0.17989 | 0.60863 | 0.2777 | 5795.88211 |
| 0.54 | 7294 | 1648 | 250 | 376 | 0.18577 | 0.60064 | 0.28377 | 5719.06355 |
| 0.55 | 7375 | 1567 | 262 | 364 | 0.1885 | 0.58147 | 0.28471 | 5742.57943 |
| 0.56 | 7446 | 1496 | 271 | 355 | 0.19179 | 0.56709 | 0.28664 | 5744.14716 |
| 0.57 | 7520 | 1422 | 276 | 350 | 0.19752 | 0.55911 | 0.29191 | 5690.84448 |
| 0.58 | 7591 | 1351 | 284 | 342 | 0.20201 | 0.54633 | 0.29495 | 5679.8704 |
| 0.59 | 7673 | 1269 | 295 | 331 | 0.20688 | 0.52875 | 0.29739 | 5689.27676 |
| 0.6 | 7742 | 1200 | 302 | 324 | 0.2126 | 0.51757 | 0.3014 | 5668.89632 |
| 0.61 | 7796 | 1146 | 314 | 312 | 0.21399 | 0.4984 | 0.29942 | 5734.7408 |
| 0.62 | 7867 | 1075 | 325 | 301 | 0.21875 | 0.48083 | 0.3007 | 5761.39214 |
| 0.63 | 7934 | 1008 | 333 | 293 | 0.22521 | 0.46805 | 0.3041 | 5756.68896 |
| 0.64 | 8010 | 932 | 341 | 285 | 0.23418 | 0.45527 | 0.30928 | 5737.87625 |
| 0.65 | 8062 | 880 | 354 | 272 | 0.23611 | 0.4345 | 0.30596 | 5819.39799 |
| 0.66 | 8122 | 820 | 363 | 263 | 0.24284 | 0.42013 | 0.30778 | 5838.2107 |
| 0.67 | 8173 | 769 | 371 | 255 | 0.24902 | 0.40735 | 0.30909 | 5858.59114 |
| 0.68 | 8221 | 721 | 380 | 246 | 0.2544 | 0.39297 | 0.30885 | 5896.21656 |
| 0.69 | 8279 | 663 | 392 | 234 | 0.26087 | 0.3738 | 0.30729 | 5955.79013 |
| 0.7 | 8332 | 610 | 401 | 225 | 0.26946 | 0.35942 | 0.30801 | 5985.57692 |
| 0.71 | 8379 | 563 | 412 | 214 | 0.27542 | 0.34185 | 0.30506 | 6049.85368 |
| 0.72 | 8436 | 506 | 417 | 209 | 0.29231 | 0.33387 | 0.31171 | 6023.20234 |
| 0.73 | 8495 | 447 | 431 | 195 | 0.30374 | 0.3115 | 0.30757 | 6106.29181 |
| 0.74 | 8535 | 407 | 441 | 185 | 0.3125 | 0.29553 | 0.30378 | 6169.00084 |
| 0.75 | 8580 | 362 | 449 | 177 | 0.32839 | 0.28275 | 0.30386 | 6198.78763 |
| 0.76 | 8617 | 325 | 460 | 166 | 0.33809 | 0.26518 | 0.29722 | 6278.74164 |
| 0.77 | 8661 | 281 | 470 | 156 | 0.35698 | 0.2492 | 0.29351 | 6335.17977 |
| 0.78 | 8704 | 238 | 483 | 143 | 0.37533 | 0.22843 | 0.28401 | 6430.81104 |
| 0.79 | 8735 | 207 | 498 | 128 | 0.38209 | 0.20447 | 0.26639 | 6570.33863 |
| 0.8 | 8764 | 178 | 512 | 114 | 0.39041 | 0.18211 | 0.24837 | 6700.45987 |
| 0.81 | 8800 | 142 | 522 | 104 | 0.42276 | 0.16613 | 0.23853 | 6769.4398 |
| 0.82 | 8825 | 117 | 534 | 92 | 0.44019 | 0.14696 | 0.22036 | 6880.74833 |
| 0.83 | 8849 | 93 | 544 | 82 | 0.46857 | 0.13099 | 0.20474 | 6968.54097 |
| 0.84 | 8866 | 76 | 557 | 69 | 0.47586 | 0.11022 | 0.17899 | 7104.93311 |
| 0.85 | 8882 | 60 | 567 | 59 | 0.4958 | 0.09425 | 0.15839 | 7205.26756 |
| 0.86 | 8900 | 42 | 577 | 49 | 0.53846 | 0.07827 | 0.13668 | 7302.46656 |
| 0.87 | 8912 | 30 | 578 | 48 | 0.61538 | 0.07668 | 0.13636 | 7296.19565 |
| 0.88 | 8924 | 18 | 591 | 35 | 0.66038 | 0.05591 | 0.10309 | 7440.42642 |
| 0.89 | 8928 | 14 | 596 | 30 | 0.68182 | 0.04792 | 0.08955 | 7496.86455 |
| 0.9 | 8931 | 11 | 609 | 17 | 0.60714 | 0.02716 | 0.05199 | 7655.20485 |
| 0.91 | 8937 | 5 | 615 | 11 | 0.6875 | 0.01757 | 0.03427 | 7721.04933 |
| 0.92 | 8938 | 4 | 619 | 7 | 0.63636 | 0.01118 | 0.02198 | 7769.64883 |
| 0.93 | 8941 | 1 | 622 | 4 | 0.8 | 0.00639 | 0.01268 | 7802.57107 |
| 0.94 | 8941 | 1 | 624 | 2 | 0.66667 | 0.00319 | 0.00636 | 7827.65468 |
| 0.95 | 8942 | 0 | 625 | 1 | 1.0 | 0.0016 | 0.00319 | 7838.62876 |

## Tree SHAP

Contributions explain XGBoost's log-odds margin via XGBoost's exact Tree SHAP because the SHAP native extension could not load. The three reconstructed margins agree within 0.0001.

| Feature | Mean absolute SHAP |
| --- | --- |
| rider_load | 0.43696001172065735 |
| distance_km | 0.4178600013256073 |
| payment_mode_cod | 0.39932000637054443 |
| order_value_inr | 0.39879998564720154 |
| promo_used | 0.20601999759674072 |

| Risk | Order | Probability | Base margin | Top signed contributions | Reconstructed margin | Raw margin |
| --- | --- | --- | --- | --- | --- | --- |
| Highest | 107570 | 0.93563 | 0.02688 | distance_km +0.73932, weather_heavy_rain +0.65331, payment_mode_cod +0.50857 | 2.67664 | 2.67664 |
| Median | 103873 | 0.30933 | 0.02688 | promo_used -0.38036, payment_mode_cod -0.33135, distance_km +0.25929 | -0.80327 | -0.80327 |
| Lowest | 100533 | 0.02884 | 0.02688 | order_value_inr -1.26603, rider_load -0.92139, distance_km -0.54029 | -3.51665 | -3.51665 |

Order 107570 is in the highest risk example. Its distance km signal raises the model's estimated cancellation risk most.

Order 103873 is in the median risk example. Its promo used signal lowers the model's estimated cancellation risk most.

Order 100533 is in the lowest risk example. Its order value inr signal lowers the model's estimated cancellation risk most.

Saved pipeline: 42,362 bytes. SHA-256: `2e9acf5f22858dde11052b5cfbc9d06ec854ff768e0971c72693d219c2e402ab`.
