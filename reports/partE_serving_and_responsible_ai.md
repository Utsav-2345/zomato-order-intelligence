# Serving and responsible AI

The FastAPI service loads both pipelines once and uses their fitted training transformations. The assistant uses the evaluated local index and threshold. The verification log records API parity, the release gates and local latency.

| Operation | Method and path |
| --- | --- |
| Welcome | GET / |
| Health | GET /health |
| Metadata | GET /info |
| ETA | POST /predict/eta |
| Cancel risk | POST /predict/cancel-risk |
| Support | POST /support/ask |

The ETA and cancellation request exposes 11 order-time features. ETA log confidence is a bounded relative-error proxy from fixed validation RMSE. Cancellation log confidence is the score mass assigned to the action class and may be uncalibrated. The support log keeps only the refusal outcome.

## Drift

PSI uses reference quantiles with duplicate edges removed and extends the first and last bins to infinity. For numeric features the KS tests omit missing values. Weather PSI preserves missingness as a category.

Training weather missing 193. Test weather missing 46. The shift adds 4 km to present distances and relabels 414 weather rows to reach 598/2392 heavy-rain rows.

### Train versus held-out test

| Feature | Model input | Bins | KS statistic | KS p-value | PSI | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| items | True | 6 | 0.008047658862876254 | 0.9996196957539176 | 0.00074 | No drift |
| order_value_inr | True | 10 | 0.013273411371237458 | 0.8861135851211139 | 0.00168 | No drift |
| distance_km | True | 10 | 0.014176842691299322 | 0.847073375807622 | 0.00309 | No drift |
| prep_time_min | True | 10 | 0.014360506265292339 | 0.832381302490443 | 0.00297 | No drift |
| rider_load | True | 5 | 0.004768656924080175 | 0.999999999992189 | 0.0009 | No drift |
| promo_used | True | 1 | 0.008047658862876254 | 0.9996196957539176 | 0.0 | No drift |
| weather | True | 4 | — | — | 0.00068 | No drift |

### Train versus shifted test

| Feature | Model input | Bins | KS statistic | KS p-value | PSI | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| items | True | 6 | 0.008047658862876254 | 0.9996196957539176 | 0.00074 | No drift |
| order_value_inr | True | 10 | 0.013273411371237458 | 0.8861135851211139 | 0.00168 | No drift |
| distance_km | True | 10 | 0.6178446143052324 | 3.41e-321 | 4.89453 | Significant drift |
| prep_time_min | True | 10 | 0.014360506265292339 | 0.832381302490443 | 0.00297 | No drift |
| rider_load | True | 5 | 0.004768656924080175 | 0.999999999992189 | 0.0009 | No drift |
| promo_used | True | 1 | 0.008047658862876254 | 0.9996196957539176 | 0.0 | No drift |
| weather | True | 4 | — | — | 0.23256 | Significant drift |

Investigate significant PSI on a model input over two consecutive batches once acquisition and sample size checks pass. Retrain only when held-out performance or operating cost has degraded, then re-run the release and city checks.

## Fairness by city

| City | Orders | Positives | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.16988 | 0.45455 | 0.15052 | 0.17045 |
| Delhi | 450 | 25 | 0.15333 | 0.6 | 0.12706 | 0.21739 |
| Hyderabad | 426 | 29 | 0.15493 | 0.62069 | 0.12091 | 0.27273 |
| Mumbai | 525 | 29 | 0.19429 | 0.65517 | 0.16734 | 0.18627 |
| Pune | 473 | 41 | 0.16913 | 0.5122 | 0.13657 | 0.2625 |

Demographic parity difference **0.04095**. Equal-opportunity difference **0.20063**. Selection ratio **0.78922** (flagged below 0.80).

Positives range from 25 to 41 per city, so a few orders can move the city rates. Collect more labelled positives in underrepresented locations and assess group calibration before rollout. This increases labelling effort and leaves short-term gaps unresolved.

## Privacy

Direct IDs below identify synthetic records or panel users and could enable linkage in a real equivalent. Free ticket text may contain personal details and is treated as sensitive. Pseudonymisation replaces identifying values with recoverable or linkable substitutes. Anonymisation removes reasonable means of re-identifying individuals. Exclude identifiers entirely from prediction logs because latency and aggregated operating metrics do not need linkage.

| Source | Column or JSON key | Classification |
| --- | --- | --- |
| orders.csv | order_id | Direct identifier |
| orders.csv | customer_id | Direct identifier |
| orders.csv | restaurant_id | Quasi-identifier |
| orders.csv | order_ts | Quasi-identifier |
| orders.csv | city | Quasi-identifier |
| orders.csv | items | Quasi-identifier |
| orders.csv | order_value_inr | Quasi-identifier |
| orders.csv | distance_km | Quasi-identifier |
| orders.csv | prep_time_min | Quasi-identifier |
| orders.csv | rider_load | Quasi-identifier |
| orders.csv | weather | Non-identifying |
| orders.csv | payment_mode | Quasi-identifier |
| orders.csv | promo_used | Non-identifying |
| orders.csv | delivery_time_min | Non-identifying |
| orders.csv | cancelled | Non-identifying |
| orders.csv | refund_issued | Non-identifying |
| restaurants.csv | restaurant_id | Quasi-identifier |
| restaurants.csv | cuisine | Non-identifying |
| restaurants.csv | rating | Non-identifying |
| restaurants.csv | avg_prep_min | Non-identifying |
| restaurants.csv | price_tier | Non-identifying |
| customers.csv | customer_id | Direct identifier |
| customers.csv | city | Quasi-identifier |
| customers.csv | monthly_orders | Quasi-identifier |
| customers.csv | avg_order_value_inr | Quasi-identifier |
| customers.csv | promo_share | Quasi-identifier |
| customers.csv | late_night_share | Quasi-identifier |
| anomaly_truth.csv | order_id | Direct identifier |
| interactions.csv | user_id | Direct identifier |
| interactions.csv | restaurant_id | Quasi-identifier |
| interactions.csv | rating | Non-identifying |
| tickets.csv | ticket_id | Direct identifier |
| tickets.csv | text | Quasi-identifier |
| tickets.csv | category | Non-identifying |
| help_center.json | doc_id | Non-identifying |
| help_center.json | text | Non-identifying |
| golden_set.json | question | Non-identifying |
| golden_set.json | expected_doc_id | Non-identifying |

## Human oversight

The primary cutoff minimises out-of-fold cost. The higher cutoff limits the human-review queue. Staff can verify the situation and override the recommendation. No band cancels an order automatically. The shared false-alert proxy does not price message and call staffing separately.

| Band | Intervention | Orders per 1,000 | Proxy INR per 1,000 | Cost implication |
| --- | --- | --- | --- | --- |
| p < 0.60 | No action | 830.68562 | 3461.53846 | Missed cancellations at INR 120 each |
| 0.60 ≤ p < 0.76 | Proactive confirmation message | 108.69565 | 1423.49498 | False alerts at INR 15 each under the shared cost model |
| p ≥ 0.76 | Human support call | 60.61873 | 564.38127 | False alerts at INR 15 each under the shared cost model |
