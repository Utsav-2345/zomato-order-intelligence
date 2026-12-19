# Zomato Order Intelligence Platform

A Masai capstone project using synthetic food delivery data.

## Reproduce the data audit

Run from the repository root with Python 3.12.

```sh
python -m pip install -r requirements.txt
python data/generate_data.py
python -m src.splits
python -m scripts.partA_clean_and_audit
```

See [the data audit](reports/partA_data_audit.md) for the cleaning counts, training summaries, and statistical tests.

## ETA baseline

Run `python -m scripts.partB_eta_baseline` after generating the splits.
The baseline predicts the mean training ETA for every order and reports held-out RMSE in minutes.
The shared feature code derives checkout-time predictors and keeps outcomes outside the input columns.

Run `python -m scripts.partB_eta` to compare the ETA models and save the chosen pipeline, experiment log, and [evaluation report](reports/partB_eta_model.md).

## Cancellation risk

Run `python -m scripts.partB_cancel` to compare classifiers and select a threshold using training out-of-fold probabilities.
The pipeline and selected threshold are saved under models. See [the cancellation-risk report](reports/partB_cancel_risk.md) for the validation and held-out results.

## Neural cancellation challenger

Run `python -m scripts.partB_neural` after the cancellation classifier.
The script trains a weighted MLP, selects its checkpoint on validation precision–recall AUC, and compares held-out performance and cost.
See [the neural challenger report](reports/partB_neural_challenger.md).

## Customer and basket analysis

Run `python -m scripts.partC_customer_intelligence` to profile customers, compare basket anomaly detectors, and evaluate item-based restaurant recommendations.
See [the customer intelligence report](reports/partC_customer_intelligence.md) for clustering, PCA, anomaly detection, and recommendation results.

## Support policies

Run `python -m scripts.partD_build_index` to rebuild the Chroma index, then run `python -m scripts.partD_evaluate`.
The free offline path uses the deterministic language-model stub, normalised TF-IDF vectors and BM25 with reciprocal rank fusion.
The re-ranking fallback repeats hybrid retrieval. External model downloads were inaccessible from the setup environment.
See [the support report](reports/partD_support_assistant.md) for the retrieval, refusal and guardrail results.

## Serve the API

Generate the model files and rebuild the policy index before starting the server.

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

| Route | Response |
| --- | --- |
| GET / | Welcome message |
| GET /health | Health status |
| GET /info | Feature lists and model versions |
| POST /predict/eta | ETA in minutes |
| POST /predict/cancel-risk | Probability, flag and threshold |
| POST /support/ask | Policy answer, source IDs and guardrail decisions |

Run `python -m tests.api_checks` for API parity, invalid-input and injection checks.

## Release and monitoring checks

```sh
python -m scripts.partE_responsible_ai
python -m mlops.pipeline_gates
python -m mlops.pipeline_gates --demo-failure
python -m scripts.partE_verify
```

The deliberate gate failure exits with status `1`. The verification script runs both gate cases, checks API parity, and measures latency from 200 requests.
The [responsible AI report](reports/partE_serving_and_responsible_ai.md), [model documentation](docs/decisions.md), and [verification log](docs/verification_log.md) record the results.

## Data dictionary

All input files are synthetic and separate from any commercial dataset.

| orders.csv column | Definition |
| --- | --- |
| order_id | Unique order key after exact duplicates are removed |
| customer_id | Key into customers.csv |
| restaurant_id | Key into restaurants.csv |
| order_ts | Local order timestamp in YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM |
| city | Customer city with case, whitespace and Bengaluru/Bangalore variants |
| items | Basket item count, including deliberately invalid zeros |
| order_value_inr | Basket amount in Indian rupees, sometimes text such as INR 1,240 |
| distance_km | Restaurant-to-customer distance, with planted negative and missing entries |
| prep_time_min | Kitchen preparation time used as a checkout estimate in this exercise |
| rider_load | Orders assigned to the rider at the scoring snapshot |
| weather | clear, rain, heavy_rain or the raw missing marker NA |
| payment_mode | upi, card, cod or wallet |
| promo_used | Whether a promotion was applied (0/1) |
| delivery_time_min | Delivery duration in minutes, ETA target |
| cancelled | Whether the order was cancelled (0/1), cancellation target |
| refund_issued | Refund outcome (0/1), unavailable at checkout |

| Other source | Columns or keys |
| --- | --- |
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min and price_tier (1–3) |
| customers.csv | customer_id, city, monthly_orders, avg_order_value_inr, promo_share and late_night_share |
| interactions.csv | user_id, restaurant_id and rating (1–5). user_id belongs to a separate panel |
| tickets.csv | ticket_id, text and category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account) |
| help_center.json | doc_id and text for 18 fictional policies |
| golden_set.json | question and expected_doc_id for 16 retrieval questions |
| anomaly_truth.csv | order_id of each of 120 injected extreme baskets, used only to score the detectors |

The modelling splits add is_value_outlier, a flag based on training IQR fences.
