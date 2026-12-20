# Zomato Order Intelligence Platform

A Masai capstone project using synthetic food delivery data.

## Reproduce the data audit

Use Python 3.12. Create a virtual environment with `python -m venv .venv`.
Activate it with `source .venv/bin/activate` on Bash or `. .\.venv\Scripts\Activate.ps1` on PowerShell.
Run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python data/generate_data.py
python -m src.splits
python -m scripts.partA_clean_and_audit
```

The generator prints 12,400 orders and 400 duplicates. Splitting prints 9,568 training and 2,392 test rows. The audit prints 11,960 cleaned rows and the NumPy parity difference.

See [the data audit](reports/partA_data_audit.md) for the cleaning counts, training summaries, and statistical tests.

## ETA baseline

Run `python -m scripts.partB_eta_baseline` after generating the splits.
The baseline predicts the mean training ETA for every order and reports held-out RMSE in minutes (14.750).
The shared feature code derives checkout-time predictors and keeps outcomes outside the input columns.

Run `python -m scripts.partB_eta` to compare the ETA models and save the chosen pipeline, experiment log, and [evaluation report](reports/partB_eta_model.md). The selected Lasso pipeline has test RMSE 4.921 minutes.

## Cancellation risk

Run `python -m scripts.partB_cancel` to compare classifiers and select a threshold using training out-of-fold probabilities.
The weighted XGBoost classifier reports test PR-AUC 0.33213 and the 0.60 operating threshold. The pipeline and selected threshold are saved under models. See [the cancellation-risk report](reports/partB_cancel_risk.md) for the validation and held-out results.

## Neural cancellation challenger

Run `python -m scripts.partB_neural` after the cancellation classifier.
The script trains a weighted MLP, selects its checkpoint on validation precision–recall AUC, and compares held-out performance and cost.
The checkpoint reload check passes and the neural model reports test PR-AUC 0.29708. See [the neural challenger report](reports/partB_neural_challenger.md).

## Customer and basket analysis

Run `python -m scripts.partC_customer_intelligence` to profile customers, compare basket anomaly detectors, and evaluate item-based restaurant recommendations.
The run reports three segments, an absolute z-score anomaly detector, and item-based RMSE 1.00545. See [the customer intelligence report](reports/partC_customer_intelligence.md) for clustering, PCA, anomaly detection, and recommendation results.

## Support policies

Run `python -m scripts.partD_build_index` to rebuild the Chroma index, then run `python -m scripts.partD_evaluate`.
The free offline path uses the deterministic language-model stub, normalised TF-IDF vectors and BM25 with reciprocal rank fusion.
The re-ranking fallback repeats hybrid retrieval. External model downloads were inaccessible from the setup environment.
Index creation prints 18 policies and 359 dimensions. Evaluation prints 100 tickets, 16 golden questions, Hybrid RRF, and a 0.25 threshold. See [the support report](reports/partD_support_assistant.md) for the retrieval, refusal and guardrail results.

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

The responsible AI script writes drift and city-fairness tables. All three regular release gates pass. The deliberate gate failure exits with status `1`. The verification script runs both gate cases, checks API parity, and measures latency from 200 requests.
The [responsible AI report](reports/partE_serving_and_responsible_ai.md), [model documentation](docs/decisions.md), and [verification log](docs/verification_log.md) record the results.

## Offline resources and container

The assistant uses the brief's deterministic model stub for routing, extractive policy answers and the five-dimension judge. Hugging Face model downloads were inaccessible from the default workspace connection. The persisted Chroma index uses normalised TF-IDF as its cosine retrieval fallback. The re-ranked row repeats hybrid RRF because no cross-encoder ran. The sparse vectors miss many paraphrases, as measured in the support report. XGBoost's exact Tree SHAP contributions cover the local Windows SHAP-extension fallback. No API key is needed.

```sh
docker build -t order-intelligence-capstone .
docker run --rm -p 127.0.0.1:8000:8000 order-intelligence-capstone
```

The image builds its Chroma index from the bundled policies and serves all six routes without a mounted index or an API key. Run `python -m scripts.partE_verify --require-docker` from the repository root to build the image, start it and test the six routes over HTTP. The command fails if the Linux Docker engine is unavailable and records the results in `docs/verification_log.md` when it succeeds.

## Layout

| Path | Contents |
| --- | --- |
| data/ | Supplied generator, eight generated files, train/test splits and support fixtures/settings |
| src/ | Cleaning, shared feature engineering, reports and model helpers |
| scripts/ | Reproducible steps for Parts A–E |
| reports/ | Seven generated Markdown reports |
| experiments/experiment_log.csv | ETA runs, training data hash and final-only test metrics |
| models/ | ETA pipeline, cancellation pipeline, cancellation cutoffs and MLP weights |
| prompts/ | Zero-shot triage, few-shot triage, grounded answer and judge rubric |
| app/, guardrails/, mlops/, tests/ | API, safety checks, pipeline gates, monitoring and verification |
| docs/ | Verification evidence, model cards and decision records |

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
