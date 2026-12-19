# Cancellation-risk model card

Model **XGBClassifier**. Version `2e9acf5f2285`.

## Intended use

Prioritise proactive confirmation and human review for orders with elevated risk.

## Training data

9,568 synthetic training orders and 2,392 held-out orders. Training positives 626. The operating cutoff comes from training out-of-fold cost.

## Metrics

Test PR-AUC 0.33213. At threshold 0.60, precision 0.21728, recall 0.56051, and cost INR 5449.41 per 1,000 orders.

| City | Orders | Positives | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.16988 | 0.45455 | 0.15052 | 0.17045 |
| Delhi | 450 | 25 | 0.15333 | 0.6 | 0.12706 | 0.21739 |
| Hyderabad | 426 | 29 | 0.15493 | 0.62069 | 0.12091 | 0.27273 |
| Mumbai | 525 | 29 | 0.19429 | 0.65517 | 0.16734 | 0.18627 |
| Pune | 473 | 41 | 0.16913 | 0.5122 | 0.13657 | 0.2625 |

## Limitations and ethics

Scores are model estimates and may be poorly calibrated. City-level positives are few. Monitor false alarms, validate costs on live outcomes and require staff judgement before intervening. Never automatically deny service from this score.
