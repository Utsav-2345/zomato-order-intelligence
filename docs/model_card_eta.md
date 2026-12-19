# ETA model card

Model **Lasso**. Version `8a8b7b88e550`.

## Intended use

Estimate delivery time at checkout with contemporaneous kitchen and rider estimates.

## Training data

9,568 synthetic training orders and 2,392 held-out orders. Preprocessing is part of the saved pipeline.

## Metrics

Test RMSE 4.92057 minutes. MAE 3.53655 minutes. R² 0.88870.

| City | Orders | RMSE minutes |
| --- | --- | --- |
| Bengaluru | 518 | 4.62063 |
| Delhi | 450 | 4.74387 |
| Hyderabad | 426 | 4.93585 |
| Mumbai | 525 | 4.82404 |
| Pune | 473 | 5.46617 |

## Limitations and ethics

Missing sensor data weakens estimates. Validate that upstream prep time and rider load are available at scoring. Display uncertainty and avoid using ETA to adjudicate worker performance. The synthetic results do not establish real-world performance.
