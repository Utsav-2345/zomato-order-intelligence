# Neural cancellation challenger

The MLP consumes 38 columns from Stage 2's saved preprocessing. The hidden layers are 64 and 32 units with batch normalisation before each ReLU. He initialisation and weighted binary cross-entropy operate on logits.

Parameter count by formula (38×64 + 64 + 64×32 + 32 + 32×1 + 1 + 2×(64+32)) is 4801. PyTorch counts 4801. The shuffled mini-batches contain up to 256 orders.

## Training history

| Epoch | Training loss | Validation PR-AUC | Learning rate |
| --- | --- | --- | --- |
| 1 | 1.214 | 0.26749 | 0.003 |
| 2 | 1.05714 | 0.29791 | 0.003 |
| 3 | 1.00141 | 0.2967 | 0.003 |
| 4 | 0.9707 | 0.29717 | 0.003 |
| 5 | 0.92671 | 0.29999 | 0.003 |
| 6 | 0.90397 | 0.30803 | 0.003 |
| 7 | 0.86666 | 0.28422 | 0.003 |
| 8 | 0.83381 | 0.27418 | 0.003 |
| 9 | 0.80181 | 0.25542 | 0.003 |
| 10 | 0.7562 | 0.25831 | 0.0015 |
| 11 | 0.7365 | 0.24931 | 0.0015 |
| 12 | 0.71335 | 0.261 | 0.0015 |
| 13 | 0.68648 | 0.24933 | 0.00075 |
| 14 | 0.6698 | 0.23994 | 0.00075 |

Best validation PR-AUC 0.30803 at epoch 6. Early stopping reached patience 8 at epoch 14. The validation logits from the reloaded checkpoint match within 1e-6.

## Held-out comparison

The network threshold minimises the Stage 2 cost rule on the stratified 20% training validation split. The Stage 2 threshold was chosen using out-of-fold training predictions.

| Model | threshold | PR_AUC | recall | precision | cost_per_1000 |
| --- | --- | --- | --- | --- | --- |
| Stage 2 | 0.6 | 0.33213 | 0.56051 | 0.21728 | 5449.41472 |
| MLP | 0.78 | 0.29708 | 0.40127 | 0.28507 | 5706.52174 |

Serve the Stage 2 classifier. The MLP does not improve both ranking and operating cost. Stage 2 is easier to inspect with coefficients or tree explanations, which helps support review alerts.
