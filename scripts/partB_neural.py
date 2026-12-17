import json

import joblib
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import load_splits
from src.neural import CancellationMLP, logits
from src.paths import MODELS, REPORTS, SEED
from src.reporting import frame_table, write_report
from src.risk import compare_risk, cost_sweep


def tensors(transform, frame):
    return (torch.as_tensor(transform.transform(frame), dtype=torch.float32),
            torch.as_tensor(frame["cancelled"].to_numpy(), dtype=torch.float32))


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    train, test = load_splits()
    fit, validation = train_test_split(train, test_size=.2, stratify=train["cancelled"], random_state=SEED)
    stage2 = joblib.load(MODELS / "cancel_pipeline.joblib")
    transformer = stage2[:-1]
    x_fit, y_fit = tensors(transformer, fit)
    x_val, y_val = tensors(transformer, validation)
    x_test, y_test = tensors(transformer, test)
    inputs = x_fit.shape[1]
    model = CancellationMLP(inputs)
    expected = (inputs * 64 + 64) + (64 * 32 + 32) + (32 + 1) + 2 * (64 + 32)
    actual = sum(p.numel() for p in model.parameters())
    assert expected == actual
    print(f"MLP parameter counts {expected}/{actual}.")
    loader = DataLoader(TensorDataset(x_fit, y_fit), batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y_fit == 0).sum() / y_fit.sum())
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=2)
    path = MODELS / "cancel_mlp.pt"
    best_ap, best_epoch = -1., 0
    rows = []
    for epoch in range(1, 61):
        model.train()
        total_loss = 0.
        lr = optimizer.param_groups[0]["lr"]
        for features, labels in loader:
            optimizer.zero_grad()
            prediction = model(features)
            loss = loss_fn(prediction, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        val_logits = logits(model, x_val)
        ap = average_precision_score(y_val.numpy(), val_logits.sigmoid().numpy())
        rows.append((epoch, total_loss / len(y_fit), ap, lr))
        scheduler.step(ap)
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_logits = val_logits.clone()
            torch.save(model.state_dict(), path)
        if epoch - best_epoch >= 8:
            break

    assert path.stat().st_size < 25_000_000
    restored = CancellationMLP(inputs)
    restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    validation_logits = logits(restored, x_val)
    torch.testing.assert_close(validation_logits, best_logits, atol=1e-6, rtol=0)
    _, threshold = cost_sweep(y_val.numpy(), validation_logits.sigmoid().numpy())
    stage2_cutoff = json.loads((MODELS / "cancel_threshold.json").read_text())["threshold"]
    table = pd.DataFrame([
        {"Model": "Stage 2", **compare_risk(y_test.numpy(), stage2.predict_proba(test)[:, 1], stage2_cutoff)},
        {"Model": "MLP", **compare_risk(y_test.numpy(), logits(restored, x_test).sigmoid().numpy(), threshold)},
    ])
    a, b = table.iloc[0], table.iloc[1]
    if b.PR_AUC > a.PR_AUC and b.cost_per_1000 < a.cost_per_1000:
        recommendation = ("The MLP deserves a monitored pilot because it improves both held-out ranking and operating cost. "
                          "Keep Stage 2 as the interpretable production fallback while validating the gain across repeat samples.")
    else:
        recommendation = ("Serve the Stage 2 classifier. The MLP does not improve both ranking and operating cost. "
                          "Stage 2 is easier to inspect with coefficients or tree explanations, which helps support review alerts.")
    write_report(
        REPORTS / "partB_neural_challenger.md",
        "# Neural cancellation challenger",
        f"The MLP consumes {inputs} columns from Stage 2's saved preprocessing. The hidden layers are 64 and 32 units "
        "with batch normalisation before each ReLU. He initialisation and weighted binary cross-entropy operate on logits.",
        f"Parameter count by formula ({inputs}×64 + 64 + 64×32 + 32 + 32×1 + 1 + 2×(64+32)) is {expected}. "
        f"PyTorch counts {actual}. The shuffled mini-batches contain up to 256 orders.",
        "## Training history",
        frame_table(pd.DataFrame(rows, columns=["Epoch", "Training loss", "Validation PR-AUC", "Learning rate"])),
        f"Best validation PR-AUC {best_ap:.5f} at epoch {best_epoch}. "
        f"{'Early stopping reached patience 8' if epoch - best_epoch >= 8 else 'Training reached the epoch cap'} at epoch {epoch}. "
        "The validation logits from the reloaded checkpoint match within 1e-6.",
        "## Held-out comparison",
        "The network threshold minimises the Stage 2 cost rule on the stratified 20% training validation split. "
        "The Stage 2 threshold was chosen using out-of-fold training predictions.",
        frame_table(table[["Model", "threshold", "PR_AUC", "recall", "precision", "cost_per_1000"]]),
        recommendation,
    )
    print(f"MLP stopped at epoch {epoch}, best {best_epoch}. Reload passed. Test PR-AUC {b.PR_AUC:.5f}.")


if __name__ == "__main__":
    main()
