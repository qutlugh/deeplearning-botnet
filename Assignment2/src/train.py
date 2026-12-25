"""Training loop with class weighting and early stopping, shared by the CNN and the RNN."""
import copy
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@torch.no_grad()
def predict_scores(model, x, batch_size=1024) -> np.ndarray:
    """Scores between 0 and 1 for an integer array of shape (n, L)."""
    model.eval()
    device = next(model.parameters()).device
    parts = [torch.sigmoid(model(torch.as_tensor(x[i:i + batch_size], device=device))).cpu()
             for i in range(0, len(x), batch_size)]
    return torch.cat(parts).numpy()


def fit(model, x_train, y_train, x_val, y_val, device,
        epochs=10, batch_size=256, lr=1e-3, patience=2, seed=42):
    """Train until validation PR-AUC stops improving. Returns (best model, history)."""
    model.to(device)
    pos_weight = torch.tensor((y_train == 0).sum() / (y_train == 1).sum(), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    data = TensorDataset(torch.as_tensor(x_train), torch.as_tensor(y_train, dtype=torch.float32))
    loader = DataLoader(data, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    x_v = torch.as_tensor(x_val)
    y_v = torch.as_tensor(y_val, dtype=torch.float32)

    history, best_ap, best_state, bad_epochs = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        start, total = time.time(), 0.0
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(x_v[i:i + 1024].to(device)) for i in range(0, len(x_v), 1024)])
            val_loss = loss_fn(logits, y_v.to(device)).item()
        val_ap = average_precision_score(y_val, torch.sigmoid(logits).cpu().numpy())
        history.append({"epoch": epoch, "train_loss": total / len(data), "val_loss": val_loss,
                        "val_pr_auc": val_ap, "seconds": time.time() - start})
        print(f"epoch {epoch:2d}  train loss {total / len(data):.4f}  val loss {val_loss:.4f}  "
              f"val PR-AUC {val_ap:.5f}  {history[-1]['seconds']:.1f} s")

        if val_ap > best_ap:
            best_ap, best_state, bad_epochs = val_ap, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping: no improvement for {patience} epochs")
                break
    model.load_state_dict(best_state)
    return model, history
