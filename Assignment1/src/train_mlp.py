"""Training loop for FlowMLP: AdamW, imbalance-aware loss, cosine LR,
early stopping on validation PR-AUC with best-checkpoint restoration."""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
from torch import nn

from .config import set_seed
from .metrics import pr_auc
from .models import FlowMLP, FocalLoss, count_params


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    width: int = 256
    n_blocks: int = 2
    bottleneck: int = 64
    dropout: float = 0.2
    norm: str = "layer"
    residual: bool = True
    loss: str = "bce"            # "bce" (BCEWithLogits + pos_weight), "focal", or "bce_plain" (unweighted reference)
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    batch_size: int = 2048
    max_epochs: int = 40
    patience: int = 6            # epochs without val PR-AUC improvement
    min_delta: float = 1e-4
    scheduler: str = "cosine"    # "cosine" or "none"
    seed: int = 42
    extra: dict = field(default_factory=dict)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_proba(model: nn.Module, X, batch_size: int = 65536, dev: torch.device | None = None) -> np.ndarray:
    dev = dev or next(model.parameters()).device
    model.eval()
    Xt = X if isinstance(X, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(X))
    out = []
    for i in range(0, len(Xt), batch_size):
        xb = Xt[i:i + batch_size].to(dev, non_blocking=True)
        out.append(torch.sigmoid(model(xb)).float().cpu())
    return torch.cat(out).numpy()


def build_model(d_in: int, cfg: TrainConfig) -> FlowMLP:
    return FlowMLP(d_in, cfg.width, cfg.n_blocks, cfg.bottleneck, cfg.dropout, cfg.norm, cfg.residual)


def train(X_train, y_train, X_val, y_val, cfg: TrainConfig, verbose: bool = False):
    """Returns (model with BEST weights restored, history list, info dict)."""
    set_seed(cfg.seed)
    dev = device()
    Xtr = torch.from_numpy(X_train).to(dev)
    ytr = torch.from_numpy(y_train.astype(np.float32)).to(dev)
    Xva = torch.from_numpy(X_val).to(dev)
    yva_np = y_val.astype(np.float32)
    yva = torch.from_numpy(yva_np).to(dev)

    model = build_model(X_train.shape[1], cfg).to(dev)
    n_pos = float(y_train.sum()); n_neg = float(len(y_train) - n_pos)
    pos_weight = torch.tensor(n_neg / n_pos, device=dev)          # computed on TRAIN only
    if cfg.loss == "bce":
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif cfg.loss == "bce_plain":                                 # reference: no imbalance handling
        crit = nn.BCEWithLogitsLoss()
    elif cfg.loss == "focal":
        crit = FocalLoss(cfg.focal_alpha, cfg.focal_gamma)
    else:
        raise ValueError(cfg.loss)
    plain_bce = nn.BCEWithLogitsLoss()                           # unweighted val loss for the curves

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs) if cfg.scheduler == "cosine" else None
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)

    history, best_score, best_state, best_epoch, bad = [], -np.inf, None, -1, 0
    t_start = time.perf_counter()
    n = len(Xtr)
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=gen)   # shuffle WITHIN train only
        tot, cnt = 0.0, 0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 2:            # BatchNorm needs >1 sample
                continue
            logits = model(Xtr[idx])
            loss = crit(logits, ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx); cnt += len(idx)
        if sched:
            sched.step()

        model.eval()
        with torch.no_grad():
            logits_va = torch.cat([model(Xva[j:j + 65536]) for j in range(0, len(Xva), 65536)])
            val_loss_w = crit(logits_va, yva).item()
            val_loss = plain_bce(logits_va, yva).item()
            p_va = torch.sigmoid(logits_va).cpu().numpy()
        score = pr_auc(yva_np, p_va)
        history.append({"epoch": epoch, "train_loss": tot / cnt, "val_loss": val_loss_w, "val_bce_unweighted": val_loss,
                        "val_pr_auc": score, "lr": opt.param_groups[0]["lr"], "elapsed_s": time.perf_counter() - t_start})
        if verbose:
            print(f"ep {epoch:3d} train {tot / cnt:.4f} val {val_loss_w:.4f} val PR-AUC {score:.4f}")
        if score > best_score + cfg.min_delta:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())        # checkpoint
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    train_s = time.perf_counter() - t_start
    model.load_state_dict(best_state)                             # restore best checkpoint
    info = {"best_epoch": best_epoch, "best_val_pr_auc": best_score, "epochs_run": len(history),
            "train_s": train_s, "params": count_params(model), "pos_weight": float(pos_weight), "device": str(dev),
            "config": asdict(cfg)}
    return model, history, info
