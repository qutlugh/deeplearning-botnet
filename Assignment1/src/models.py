"""PyTorch MLP for flow classification (Part C)."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as Fnn


def _norm(kind: str, dim: int) -> nn.Module:
    if kind == "layer":
        return nn.LayerNorm(dim)
    if kind == "batch":
        return nn.BatchNorm1d(dim)
    raise ValueError(kind)


class ResidualBlock(nn.Module):
    """Pre-norm residual block:  x + Dropout(W2 · GELU(W1 · Norm(x))).

    The identity path lets gradients flow straight to early layers, so the deeper
    network trains as easily as a shallow one; the block only has to learn a correction."""

    def __init__(self, dim: int, dropout: float, norm: str = "layer", expansion: int = 2):
        super().__init__()
        self.norm = _norm(norm, dim)
        self.fc1 = nn.Linear(dim, dim * expansion)
        self.fc2 = nn.Linear(dim * expansion, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc2(self.drop(Fnn.gelu(self.fc1(self.norm(x)))))
        return x + self.drop(h)


class FlowMLP(nn.Module):
    """Input projection -> N residual blocks -> bottleneck -> 1 logit.

    residual=False replaces each residual block with a plain Norm-Linear-GELU-Dropout
    layer of the same width (used for the architecture ablation)."""

    def __init__(self, d_in: int, width: int = 256, n_blocks: int = 2, bottleneck: int = 64,
                 dropout: float = 0.2, norm: str = "layer", residual: bool = True):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, width), _norm(norm, width), nn.GELU(), nn.Dropout(dropout))
        if residual:
            self.blocks = nn.Sequential(*[ResidualBlock(width, dropout, norm) for _ in range(n_blocks)])
        else:
            self.blocks = nn.Sequential(*[
                nn.Sequential(nn.Linear(width, width), _norm(norm, width), nn.GELU(), nn.Dropout(dropout))
                for _ in range(n_blocks)
            ])
        self.head = nn.Sequential(_norm(norm, width), nn.Linear(width, bottleneck), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(bottleneck, 1))

    def forward(self, x):
        return self.head(self.blocks(self.inp(x))).squeeze(-1)


class FocalLoss(nn.Module):
    """Binary focal loss on logits (Lin et al., 2017):
    FL = -alpha_t (1 - p_t)^gamma log(p_t). Down-weights easy, well-classified flows
    (the millions of obvious benign ones) and focuses the gradient on hard examples."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, target):
        bce = Fnn.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p_t = torch.exp(-bce)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
