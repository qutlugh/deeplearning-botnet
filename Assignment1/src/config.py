"""Project-wide paths and constants."""
from pathlib import Path
import os
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
CHECKPOINTS = RESULTS / "checkpoints"

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, TABLES, CHECKPOINTS):
    _p.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 1024, 2026]
DEFAULT_SEED = 42

# Split proportions (by rows, achieved through whole 1-minute groups).
# Targets are set slightly below 70/15/15 for train because session de-overlap and
# cross-split de-duplication remove rows from val/test only; final shares are reported.
SPLIT_TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_FRACTIONS = {"train": 0.66, "val": 0.17, "test": 0.17}
# Width of a group (timestamps have minute resolution)
GROUP_WINDOW = "1min"
# Attack scenario held out of train/val/test entirely -> regime-shift slice (Part D)
SHIFT_HOLDOUT = "DDoS"

LABEL_COL = "Label"
BENIGN = "BENIGN"


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Make numpy / random / torch deterministic as far as possible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
