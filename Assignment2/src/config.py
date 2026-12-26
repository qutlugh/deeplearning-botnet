"""Paths, seed and constants shared by all notebooks and predict.py."""
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic CUDA matmul

import numpy as np
import torch

# all paths are built from the project folder, so the code runs from any location
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
MODELS = ROOT / "models"
FIGURES = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"
PREDICTIONS = ROOT / "results" / "predictions"

# one seed for every split, model and shuffle, as the assignment requires
SEED = 42
# use the GPU for training when there is one
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = SEED) -> None:
    """Fix every random generator we use."""
    # Python, NumPy and PyTorch each have their own generator
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA
    # raise an error instead of silently using a non-deterministic operation
    torch.use_deterministic_algorithms(True)
