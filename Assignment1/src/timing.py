"""Wall-clock profiling helpers (same procedure for every model)."""
from __future__ import annotations

import time
from typing import Callable

import numpy as np


def timed(fn: Callable, *args, **kwargs):
    """Run fn and return (result, seconds)."""
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def inference_ms_per_1k(predict: Callable, X, repeats: int = 5, warmup: int = 1) -> dict:
    """Score the whole array `repeats` times after `warmup` runs.
    Returns median and spread in milliseconds per 1,000 flows."""
    n = len(X)
    for _ in range(warmup):
        predict(X)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict(X)
        times.append(time.perf_counter() - t0)
    per1k = np.array(times) / (n / 1000) * 1000
    return {"ms_per_1k_median": float(np.median(per1k)), "ms_per_1k_min": float(per1k.min()),
            "ms_per_1k_max": float(per1k.max()), "n_flows": n, "repeats": repeats}
