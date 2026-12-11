"""Feature selection decisions and the train-only preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler

# ---------------------------------------------------------------- decisions
IDENTIFIER_DROPS = {
    "Flow ID": "Session identifier (5-tuple string); a model could memorise individual connections.",
    "Source IP": "Host identifier: the testbed has one attacker host per scenario, so IP == label proxy.",
    "Destination IP": "Host identifier: victims are fixed machines (e.g. 192.168.10.50), label proxy.",
    "Source Port": "Ephemeral port: noise / connection identifier, no behavioural meaning.",
    "Destination Port": "Service identifier tightly bound to the scenario (21/22 -> Patator, 80 -> DoS/Web); shortcut that does not generalise to new services.",
    "Timestamp": "Encodes WHEN the scripted attack ran; kept only (as `ts`) to build the split, never as a feature.",
    "day": "Capture day; Monday is 100% BENIGN, so it leaks the label.",
    "source_file": "CSV file name encodes the attack scenario (e.g. '...PortScan.pcap'), direct label leak.",
}

# Exact copies found by src.data.find_duplicate_columns (kept column -> dropped duplicate)
DUPLICATE_COLUMN_DROPS = {
    "Fwd Header Length.1": "Exact copy of 'Fwd Header Length' (CICFlowMeter export bug).",
    "Subflow Fwd Packets": "Exact copy of 'Total Fwd Packets'.",
    "Subflow Bwd Packets": "Exact copy of 'Total Backward Packets'.",
    "SYN Flag Count": "Exact copy of 'Fwd PSH Flags' (known CICFlowMeter flag-counting bug).",
    "CWE Flag Count": "Exact copy of 'Fwd URG Flags'.",
}

# Host / TCP-stack fingerprints: see leakage audit in notebook 01
FINGERPRINT_DROPS = {
    "Init_Win_bytes_forward": "Initial TCP window of the client = OS/TCP-stack fingerprint of the single attacker machine; acts as an attacker-ID proxy (like the IP) rather than describing attack behaviour.",
    "Init_Win_bytes_backward": "Initial TCP window of the server side = fingerprint of the specific victim server configuration; same shortcut risk.",
}

LABEL_COLS = ["Label", "y"]
META_KEEP = ["Flow ID", "ts", "day", "group", "session", "Label"]


def feature_columns(all_cols: list[str], constant_cols: list[str]) -> list[str]:
    drop = set(IDENTIFIER_DROPS) | set(DUPLICATE_COLUMN_DROPS) | set(FINGERPRINT_DROPS) | set(constant_cols)
    skip = drop | {"Label", "ts", "window", "group", "session", "split", "y"}
    return [c for c in all_cols if c not in skip]


def single_feature_auc(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """ROC-AUC of every feature used alone as a score (folded to >= 0.5)."""
    out = {}
    for c in X.columns:
        x = X[c].replace([np.inf, -np.inf], np.nan).fillna(X[c].median())
        try:
            a = roc_auc_score(y, x)
        except ValueError:
            a = 0.5
        out[c] = max(a, 1 - a)
    return pd.Series(out).sort_values(ascending=False)


# ---------------------------------------------------------------- preprocessing
def signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def inf_to_nan(X):
    X = np.array(X, dtype=np.float64, copy=True)
    X[~np.isfinite(X)] = np.nan
    return X


def make_preprocessor() -> Pipeline:
    """inf->NaN, signed log1p (flow features are extremely heavy-tailed),
    median imputation and RobustScaler. MUST be fitted on train only."""
    return Pipeline(
        [
            ("inf_to_nan", FunctionTransformer(inf_to_nan, feature_names_out="one-to-one")),
            ("signed_log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using train quantile bins."""
    e = expected[np.isfinite(expected)]
    a = actual[np.isfinite(actual)]
    qs = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    pe = np.histogram(e, qs)[0] / len(e)
    pa = np.histogram(a, qs)[0] / len(a)
    pe, pa = np.clip(pe, 1e-6, None), np.clip(pa, 1e-6, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))
