"""Loading and schema-level cleaning of the CIC-IDS2017 GeneratedLabelledFlows CSVs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_RAW, LABEL_COL

# file name -> (capture day, part of day)
FILES = {
    "Monday-WorkingHours.pcap_ISCX.csv": ("Monday", "full"),
    "Tuesday-WorkingHours.pcap_ISCX.csv": ("Tuesday", "full"),
    "Wednesday-workingHours.pcap_ISCX.csv": ("Wednesday", "full"),
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": ("Thursday", "morning"),
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": ("Thursday", "afternoon"),
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": ("Friday", "morning"),
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": ("Friday", "afternoon-portscan"),
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": ("Friday", "afternoon-ddos"),
}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"]
META_COLS = ["source_file", "day"]


def load_raw(data_dir: Path = DATA_RAW) -> pd.DataFrame:
    """Read all 8 CSVs (latin-1: labels contain byte 0x96), strip column names,
    tag every row with its source file and capture day."""
    frames = []
    for fname, (day, _part) in FILES.items():
        path = Path(data_dir) / fname
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()
        df["source_file"] = fname
        df["day"] = day
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def drop_empty_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Rows where every original column is empty (padding at the end of the
    Thursday WebAttacks file)."""
    data_cols = [c for c in df.columns if c not in META_COLS]
    mask = df[data_cols].isna().all(axis=1)
    return df.loc[~mask].reset_index(drop=True), int(mask.sum())


def normalize_labels(s: pd.Series) -> pd.Series:
    """'Web Attack \\x96 XSS' -> 'Web Attack - XSS', strip whitespace."""
    return (
        s.astype(str)
        .str.replace("\x96", "-", regex=False)
        .str.replace("�", "-", regex=False)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def parse_timestamps(ts: pd.Series) -> pd.Series:
    """Timestamps are day-first and, for most files, written on a 12-hour clock
    WITHOUT an AM/PM marker (afternoon 13:00-17:00 appears as 1:00-5:00).
    Capture ran roughly 08:40-17:10, so any hour < 8 is shifted by +12h."""
    t = pd.to_datetime(ts.astype(str).str.strip(), format="mixed", dayfirst=True)
    pm = t.dt.hour < 8
    return t + pd.to_timedelta(pm.astype(int) * 12, unit="h")


def find_duplicate_columns(df: pd.DataFrame, cols: list[str]) -> list[tuple[str, str]]:
    """Pairs of columns with identical content (checks hashes, then confirms)."""
    hashes = {c: pd.util.hash_pandas_object(df[c], index=False).sum() for c in cols}
    pairs = []
    seen: dict[int, str] = {}
    for c in cols:
        h = hashes[c]
        if h in seen and df[seen[h]].equals(df[c]):
            pairs.append((seen[h], c))
        else:
            seen.setdefault(h, c)
    return pairs


def to_numeric_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Coerce feature columns to float (some read as object because of 'Infinity'/'NaN' strings)."""
    out = df.copy()
    for c in feature_cols:
        if out[c].dtype == object:
            out[c] = pd.to_numeric(out[c].replace({"Infinity": np.inf, "-Infinity": -np.inf}), errors="coerce")
        out[c] = out[c].astype("float64")
    return out


def nan_inf_report(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Exact NaN / +Inf / -Inf counts per column (only columns with any)."""
    X = df[cols]
    rep = pd.DataFrame(
        {
            "NaN": X.isna().sum(),
            "+Inf": np.isposinf(X).sum(),
            "-Inf": np.isneginf(X).sum(),
        }
    )
    rep = rep[(rep > 0).any(axis=1)]
    return rep


def constant_report(df: pd.DataFrame, cols: list[str], near_thr: float = 0.999) -> pd.DataFrame:
    """nunique and share of the most frequent value; flags constant / near-constant."""
    rows = []
    n = len(df)
    for c in cols:
        vc = df[c].value_counts(dropna=False)
        rows.append(
            {
                "feature": c,
                "nunique": int(df[c].nunique(dropna=False)),
                "top_value": vc.index[0],
                "top_share": vc.iloc[0] / n,
            }
        )
    rep = pd.DataFrame(rows).set_index("feature")
    rep["constant"] = rep["nunique"] == 1
    rep["near_constant"] = (~rep["constant"]) & (rep["top_share"] >= near_thr)
    return rep.sort_values("top_share", ascending=False)


def binary_target(labels: pd.Series) -> pd.Series:
    return (labels != "BENIGN").astype("int8")


def class_table(df: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    if by is None:
        vc = df[LABEL_COL].value_counts()
        return pd.DataFrame({"count": vc, "pct": (100 * vc / vc.sum()).round(4)})
    return pd.crosstab(df[LABEL_COL], df[by]).reindex(columns=[d for d in DAY_ORDER if d in df[by].unique()])
