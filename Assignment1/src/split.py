"""Leakage-free, group-aware chronological splitting.

Idea
----
* A *group* is one capture minute of one day (`day|HH:MM`). Timestamps in the
  CSVs have minute resolution, so a minute is the finest time unit we can rely on,
  and all flows that started in the same minute always land in the same split.
* Each capture day is cut into *segments*: maximal runs of minutes that contain
  the same attack type (or no attack at all = benign segment).
* Inside every segment the minutes are assigned **chronologically**: the first
  ~70 % of the segment's rows -> train, the next ~15 % -> val, the last ~15 % -> test.
  This keeps time order (no row shuffling), keeps whole minutes together and still
  puts every attack scenario that lasts >= 3 minutes into all three splits.
* Sessions (Flow ID chains, see `add_session_ids`) that straddle a split boundary
  keep only their records in the earliest split, so session keys are disjoint too.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LABEL_COL, SPLIT_FRACTIONS

SPLITS = ["train", "val", "test"]


def add_groups(df: pd.DataFrame, ts_col: str = "ts", window: str = "1min") -> pd.DataFrame:
    out = df.copy()
    out["window"] = out[ts_col].dt.floor(window)
    out["group"] = out["day"] + "|" + out["window"].dt.strftime("%H:%M")
    return out


def _minute_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per group with its day, start time, row count and dominant attack."""
    attacks = df[df[LABEL_COL] != "BENIGN"]
    dom = attacks.groupby("group")[LABEL_COL].agg(lambda s: s.value_counts().index[0])
    g = df.groupby("group").agg(day=("day", "first"), window=("window", "first"), n=(LABEL_COL, "size"))
    g["attack"] = dom.reindex(g.index).fillna("BENIGN")
    return g.sort_values(["day", "window"])


def _segments(minutes: pd.DataFrame, bridge_min: int = 30) -> pd.Series:
    """Segment id per minute.

    1. Attack *episodes*: minutes whose dominant attack is the same type and which are
       at most `bridge_min` minutes apart are bridged together; the benign-only
       minutes in between are absorbed into the episode (so a sparse scenario such as
       Heartbleed or Bot forms ONE episode instead of many 1-minute fragments).
    2. Everything outside episodes forms benign segments.
    A new segment starts whenever the day or the (bridged) scenario changes."""
    m = minutes.copy()
    m["scen"] = "BENIGN"
    for day, d in m.groupby("day", sort=False):
        att = d[d["attack"] != "BENIGN"]
        for a, rows in att.groupby("attack"):
            times = rows["window"].sort_values()
            start = prev = times.iloc[0]
            for t in list(times.iloc[1:]) + [None]:
                if t is None or (t - prev) > pd.Timedelta(minutes=bridge_min):
                    span = (m["day"] == day) & (m["window"] >= start) & (m["window"] <= prev)
                    # do not overwrite a minute already dominated by another attack
                    m.loc[span & (m["attack"].isin(["BENIGN", a])), "scen"] = a
                    if t is not None:
                        start = t
                if t is not None:
                    prev = t
    key = m["day"] + "|" + m["scen"]
    new_seg = key.ne(key.shift())
    return new_seg.cumsum().rename("segment")


def assign_splits(df: pd.DataFrame, fractions: dict = SPLIT_FRACTIONS) -> tuple[pd.Series, pd.DataFrame]:
    """Return (split label per row, per-minute assignment table)."""
    minutes = _minute_table(df)
    minutes["segment"] = _segments(minutes)
    c_train = fractions["train"]
    c_val = fractions["train"] + fractions["val"]

    split_of_minute = {}
    for _, seg in minutes.groupby("segment", sort=False):
        n = seg["n"].to_numpy()
        k = len(seg)
        # position of each minute = share of the segment's rows strictly before its midpoint
        cum = (np.cumsum(n) - n / 2) / n.sum()
        lab = np.where(cum < c_train, "train", np.where(cum < c_val, "val", "test"))
        if k >= 3:
            # guarantee every split gets at least one minute of this segment
            if "test" not in lab:
                lab[-1] = "test"
            if "val" not in lab:
                lab[-2] = "val"
            if "train" not in lab:
                lab[0] = "train"
        split_of_minute.update(dict(zip(seg.index, lab)))

    minutes["split"] = pd.Series(split_of_minute)
    return df["group"].map(minutes["split"]), minutes


def add_session_ids(df: pd.DataFrame, ts_col: str = "ts", dur_col: str = "Flow Duration", gap: str = "1min") -> pd.DataFrame:
    """A *session* = chain of records with the same Flow ID (5-tuple) where each record
    starts no later than `gap` after the previous record of that 5-tuple ENDED
    (start + Flow Duration). CICFlowMeter cuts long connections into several records
    (flow timeout), and such records belong to one session.

    A plain Flow ID is NOT a session key: source ports are recycled (DoS Hulk cycles
    through the whole ephemeral range every few minutes), so the same 5-tuple
    reappears later as an unrelated connection. `gap` absorbs the minute resolution
    of the timestamps."""
    out = df.sort_values(["Flow ID", ts_col]).copy()
    dur = pd.to_timedelta(out[dur_col].clip(lower=0).fillna(0), unit="us")
    prev_end = (out[ts_col] + dur).shift()
    same_id = out["Flow ID"].eq(out["Flow ID"].shift())
    new = ~same_id | ((out[ts_col] - prev_end) > pd.Timedelta(gap))
    out["session"] = new.cumsum().astype("int64")
    return out.sort_index()


def enforce_session_disjoint(df: pd.DataFrame, split_col: str = "split", key: str = "session") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sessions that straddle a split boundary: keep the records in the earliest split,
    drop the records that fall in a later split (val after train, test after train/val)."""
    order = df[split_col].map({"train": 0, "val": 1, "test": 2})
    first = order.groupby(df[key]).transform("min")
    drop = order > first
    dropped = df.loc[drop]
    report = pd.crosstab(dropped[LABEL_COL], dropped[split_col]) if len(dropped) else pd.DataFrame()
    return df.loc[~drop].copy(), report


def overlap_report(df: pd.DataFrame, keys: list[str], split_col: str = "split") -> pd.DataFrame:
    rows = []
    for key in keys:
        sets = {s: set(df.loc[df[split_col] == s, key]) for s in SPLITS}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            rows.append({"key": key, "pair": f"{a} & {b}", "overlap": len(sets[a] & sets[b])})
    return pd.DataFrame(rows)


def drop_cross_split_duplicates(df: pd.DataFrame, feature_cols: list[str], split_col: str = "split") -> tuple[pd.DataFrame, dict]:
    """Remove val/test rows whose exact feature vector already exists in an earlier split.
    Also removes within-split (features + label) duplicates. Returns counts."""
    h = pd.util.hash_pandas_object(df[feature_cols], index=False)
    df = df.assign(_h=h.values)
    counts = {}
    # within split duplicates (same features and same label)
    within = df.duplicated(subset=["_h", LABEL_COL, split_col], keep="first")
    counts["within_split_dups"] = df.loc[within].groupby(split_col).size().to_dict()
    df = df.loc[~within]
    train_h = set(df.loc[df[split_col] == "train", "_h"])
    drop_val = (df[split_col] == "val") & df["_h"].isin(train_h)
    val_h = set(df.loc[(df[split_col] == "val") & ~drop_val, "_h"])
    drop_test = (df[split_col] == "test") & (df["_h"].isin(train_h) | df["_h"].isin(val_h))
    counts["cross_split_dups_removed"] = {"val": int(drop_val.sum()), "test": int(drop_test.sum())}
    df = df.loc[~(drop_val | drop_test)].drop(columns="_h")
    return df, counts


def split_class_table(df: pd.DataFrame, split_col: str = "split") -> pd.DataFrame:
    ct = pd.crosstab(df[LABEL_COL], df[split_col]).reindex(columns=SPLITS, fill_value=0)
    pct = (100 * ct / ct.sum()).round(3).add_suffix(" %")
    share = (100 * ct.div(ct.sum(axis=1), axis=0)).round(1).add_suffix(" row-share %")
    return pd.concat([ct, pct, share], axis=1)
