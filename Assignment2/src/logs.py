"""HDFS logs: loading, sampling, split, event encoding."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_RAW, SEED

PAD, UNK = 0, 1


def parse_events(text) -> list:
    """'[E5,E22,E5]' or 'E5 E22 E5' -> ['E5', 'E22', 'E5']."""
    return str(text).strip().strip("[]").replace(",", " ").split()


def load_blocks(n=150_000) -> pd.DataFrame:
    """Stratified sample of n blocks. Columns: BlockId, events, y (1 = anomaly)."""
    # Event_traces.csv also has a Label column (the answer), so we read only these two
    traces = pd.read_csv(DATA_RAW / "Event_traces.csv", usecols=["BlockId", "Features"])
    labels = pd.read_csv(DATA_RAW / "anomaly_label.csv")
    df = traces.merge(labels, on="BlockId", validate="one_to_one")
    df["y"] = (df["Label"] == "Anomaly").astype(int)
    df, _ = train_test_split(df, train_size=n, stratify=df["y"], random_state=SEED)
    df = df.reset_index(drop=True)
    df["events"] = df["Features"].map(parse_events)
    return df[["BlockId", "events", "y"]]


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """70/15/15 by block, stratified. 'seen' = the exact sequence also occurs in train."""
    train_idx, rest = train_test_split(df.index, train_size=0.70, stratify=df["y"], random_state=SEED)
    val_idx, test_idx = train_test_split(rest, train_size=0.50, stratify=df.loc[rest, "y"], random_state=SEED)
    df = df.assign(split="train")
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    keys = df["events"].map(tuple)
    return df.assign(seen=keys.isin(set(keys[df["split"] == "train"])))


def build_vocab(sequences) -> dict:
    """Event ID -> index. Build it from the training split only."""
    events = sorted({e for seq in sequences for e in seq}, key=lambda e: int(e[1:]))
    return {e: i + 2 for i, e in enumerate(events)}  # 0 = padding, 1 = unknown


def encode_events(sequences, vocab: dict, max_len: int) -> np.ndarray:
    """Keep the first max_len events and pad on the right with zeros."""
    out = np.full((len(sequences), max_len), PAD, dtype=np.int64)
    for row, seq in enumerate(sequences):
        ids = [vocab.get(e, UNK) for e in seq[:max_len]]
        out[row, :len(ids)] = ids
    return out


def count_events(sequences, vocab: dict) -> np.ndarray:
    """Event counts per block, one column per event of the training vocabulary."""
    out = np.zeros((len(sequences), len(vocab)), dtype=np.float32)
    for row, seq in enumerate(sequences):
        for e in seq:
            if e in vocab:
                out[row, vocab[e] - 2] += 1
    return out
