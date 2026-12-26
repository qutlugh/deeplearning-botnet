"""Phishing URLs: loading, domain-grouped split, normalisation, character encoding."""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import DATA_RAW, SEED

# index 0 fills short URLs, index 1 replaces characters not seen in training
PAD, UNK = 0, 1


def load_urls() -> pd.DataFrame:
    """Columns: URL, Domain, y (1 = phishing). The raw file uses 1 = legitimate, so we invert it."""
    # utf-8-sig removes the invisible BOM mark at the start of the file
    df = pd.read_csv(DATA_RAW / "PhiUSIIL_Phishing_URL_Dataset.csv",
                     encoding="utf-8-sig", usecols=["URL", "Domain", "label"])
    # invert the label: 1 (legitimate) becomes 0, 0 (phishing) becomes 1
    df["y"] = 1 - df["label"]
    return df.drop(columns="label")


def add_split(df: pd.DataFrame) -> pd.DataFrame:
    """70/15/15 split in which every Domain belongs to exactly one part."""
    # step 1: 70 % of the domains go to train
    first = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=SEED)
    train_idx, rest_idx = next(first.split(df, groups=df["Domain"]))
    # step 2: the remaining domains are divided equally between validation and test
    second = GroupShuffleSplit(n_splits=1, train_size=0.50, random_state=SEED)
    val_pos, test_pos = next(second.split(rest_idx, groups=df["Domain"].to_numpy()[rest_idx]))

    # write the name of the part next to every row
    split = np.empty(len(df), dtype=object)
    split[train_idx] = "train"
    split[rest_idx[val_pos]] = "val"
    split[rest_idx[test_pos]] = "test"
    return df.assign(split=split)


def normalise(url: str) -> str:
    """Format check: remove the scheme, a leading www. and a trailing slash."""
    # lower-case and remove the scheme
    url = re.sub(r"^https?://", "", url.lower())
    # remove www. only at the beginning
    url = re.sub(r"^www\.", "", url)
    # remove one trailing slash
    return url[:-1] if url.endswith("/") else url


def build_vocab(urls) -> dict:
    """Character -> index. Build it from the training split only."""
    # sorting makes the indices the same in every run
    chars = sorted(set("".join(urls)))
    return {c: i + 2 for i, c in enumerate(chars)}  # 0 = padding, 1 = unknown


def encode_urls(urls, vocab: dict, max_len: int) -> np.ndarray:
    """Cut each URL to max_len characters and pad it on the right with zeros."""
    # start with a matrix full of padding
    out = np.full((len(urls), max_len), PAD, dtype=np.int64)
    for row, url in enumerate(urls):
        # translate each character; unknown ones get index 1
        ids = [vocab.get(c, UNK) for c in url[:max_len]]
        out[row, :len(ids)] = ids
    return out
