"""Score new URLs or HDFS log blocks with the saved detectors.

Usage:  python predict.py input.csv output.csv

The input needs a column "url" (CNN) or a column "events" (GRU, e.g. "E5 E22 E5" or "[E5,E22,E5]").
The output has the same rows plus score (0 to 1) and alert (0 or 1).
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from src.logs import encode_events, parse_events
from src.models import CharCNN, LogRNN
from src.train import predict_scores
from src.urls import encode_urls

# the saved models lie next to this script
MODELS = Path(__file__).resolve().parent / "models"


def score_urls(texts):
    # the checkpoint holds the weights, vocabulary, maximum length and threshold
    ckpt = torch.load(MODELS / "url_cnn.pt", map_location="cpu", weights_only=True)
    # rebuild the same architecture and load the trained weights; + 2 is for padding and unknown
    model = CharCNN(vocab_size=len(ckpt["vocab"]) + 2)
    model.load_state_dict(ckpt["state_dict"])
    # encode exactly as in training, then score
    x = encode_urls([t.strip() for t in texts], ckpt["vocab"], ckpt["max_len"])
    return predict_scores(model, x), ckpt["threshold"]


def score_events(texts):
    # the checkpoint holds the weights, vocabulary, maximum length and threshold
    ckpt = torch.load(MODELS / "log_rnn.pt", map_location="cpu", weights_only=True)
    # rebuild the same architecture and load the trained weights
    model = LogRNN(vocab_size=len(ckpt["vocab"]) + 2, cell=ckpt["cell"])
    model.load_state_dict(ckpt["state_dict"])
    # encode exactly as in training, then score
    x = encode_events([parse_events(t) for t in texts], ckpt["vocab"], ckpt["max_len"])
    return predict_scores(model, x), ckpt["threshold"]


def main():
    # two arguments: the input file and the output file
    parser = argparse.ArgumentParser(description="Score URLs or HDFS log blocks.")
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()

    # read everything as text, so the original columns are written back unchanged
    df = pd.read_csv(args.input, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    # column names are compared without spaces and capital letters
    columns = {c.strip().lower(): c for c in df.columns}
    # the column name decides which detector is used
    if "url" in columns:
        kind, column, scorer = "URLs", columns["url"], score_urls
    elif "events" in columns:
        kind, column, scorer = "log blocks", columns["events"], score_events
    else:
        raise SystemExit(f"The input needs a column 'url' or 'events'. Found: {list(df.columns)}")

    # rows without data cannot be scored: leave score and alert blank there and score the rest
    filled = df[column].str.strip(" []") != ""
    if not filled.any():
        raise SystemExit(f"Column '{column}' has no data.")
    if not filled.all():
        print(f"warning: no '{column}' value in data rows {(df.index[~filled] + 1).tolist()}, not scored")
    # score the rows and compare with the validation threshold
    score, threshold = scorer(df.loc[filled, column].tolist())
    df["score"] = pd.Series(score, index=df.index[filled])
    df["alert"] = pd.Series((score >= threshold).astype(int), index=df.index[filled]).reindex(df.index).astype("Int64")
    # save all columns; on the screen show only the scored column and the result
    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"{filled.sum()} {kind} scored, {df['alert'].sum()} alerts (threshold {threshold:.4f}) -> {args.output}")
    print(df[[column, "score", "alert"]].head().to_string(max_colwidth=60))


if __name__ == "__main__":
    main()
