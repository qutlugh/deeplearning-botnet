"""Builds notebooks/01_urls_baseline.ipynb."""
from pathlib import Path

from nb import build

CELLS = [
("md", """
# 01 · Phishing URLs: data, split by domain, TF-IDF baseline (Task 1)

Labels: **1 = phishing, 0 = legitimate**. URLs are treated as plain strings and are never opened."""),
("code", """
import sys, time
sys.path.insert(0, "..")
import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from src.config import FIGURES, MODELS, SEED, TABLES, set_seed
from src.metrics import best_threshold, evaluate
from src.urls import add_split, load_urls, normalise
set_seed()"""),
("md", "## 1.1 Data overview and class comparison"),
("code", """
df = load_urls()   # keeps URL, Domain, label and inverts the label: 1 = phishing
print(f"rows: {len(df):,}   unique domains: {df.Domain.nunique():,}   repeated URLs: {df.URL.duplicated().sum()}")
df.y.value_counts().rename({0: "legitimate (0)", 1: "phishing (1)"}).to_frame("rows").assign(share=lambda t: (t.rows / len(df)).round(4))"""),
("code", """
rest = df.URL.str.replace(r"^https?://", "", regex=True)   # URL without the scheme
features = pd.DataFrame({
    "starts with https://": df.URL.str.startswith("https://"),
    "contains www.": df.URL.str.contains("www.", regex=False),
    "starts with https://www.": df.URL.str.startswith("https://www."),
    "has a / after the domain": rest.str.contains("/", regex=False),
})
comparison = features.groupby(df.y).mean().T.rename(columns={0: "legitimate", 1: "phishing"})
length = df.groupby("y").URL.apply(lambda s: s.str.len().median())
comparison.loc["median URL length"] = [length[0], length[1]]
comparison.to_csv(TABLES / "T1_class_comparison.csv")

fig, ax = plt.subplots(figsize=(8, 3.2))
bins = np.arange(10, 152, 3)
for label, name, color in [(0, "legitimate", "#2a78d6"), (1, "phishing", "#e34948")]:
    ax.hist(df.URL[df.y == label].str.len().clip(upper=150), bins=bins, alpha=.6, label=name, color=color)
ax.set(xlabel="URL length (values above 150 are shown at 150)", ylabel="URLs", title="URL length by class")
ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "T1_url_length.png", dpi=150); plt.show()
comparison.round(4)"""),
("code", """
# How good is the shortcut alone? Rule: "phishing if the URL does not start with https://www."
rule = (~features["starts with https://www."]).astype(int)
print(pd.crosstab(df.y, rule, rownames=["true"], colnames=["rule says phishing"]))
print("rule alone:", {k: round(v, 4) for k, v in evaluate(df.y, rule, 0.5).items()})"""),
("md", "## 1.2 Split by domain (70/15/15)"),
("code", """
df = add_split(df)   # GroupShuffleSplit, groups = Domain, seed 42
summary = df.groupby("split").agg(rows=("y", "size"), domains=("Domain", "nunique"), phishing_share=("y", "mean")).loc[["train", "val", "test"]]
summary.insert(1, "row_share", summary.rows / len(df))

domains = {s: set(df.Domain[df.split == s]) for s in summary.index}
canonical = {s: {d.lower().removeprefix("www.") for d in domains[s]} for s in summary.index}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    shared = domains[a] & domains[b]
    assert len(shared) == 0
    print(f"{a:5s} / {b:4s}  shared domains: {len(shared)}   shared after removing www.: {len(canonical[a] & canonical[b])}")
summary.round(4)"""),
]

if __name__ == "__main__":
    build(CELLS, Path(__file__).resolve().parents[1] / "notebooks" / "01_urls_baseline.ipynb")
