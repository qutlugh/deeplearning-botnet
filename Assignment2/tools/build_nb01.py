"""Builds notebooks/01_urls_baseline.ipynb."""
from pathlib import Path

from nb import build

CELLS = [
("md", """
# 01 · Phishing URLs: data, split by domain, TF-IDF baseline (Task 1)

Labels: **1 = phishing, 0 = legitimate**. URLs are treated as plain strings and are never opened."""),
("code", """
import sys, warnings
sys.path.insert(0, "..")
warnings.filterwarnings("ignore", message=".*was deprecated in version 1.10")   # scikit-learn renames C to alpha = 1/C
import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from src.config import FIGURES, MODELS, SEED, TABLES, set_seed
from src.metrics import best_threshold, evaluate
from src.urls import add_split, load_urls, normalise
# fix all random generators
set_seed()"""),
("md", "## 1.1 Data overview and class comparison"),
("code", """
df = load_urls()   # keeps URL, Domain, label and inverts the label: 1 = phishing
print(f"rows: {len(df):,}   unique domains: {df.Domain.nunique():,}   repeated URLs: {df.URL.duplicated().sum()}")
# class balance
df.y.value_counts().rename({0: "legitimate (0)", 1: "phishing (1)"}).to_frame("rows").assign(share=lambda t: (t.rows / len(df)).round(4))"""),
("code", """
rest = df.URL.str.replace(r"^https?://", "", regex=True)   # URL without the scheme
features = pd.DataFrame({
    "starts with https://": df.URL.str.startswith("https://"),
    "contains www.": df.URL.str.contains("www.", regex=False),
    "starts with https://www.": df.URL.str.startswith("https://www."),
    "has a / after the domain": rest.str.contains("/", regex=False),
})
# share of URLs with each feature, separately for the two classes
comparison = features.groupby(df.y).mean().T.rename(columns={0: "legitimate", 1: "phishing"})
# add the median length as one more row
length = df.groupby("y").URL.apply(lambda s: s.str.len().median())
comparison.loc["median URL length"] = [length[0], length[1]]
comparison.to_csv(TABLES / "T1_class_comparison.csv")

# histogram of the URL length for both classes
fig, ax = plt.subplots(figsize=(8, 3.2))
bins = np.arange(10, 152, 3)
for label, name, color in [(0, "legitimate", "#2a78d6"), (1, "phishing", "#e34948")]:
    ax.hist(df.URL[df.y == label].str.len().clip(upper=150), bins=bins, alpha=.6, label=name, color=color)
ax.set(xlabel="URL length (values above 150 are shown at 150)", ylabel="URLs", title="URL length by class")
ax.legend(); fig.tight_layout(); fig.savefig(FIGURES / "T1_url_length.png", dpi=150); plt.show()
comparison.round(4)"""),
("code", """
# How good is the shortcut alone? Rule: "phishing if the URL does not start with https://www."
# 1 when the URL does not have the legitimate format
rule = (~features["starts with https://www."]).astype(int)
print(pd.crosstab(df.y, rule, rownames=["true"], colnames=["rule says phishing"]))
print("rule alone:", {k: round(float(v), 4) for k, v in evaluate(df.y, rule, 0.5).items()})"""),
("md", "## 1.2 Split by domain (70/15/15)"),
("code", """
df = add_split(df)   # GroupShuffleSplit, groups = Domain, seed 42
# size, number of domains and phishing share of each part
summary = df.groupby("split").agg(rows=("y", "size"), domains=("Domain", "nunique"), phishing_share=("y", "mean")).loc[["train", "val", "test"]]
summary.insert(1, "row_share", summary.rows / len(df))

# the set of domains in each part, as given and without www.
domains = {s: set(df.Domain[df.split == s]) for s in summary.index}
canonical = {s: {d.lower().removeprefix("www.") for d in domains[s]} for s in summary.index}
# the assert stops the notebook if two parts share a domain
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    shared = domains[a] & domains[b]
    assert len(shared) == 0
    print(f"{a:5s} / {b:4s}  shared domains: {len(shared)}   shared after removing www.: {len(canonical[a] & canonical[b])}")
summary.round(4)"""),
("md", """
## 1.3 Baseline: character TF-IDF + logistic regression

The vectoriser is fitted on the training split only. There are 1.7 million different n-grams, so we keep the 200,000 most frequent ones:
all saved models together must stay under 50 MB."""),
("code", """
# the test split is not touched in this notebook
train, val = df[df.split == "train"], df[df.split == "val"]

# character 3- to 5-grams, learned from the given (training) texts only
def fit_vectorizer(texts):
    vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, max_features=200_000, dtype=np.float32)
    return vec, vec.fit_transform(texts)

# class_weight="balanced" gives both classes the same total weight
def fit_logreg(X, y, C):
    warnings.filterwarnings("ignore", message=".*was deprecated in version 1.10")   # needed again in worker processes
    return LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(X, y)

# fit on train, only transform validation
vec, X_train = fit_vectorizer(train.URL)
X_val = vec.transform(val.URL)

# train one model per C in parallel and compare them on validation
Cs = [0.1, 1, 10]
models = Parallel(n_jobs=3)(delayed(fit_logreg)(X_train, train.y, C) for C in Cs)
scores = {C: m.predict_proba(X_val)[:, 1] for C, m in zip(Cs, models)}
grid = pd.DataFrame({"C": Cs, "val PR-AUC": [average_precision_score(val.y, scores[C]) for C in Cs]})
# keep the C with the highest validation PR-AUC
best_C = float(grid.loc[grid["val PR-AUC"].idxmax(), "C"])
print("chosen C:", best_C)
grid.round(5)"""),
("code", """
# choose the threshold on validation
logreg = models[Cs.index(best_C)]
val_score = scores[best_C]
threshold = best_threshold(val.y, val_score)
print(f"threshold (maximum F1 on validation): {threshold:.4f}")
print({k: round(float(v), 4) for k, v in evaluate(val.y, val_score, threshold).items()})
# save everything that is needed to score new URLs
joblib.dump({"vectorizer": vec, "model": logreg, "threshold": threshold}, MODELS / "url_tfidf.joblib", compress=3)
print(f"saved: {(MODELS / 'url_tfidf.joblib').stat().st_size / 1e6:.1f} MB")"""),
("md", "## 1.4 Format check: remove the scheme, `www.` and the trailing slash"),
("code", """
# apply the same normalisation to train and validation
train_n, val_n = train.URL.map(normalise), val.URL.map(normalise)
print("example:", val.URL.iloc[0], "->", val_n.iloc[0])
# retrain the baseline once, with the same C
vec_n, X_train_n = fit_vectorizer(train_n)
logreg_n = fit_logreg(X_train_n, train.y, best_C)
score_n = logreg_n.predict_proba(vec_n.transform(val_n))[:, 1]
# each model uses its own validation threshold
rows = {"raw URL": evaluate(val.y, val_score, threshold),
        "normalised URL": evaluate(val.y, score_n, best_threshold(val.y, score_n))}
check = pd.DataFrame(rows).T[["PR-AUC", "F1", "Precision", "Recall", "FPR"]]
check.to_csv(TABLES / "T1_format_check.csv")
check.round(4)"""),
("code", """
# What is left after normalisation?
# a / that is left after normalisation means that the URL has a path
has_path = val_n.str.contains("/", regex=False)
print("share of normalised validation URLs that still have a path:")
print(has_path.groupby(val.y).mean().round(4).rename({0: "legitimate", 1: "phishing"}).to_string())
# quality on URLs that consist of a domain only
bare = ~has_path
print("PR-AUC on bare domains only:", round(average_precision_score(val.y[bare], score_n[bare]), 4),
      "  phishing share there:", round(val.y[bare].mean(), 4))"""),
("md", """
## Answers

**Why do we split by domain and not by URL?** One phishing site often has many URLs: `ipfs.io` alone has 1,197 rows. With a split by URL,
the same domain would be in train and test, and the model could score well by remembering domain names. New phishing campaigns
use new domains, so the test must contain only domains the model has never seen. One limit remains: `Domain` treats `www.example.com` and
`example.com` as different, so about 200 domains per split pair are still shared after removing `www.`.

**Which shortcut did you find, and what does the format check tell you?** Every legitimate URL in this file starts with `https://www.`
and has nothing after the domain; only 2.4 % of phishing URLs start that way. This one rule, without any training, gives F1 = 0.988 with
no false alarms. After we remove the scheme, `www.` and the trailing slash, validation PR-AUC falls from 0.999 to 0.946 and the FPR rises from
0.05 % to 4.1 %. So most of the score comes from how the two classes were collected (legitimate home pages against full phishing links),
not from signs of phishing. Even the normalised score is optimistic: 28 % of phishing URLs still have a path and no legitimate URL does."""),
]

if __name__ == "__main__":
    build(CELLS, Path(__file__).resolve().parents[1] / "notebooks" / "01_urls_baseline.ipynb")
