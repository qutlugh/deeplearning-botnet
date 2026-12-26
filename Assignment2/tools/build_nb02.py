"""Builds notebooks/02_char_cnn.ipynb."""
from pathlib import Path

from nb import build

CELLS = [
("md", """
# 02 · Character-level CNN for phishing URLs (Task 2)

Same split as in notebook 01 (`add_split`, seed 42). All choices are made on validation; the test split is scored once, at the end."""),
("code", """
import sys
sys.path.insert(0, "..")
import inspect
import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from src import models, train as training
from src.config import DEVICE, FIGURES, MODELS, SEED, TABLES, set_seed
from src.metrics import best_threshold, evaluate
from src.models import CharCNN, count_parameters
from src.train import fit, predict_scores
from src.urls import add_split, build_vocab, encode_urls, load_urls
# fix all random generators
set_seed()
print("device:", DEVICE)"""),
("md", "## 2.1 Vocabulary, maximum length, encoding"),
("code", """
# the same domain split as in notebook 01
df = add_split(load_urls())
train, val, test = (df[df.split == s] for s in ["train", "val", "test"])
vocab = build_vocab(train.URL)                        # 0 = padding, 1 = unknown
# L comes from the training lengths only
lengths = train.URL.str.len()
L = int(np.ceil(lengths.quantile(0.95)))
print(f"characters in the training vocabulary: {len(vocab)}")
print(f"L = {L} (95th percentile of training lengths; median {lengths.median():.0f}, maximum {lengths.max()})")
print("share of URLs cut at L:", (lengths > L).groupby(train.y).mean().round(3).rename({0: "legitimate", 1: "phishing"}).to_dict())
# turn the URLs into matrices of character indices
X_train, X_val = encode_urls(train.URL, vocab, L), encode_urls(val.URL, vocab, L)
y_train, y_val = train.y.to_numpy(), val.y.to_numpy()
print("training matrix:", X_train.shape)"""),
("md", "## 2.2 Model"),
("code", """
# show the model class, create the model and count its weights
print(inspect.getsource(models.CharCNN))
set_seed()
cnn = CharCNN(vocab_size=len(vocab) + 2)
for name, p in cnn.named_parameters():
    print(f"{name:20s} {str(tuple(p.shape)):15s} {p.numel():>7,}")
print(f"trainable parameters: {count_parameters(cnn):,}")"""),
("md", "## 2.3 Training"),
("code", """
# show the training loop from src/train.py
print(inspect.getsource(training.fit))"""),
("code", """
print(f"pos_weight = {(y_train == 0).sum() / (y_train == 1).sum():.3f}")
# train with early stopping; the best epoch is restored
cnn, history = fit(cnn, X_train, y_train, X_val, y_val, DEVICE, seed=SEED)
history = pd.DataFrame(history)
history.to_csv(TABLES / "T2_cnn_history.csv", index=False)"""),
("code", """
best_epoch = int(history.loc[history.val_pr_auc.idxmax(), "epoch"])
# left: loss, right: validation PR-AUC
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
a.plot(history.epoch, history.train_loss, marker="o", label="train", color="#2a78d6")
a.plot(history.epoch, history.val_loss, marker="o", label="validation", color="#e34948")
a.set(xlabel="epoch", ylabel="weighted BCE loss", title="CNN loss"); a.legend()
b.plot(history.epoch, history.val_pr_auc, marker="o", color="#e34948")
b.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"best epoch: {best_epoch}")
b.set(xlabel="epoch", ylabel="validation PR-AUC", title="CNN validation PR-AUC"); b.legend()
fig.tight_layout(); fig.savefig(FIGURES / "T2_cnn_curves.png", dpi=150); plt.show()"""),
("md", "## 2.4 Threshold on validation"),
("code", """
# the threshold is chosen on validation, never on test
val_score = predict_scores(cnn, X_val)
threshold = best_threshold(y_val, val_score)
print(f"threshold (maximum F1 on validation): {threshold:.4f}")
print({k: round(float(v), 4) for k, v in evaluate(y_val, val_score, threshold).items()})
# save everything that predict.py needs
torch.save({"state_dict": {k: v.cpu() for k, v in cnn.state_dict().items()},
            "vocab": vocab, "max_len": L, "threshold": threshold}, MODELS / "url_cnn.pt")"""),
("md", "## 2.5 Test split: scored once, after all choices were made"),
("code", """
# the first and only use of the test split
X_test, y_test = encode_urls(test.URL, vocab, L), test.y.to_numpy()
baseline = joblib.load(MODELS / "url_tfidf.joblib")
# both models get the same test URLs and use their own validation thresholds
test_scores = {"TF-IDF + LogReg": (baseline["model"].predict_proba(baseline["vectorizer"].transform(test.URL))[:, 1], baseline["threshold"]),
               "Char CNN": (predict_scores(cnn, X_test), threshold)}
result = pd.DataFrame({name: evaluate(y_test, s, t) for name, (s, t) in test_scores.items()}).T
result.to_csv(TABLES / "T2_test_results.csv")
result.astype({c: int for c in ["TP", "FP", "FN", "TN"]}).round(4)"""),
("code", """
from sklearn.metrics import ConfusionMatrixDisplay
# confusion matrix of the CNN
cnn_alert = (test_scores["Char CNN"][0] >= threshold).astype(int)
fig, ax = plt.subplots(figsize=(4, 3.4))
ConfusionMatrixDisplay.from_predictions(y_test, cnn_alert, display_labels=["legitimate", "phishing"], cmap="Blues", values_format=",", ax=ax, colorbar=False)
ax.set_title("CNN on the test split"); fig.tight_layout(); fig.savefig(FIGURES / "T2_cnn_confusion.png", dpi=150); plt.show()"""),
("code", """
# What do the missed phishing URLs look like?
looks_legit = test.URL.str.match(r"^https://www\\.[^/]+$").to_numpy()      # exactly the format of the legitimate class
# missed phishing, and phishing written in the legitimate format
missed = (y_test == 1) & (cnn_alert == 0)
print(f"missed phishing URLs: {missed.sum()}, of which in the format https://www.domain: {(missed & looks_legit).sum()}")
same = (y_test == 1) & looks_legit
print(f"phishing URLs in that format: {same.sum()}, detected: {(same & (cnn_alert == 1)).sum()} ({cnn_alert[same].mean():.1%})")
print(f"phishing URLs in any other format: {((y_test == 1) & ~looks_legit).sum()}, detected: {cnn_alert[(y_test == 1) & ~looks_legit].mean():.2%}")"""),
("md", """
## Answers

**What does a kernel of size 5 look at, and why global max pooling?** Each of the 128 filters looks at 5 neighbouring characters at a time,
for example `://ww`, `login` or `.com/`, and gives a high value when they match the pattern it has learned. Global max pooling keeps only the strongest
match of each filter in the whole URL. The pattern is then found at any position, and the output always has 128 numbers, whatever the URL length.
The price is that the model forgets where the pattern was and how often it occurred.

**Is the CNN worth it compared with TF-IDF?** Not on this dataset. On test the CNN makes 53 errors and TF-IDF makes 65 out of 34,963 URLs;
PR-AUC is 0.9993 against 0.9995. With one seed, such a small difference is not evidence that one model is better. The CNN is much smaller
(23,073 parameters against 200,000 n-gram weights), but TF-IDF is easier to train and explain.

**What the score really means.** All 46 missed phishing URLs have the format `https://www.domain`, the format of the legitimate class.
In that format the CNN finds only 45 % of phishing (38 of 84); in every other format it finds 100 %. The CNN has mostly learned the shortcut from Task 1."""),
]

if __name__ == "__main__":
    build(CELLS, Path(__file__).resolve().parents[1] / "notebooks" / "02_char_cnn.ipynb")
