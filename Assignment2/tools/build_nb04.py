"""Builds notebooks/04_hdfs_rnn.ipynb."""
from pathlib import Path

from nb import build

CELLS = [
("md", """
# 04 · GRU for HDFS log sequences (Task 4)

One input is one storage block: its sequence of log events. Labels: **1 = anomaly, 0 = normal**.
All choices are made on validation; the test split is scored once."""),
("code", """
import inspect, sys, warnings
sys.path.insert(0, "..")
import joblib, numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from src import models
from src.config import DATA_RAW, DEVICE, FIGURES, MODELS, SEED, TABLES, set_seed
from src.logs import add_split, build_vocab, count_events, encode_events, load_blocks
from src.metrics import best_threshold, evaluate
from src.models import LogRNN, count_parameters
from src.train import fit, predict_scores
# fix all random generators
set_seed()
print("device:", DEVICE)"""),
("md", "## 4.1 Sample of 150,000 blocks and sequence statistics"),
("code", """
# stratified sample; n is the number of events in each block
df = load_blocks(150_000)
n = df.events.str.len()
print(f"blocks: {len(df):,}   anomalies: {df.y.sum():,} ({df.y.mean():.2%})")
print(f"sequence length: median {n.median():.0f}, 95th percentile {n.quantile(.95):.0f}, maximum {n.max()}")
print(f"distinct event IDs: {len({e for seq in df.events for e in seq})}   distinct sequences: {df.events.map(tuple).nunique():,}")
print("example:", " ".join(df.events[0]))"""),
("md", "## 4.2 Split by block, seen and unseen sequences"),
("code", """
# split by block and mark test sequences that also occur in train
df = add_split(df)
train, val, test = (df[df.split == s] for s in ["train", "val", "test"])
print(df.groupby("split").y.agg(blocks="size", anomalies="sum", share="mean").loc[["train", "val", "test"]].round(4), "\\n")
# number of blocks and anomalies among seen and unseen sequences
seen_table = test.groupby("seen").y.agg(blocks="size", anomalies="sum", anomaly_share="mean").rename({True: "seen in train", False: "unseen"})
seen_table.to_csv(TABLES / "T4_seen_unseen.csv")
seen_table.round(4)"""),
("md", "## 4.3 Baseline: event counts + logistic regression"),
("code", """
vocab = build_vocab(train.events)                     # 0 = padding, 1 = unknown
print("events in the training vocabulary:", len(vocab))
# count how often each event occurs in a block
y_train, y_val = train.y.to_numpy(), val.y.to_numpy()
C_train, C_val = count_events(train.events, vocab), count_events(val.events, vocab)
# train on the counts and choose the threshold on validation
logreg = LogisticRegression(class_weight="balanced", max_iter=5000).fit(C_train, y_train)
base_val = logreg.predict_proba(C_val)[:, 1]
base_thr = best_threshold(y_val, base_val)
print(f"threshold {base_thr:.4f}", {k: round(float(v), 4) for k, v in evaluate(y_val, base_val, base_thr).items()})
# save the baseline
joblib.dump({"model": logreg, "vocab": vocab, "threshold": base_thr}, MODELS / "log_counts.joblib");"""),
("md", """
## 4.4 Recurrent model

We use a **GRU**: the sequences are short (median 19 events), and a GRU has three quarters of the recurrent weights of an LSTM of the same size."""),
("code", """
# L comes from the training lengths only
train_len = train.events.str.len()
L = int(np.ceil(train_len.quantile(0.999)))
print(f"L = {L}: keeps {np.mean(train_len <= L):.2%} of the training blocks uncut")
# turn the sequences into matrices of event indices
X_train, X_val = encode_events(train.events, vocab, L), encode_events(val.events, vocab, L)
# show the model class, create the GRU and count its weights
print(inspect.getsource(models.LogRNN))
set_seed()
rnn = LogRNN(vocab_size=len(vocab) + 2, cell="GRU")
print(f"trainable parameters: {count_parameters(rnn):,}")"""),
("code", """
print(f"pos_weight = {(y_train == 0).sum() / (y_train == 1).sum():.2f}")
# the same training loop as for the CNN
rnn, history = fit(rnn, X_train, y_train, X_val, y_val, DEVICE, seed=SEED)
history = pd.DataFrame(history)
history.to_csv(TABLES / "T4_rnn_history.csv", index=False)"""),
("code", """
best_epoch = int(history.loc[history.val_pr_auc.idxmax(), "epoch"])
# left: loss, right: validation PR-AUC
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.2))
a.plot(history.epoch, history.train_loss, marker="o", label="train", color="#2a78d6")
a.plot(history.epoch, history.val_loss, marker="o", label="validation", color="#e34948")
a.set(xlabel="epoch", ylabel="weighted BCE loss", title="GRU loss"); a.legend()
b.plot(history.epoch, history.val_pr_auc, marker="o", color="#e34948")
b.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"best epoch: {best_epoch}")
b.set(xlabel="epoch", ylabel="validation PR-AUC", title="GRU validation PR-AUC"); b.legend()
fig.tight_layout(); fig.savefig(FIGURES / "T4_rnn_curves.png", dpi=150); plt.show()
# the threshold is chosen on validation, never on test
rnn_val = predict_scores(rnn, X_val)
rnn_thr = best_threshold(y_val, rnn_val)
print(f"threshold {rnn_thr:.4f}", {k: round(float(v), 4) for k, v in evaluate(y_val, rnn_val, rnn_thr).items()})
# save everything that predict.py needs
torch.save({"state_dict": {k: v.cpu() for k, v in rnn.state_dict().items()}, "cell": "GRU",
            "vocab": vocab, "max_len": L, "threshold": rnn_thr}, MODELS / "log_rnn.pt")"""),
("md", "## 4.5 Test split: scored once, after all choices were made"),
("code", """
# the first and only use of the test split
y_test, unseen = test.y.to_numpy(), ~test.seen.to_numpy()
X_test = encode_events(test.events, vocab, L)
rnn_test = predict_scores(rnn, X_test)
base_test = logreg.predict_proba(count_events(test.events, vocab))[:, 1]
rows = {}
# each model is evaluated on all blocks and on unseen sequences only
for name, s, t in [("Event counts + LogReg", base_test, base_thr), ("GRU", rnn_test, rnn_thr)]:
    rows[(name, "all blocks")] = evaluate(y_test, s, t)
    rows[(name, "unseen sequences")] = evaluate(y_test[unseen], s[unseen], t)
result = pd.DataFrame(rows).T.astype({c: int for c in ["TP", "FP", "FN", "TN"]})
result.to_csv(TABLES / "T4_test_results.csv")
result.round(4)"""),
("md", "## 4.6 Order test: shuffle the events inside every test sequence"),
("code", """
rng = np.random.default_rng(SEED)
X_shuffled = X_test.copy()
for row in X_shuffled:                       # shuffle only real events; padding stays on the right
    k = np.count_nonzero(row)
    row[:k] = rng.permutation(row[:k])
assert (np.sort(X_shuffled, axis=1) == np.sort(X_test, axis=1)).all()   # the event counts are unchanged
# the same model and threshold, only the order of events is different
shuffled = predict_scores(rnn, X_shuffled)
order = pd.DataFrame({"original order": evaluate(y_test, rnn_test, rnn_thr), "shuffled order": evaluate(y_test, shuffled, rnn_thr)}).T
order.to_csv(TABLES / "T4_order_test.csv")
print(f"change in PR-AUC: {order['PR-AUC'].iloc[1] - order['PR-AUC'].iloc[0]:+.4f}")
order.astype({c: int for c in ["TP", "FP", "FN", "TN"]}).round(4)"""),
("md", "## 4.7 Two detected anomalies and one missed anomaly"),
("code", """
# the text of each event
templates = pd.read_csv(DATA_RAW / "HDFS.log_templates.csv").set_index("EventId").EventTemplate
cases = test.assign(score=rnn_test, base=base_test, alert=rnn_test >= rnn_thr)
# true anomalies, sorted by score, divided into detected and missed
anomalies = cases[cases.y == 1].sort_values("score", ascending=False, kind="stable")
detected, missed = anomalies[anomalies.alert], anomalies[~anomalies.alert]
print(f"detected: {len(detected)}, missed: {len(missed)}")
# missed anomalies whose end was cut off at L
cut = missed.events.str.len() > L
print(f"missed anomalies longer than L = {L}, so the GRU did not see their end: {cut.sum()} of {len(missed)}")
print("most frequent detected sequences:", detected.events.map(" ".join).value_counts().head(3).to_dict())

# print one block with the text of its events
def show(title, row):
    print(f"\\n=== {title}: {row.BlockId}  score {row.score:.4f}  threshold {rnn_thr:.4f}  seen in train: {row.seen}  length {len(row.events)}")
    i = 0
    while i < len(row.events):               # repeated events in a row are printed once with a counter
        j = i
        while j < len(row.events) and row.events[j] == row.events[i]:
            j += 1
        print(f"  {row.events[i]:4s} x{j - i}  {templates[row.events[i]]}")
        i = j

# fixed selection rules, so that the examples are not hand-picked
common = detected.events.map(" ".join).value_counts().index[0]
show("Detected 1 (the most frequent detected sequence)", detected[detected.events.map(" ".join) == common].iloc[0])
show("Detected 2 (highest score among unseen sequences)", detected[~detected.seen].iloc[0])
show("Missed (lowest score)", missed.iloc[-1])"""),
("md", """
**Detected 1.** The block has only two events: a receive request and the allocation. A normal block continues with "Received block",
"PacketResponder terminating" and "addStoredBlock". Here nothing was stored, so the write stopped at the very beginning.

**Detected 2.** The write looks normal, but at the end the deletion fails twice with E20, "Unexpected error trying to delete block, BlockInfo not found".
The sequence never occurred in train, and the GRU still flags it because of this event.

**Missed.** This block has the same kind of error (E20), but it is event 223 of 223, after more than 200 ordinary "Served block" events. The GRU reads only the
first 41 events, and up to that point the block looks like a normal, often-read block. A larger L or keeping the last events would show the error to the model."""),
("md", """
## Answers

**Why do we keep repeated sequences here, and why report unseen sequences separately?** In logs, a repeated sequence is not a copying error: thousands of different
blocks really go through the same steps, and in production most new blocks will also repeat known sequences. Removing them would change the real
class balance and the real false-alarm rate. But 96 % of the test blocks have a sequence that also occurs in train, so a model could
succeed there by memory. The 858 unseen blocks show whether it generalises: the GRU's F1 falls from 0.986 to 0.964 and its FPR rises from
0.03 % to 0.58 %. The unseen part has only 167 anomalies, so these numbers are less certain.

**Does the RNN use the order of events?** Yes. After shuffling, the counts are identical, but PR-AUC falls from 0.999 to 0.063 and the GRU flags 40 % of normal blocks,
because shuffled sequences look like nothing it saw in training. This shows that the GRU depends on order, not that order is necessary:
the count baseline ignores order and still reaches F1 = 0.979 on all blocks. Order helps most in ranking (PR-AUC 0.999 against 0.951) and in reducing false alarms
(7 against 26), while the count baseline misses fewer anomalies (2 against 12)."""),
]

if __name__ == "__main__":
    build(CELLS, Path(__file__).resolve().parents[1] / "notebooks" / "04_hdfs_rnn.ipynb")
