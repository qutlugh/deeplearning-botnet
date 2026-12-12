"""Builds notebooks/01_eda_leakage_split.ipynb (Part A)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nb import build

C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

md(r"""
# Part A — Leakage-Free Data Engineering & Split Audit

**Course:** DLC — Deep Learning in Cybersecurity · **Assignment 1** · **Dataset:** CIC-IDS2017 (GeneratedLabelledFlows / `TrafficLabelling` CSVs)

This notebook covers Part A (7 pts):

1. Load the eight daily CSVs and clean the schema (empty rows, label encoding, broken 12-hour timestamps).
2. Run an exhaustive data-quality audit: shape, class counts, NaN / ±Inf, constant and near-constant columns, duplicate columns and duplicate rows.
3. Build a **leakage-free 70/15/15 split**: group-aware and chronological, with zero overlap of time groups and sessions across splits and an explicit check of the class shift.
4. Run a **leakage audit** of the features (identifiers, host fingerprints, single-feature shortcuts, ablation) and document every dropped and retained feature.
5. Fit imputer and scaler **on train only** and save the splits used by every later notebook.

The task is framed as **binary detection**: `y = 1` for any attack, `y = 0` for BENIGN. The original multi-class label is kept for analysis.
""")

code(r"""
import sys, platform, time, json, os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import sklearn, torch, joblib
from src import config as CFG, data as D, split as S, features as F

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 120)
sns.set_theme(style="whitegrid", context="notebook")
CFG.set_seed(CFG.DEFAULT_SEED)

def savefig(name):
    plt.savefig(CFG.FIGURES / f"{name}.png", dpi=130, bbox_inches="tight")

print("python", platform.python_version(), "| pandas", pd.__version__, "| numpy", np.__version__,
      "| sklearn", sklearn.__version__, "| torch", torch.__version__)
print("CPU:", platform.processor(), "| logical cores:", os.cpu_count())
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
""")

md(r"""
**Hardware / compute constraints.** All experiments run on one laptop: AMD Ryzen 7 7435HS (8 cores / 16 threads), 23.7 GB RAM, NVIDIA RTX 4060 Laptop GPU (8 GB), Windows 11. The full dataset (≈2.8 M flows × 85 columns, ≈2 GB in float64) fits in memory, so **no subsampling is applied to the dataset itself**. Subsamples are used only for some audit plots and the quick ablation model, always with a fixed seed.

## A.1 Loading and schema cleaning
""")

code(r"""
shape_log = []
def log_shape(step, frame):
    shape_log.append({"step": step, "rows": frame.shape[0], "cols": frame.shape[1]})

t0 = time.time()
raw = D.load_raw()
log_shape("raw concat of 8 CSVs (+source_file, day)", raw)
print(f"loaded in {time.time()-t0:.1f}s", raw.shape)
raw.groupby("source_file").size().rename("rows").to_frame()
""")

code(r"""
df, n_empty = D.drop_empty_rows(raw)
print("fully empty rows removed:", n_empty, "(all in Thursday-Morning-WebAttacks)")
log_shape("drop fully-empty padding rows", df)
del raw

print("raw label spellings with non-ASCII bytes:", sorted({l for l in df["Label"].unique() if any(ord(ch) > 127 for ch in str(l))}))
df["Label"] = D.normalize_labels(df["Label"])
print("normalised labels:", sorted(df["Label"].unique()))
""")

md(r"""
### Timestamp repair
The `Timestamp` column has **minute resolution**, uses day-first dates, and in most files is written on a **12-hour clock without AM/PM**. Afternoon traffic (13:00–17:10) therefore shows up as `1:00`–`5:10`, *earlier* than the morning. Capture ran from about 08:40 to 17:10, so every hour `< 8` is shifted by +12 h. Without this fix a "chronological" split would put the afternoon before the morning.
""")

code(r"""
raw_hours = pd.to_datetime(df["Timestamp"].astype(str).str.strip(), format="mixed", dayfirst=True).dt.hour
df["ts"] = D.parse_timestamps(df["Timestamp"])
fig, ax = plt.subplots(1, 2, figsize=(12, 3))
raw_hours.value_counts().sort_index().plot.bar(ax=ax[0], title="hour as written in CSV")
df["ts"].dt.hour.value_counts().sort_index().plot.bar(ax=ax[1], title="hour after +12h repair")
plt.tight_layout(); savefig("A_timestamp_repair"); plt.show()
df.groupby("day")["ts"].agg(["min", "max"]).reindex(D.DAY_ORDER)
""")

code(r"""
CANDIDATES = [c for c in df.columns if c not in D.ID_COLS + D.META_COLS + ["Label", "ts"]]
print("object dtype feature columns before coercion:", [c for c in CANDIDATES if df[c].dtype == object])
df = D.to_numeric_features(df, CANDIDATES)
df["y"] = D.binary_target(df["Label"])
log_shape("numeric coercion + binary target", df)
print(len(CANDIDATES), "candidate numeric flow features")
""")

md("## A.2 Exploratory data audit\n### Class distribution")

code(r"""
ct = D.class_table(df)
ct.loc["ALL ATTACKS"] = [int((df.y == 1).sum()), round(100 * df.y.mean(), 4)]
display(ct)
display(D.class_table(df, by="day").fillna(0).astype(int))
print(f"imbalance: BENIGN : attack = {(df.y==0).sum()/(df.y==1).sum():.2f} : 1")
""")

code(r"""
vc = df["Label"].value_counts()
fig, ax = plt.subplots(figsize=(10, 5))
colors = ["#4C72B0" if l == "BENIGN" else "#C44E52" for l in vc.index]
ax.barh(vc.index[::-1], vc.values[::-1], color=colors[::-1]); ax.set_xscale("log")
for i, v in enumerate(vc.values[::-1]): ax.text(v, i, f" {v:,}", va="center", fontsize=8)
ax.set_title("Flows per class (log scale)"); plt.tight_layout(); savefig("A_class_counts"); plt.show()
""")

md("### Missing / infinite values, constant columns, duplicate columns")

code(r"""
ni = D.nan_inf_report(df, CANDIDATES)
ni["rows affected"] = [int((~np.isfinite(df[c])).sum()) for c in ni.index]
display(ni)
print("rows with any NaN/Inf in a candidate feature:", int((~np.isfinite(df[CANDIDATES])).any(axis=1).sum()))
print("label of rows with non-finite Flow Bytes/s:"); display(df.loc[~np.isfinite(df["Flow Bytes/s"]), "Label"].value_counts())
""")

code(r"""
const = D.constant_report(df, CANDIDATES)
CONSTANT = const.index[const.constant].tolist()
NEAR_CONSTANT = const.index[const.near_constant].tolist()
print("constant (nunique == 1):", CONSTANT)
print("near-constant (top value >= 99.9% of rows):", NEAR_CONSTANT)
display(const[const.constant | const.near_constant])

dup_cols = D.find_duplicate_columns(df, CANDIDATES)
print("identical column pairs (kept, duplicate):")
for a, b in dup_cols: print(f"  {a!r:28} == {b!r}")
""")

md(r"""
Interpretation:
* **8 constant columns.** All bulk features (`Fwd/Bwd Avg Bytes/Bulk`, `…Packets/Bulk`, `…Bulk Rate`) plus `Bwd PSH Flags` and `Bwd URG Flags` are zero everywhere. CICFlowMeter never filled them. They are dropped.
* **5 exact duplicate columns.** `Fwd Header Length.1` repeats `Fwd Header Length`. `Subflow Fwd/Bwd Packets` repeat `Total Fwd/Backward Packets`. `SYN Flag Count` repeats `Fwd PSH Flags` and `CWE Flag Count` repeats `Fwd URG Flags`, both known CICFlowMeter flag-counting bugs. One copy of each is kept. The constant columns also appear "identical" to each other, but they are dropped anyway.
* **4 near-constant flags** (`Fwd URG`, `CWE`, `RST`, `ECE`, non-zero in < 0.03 % of rows). They are kept, except `CWE`, which is a duplicate: a rare non-zero flag can be exactly what marks a rare attack, and they carry no identifier information.
* **NaN/Inf** occur only in the two rate features `Flow Bytes/s` and `Flow Packets/s`. They come from division by a zero `Flow Duration`. They are converted to NaN and imputed with the **train** median inside the pipeline.
""")

code(r"""
neg = (df[CANDIDATES] < 0).sum()
neg = neg[neg > 0].sort_values(ascending=False)
print("features with negative values (physically impossible for durations/IATs):")
display(neg.to_frame("negative rows"))
""")

md(r"""
Negative values: `Init_Win_bytes_* = -1` means "no TCP handshake observed" (a sentinel). Negative `Flow Duration` and `Flow IAT Min/Max/Mean` values are CICFlowMeter clock artefacts in a few rows. These rows are kept. The preprocessing uses a *signed* `log1p`, so negative values remain representable.

### Duplicate rows
""")

code(r"""
FEATURES = F.feature_columns(CANDIDATES, CONSTANT)
full_dup = df.duplicated(subset=[c for c in df.columns if c != "source_file"])
feat_dup = df.duplicated(subset=FEATURES)
featlab_dup = df.duplicated(subset=FEATURES + ["Label"])
# conflicting: same feature vector, different labels
h = pd.util.hash_pandas_object(df[FEATURES], index=False)
lab_per_vec = df.groupby(h.values)["Label"].nunique()
conflict_vecs = lab_per_vec[lab_per_vec > 1]
conflict_rows = int(pd.Series(h.values).isin(conflict_vecs.index).sum())
dup_tab = pd.DataFrame({
    "count": [int(full_dup.sum()), int(feat_dup.sum()), int(featlab_dup.sum()), len(conflict_vecs), conflict_rows],
}, index=["exact duplicate rows (all columns incl. Flow ID/IP/Timestamp)",
          "duplicate feature vectors (model-visible features only)",
          "duplicate feature vector + same label",
          "feature vectors with CONFLICTING labels",
          "rows carrying a conflicting vector"])
display(dup_tab)
print("duplicate feature vectors by class:"); display(df.loc[featlab_dup, "Label"].value_counts().to_frame("dup rows"))
""")

code(r"""
conf_mask = pd.Series(h.values).isin(conflict_vecs.index).values
print("labels involved in conflicting vectors:")
display(df.loc[conf_mask, "Label"].value_counts().to_frame("rows"))
pk = df["Total Fwd Packets"] + df["Total Backward Packets"]
print(f"packets per flow — conflicting rows: median {pk[conf_mask].median():.0f}, "
      f"share with <= 3 packets {(pk[conf_mask] <= 3).mean():.1%} | all rows: median {pk.median():.0f}")
df = df.loc[~full_dup].reset_index(drop=True)
log_shape("drop exact duplicate rows (all columns)", df)
""")

md(r"""
* Only 203 rows are exact duplicates once `Flow ID`, IPs, ports and `Timestamp` are included. These are true export duplicates and are removed now.
* **786,647 rows (≈28 %) repeat a feature vector that already exists** once identifiers are hidden. Most are benign (563 k), but PortScan is almost entirely repeats: 157 k of 159 k rows, because nmap sends the same probe over and over. DoS Hulk adds 59 k. This is a major **leakage vector**: if the same vector sits in train and test, the model is "tested" on memorised points. The split below removes such cross-split repeats from val/test.
* **1,117 distinct vectors carry conflicting labels** (identical features, different classes), and ≈257 k rows carry one of them. They are almost all very short flows (see packet counts above) that look the same whether they come from BENIGN, PortScan, DoS Hulk or SSH-Patator. No model can separate them, so they cap the reachable precision/recall. They come back in the error analysis (Part D).

### Feature distributions (stratified sample)
""")

code(r"""
KEY = ["Flow Duration", "Total Fwd Packets", "Total Length of Fwd Packets", "Fwd Packet Length Max",
       "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Packet Length Mean", "Average Packet Size"]
samp = pd.concat([g.sample(min(len(g), 100_000), random_state=CFG.DEFAULT_SEED) for _, g in df.groupby("y")])
fig, axes = plt.subplots(3, 3, figsize=(14, 9))
for ax, c in zip(axes.ravel(), KEY):
    v = F.signed_log1p(samp[c].replace([np.inf, -np.inf], np.nan))
    for yv, name, col in [(0, "BENIGN", "#4C72B0"), (1, "ATTACK", "#C44E52")]:
        ax.hist(v[samp.y.values == yv], bins=60, alpha=.55, density=True, label=name, color=col)
    ax.set_title(c + "  (signed log1p)", fontsize=9)
axes[0, 0].legend(); plt.tight_layout(); savefig("A_feature_distributions"); plt.show()
""")

code(r"""
corr = samp[FEATURES].replace([np.inf, -np.inf], np.nan).corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1))
pairs = upper.stack().dropna().sort_values(ascending=False)
print(f"feature pairs with |r| > 0.99: {(pairs > 0.99).sum()}  (of {len(pairs)})")
display(pairs[pairs > 0.99].head(25).to_frame("|r|"))
plt.figure(figsize=(13, 11)); sns.heatmap(corr, cmap="viridis", xticklabels=True, yticklabels=True)
plt.xticks(fontsize=6); plt.yticks(fontsize=6); plt.title("|Pearson r| between retained features (sample)")
plt.tight_layout(); savefig("A_correlation"); plt.show()
""")

md(r"""
Many features are near-linear copies of each other: mean ≈ average segment size, max packet length ≈ forward/backward max, and so on. Trees and the MLP handle this fine. For Logistic Regression it causes multicollinearity, which the L2 penalty (tuned `C`) absorbs. Highly correlated features are **retained**, because they are not leakage. The redundancy is noted for interpreting LogReg coefficients.

## A.3 Leakage-free split (70 / 15 / 15)

Design (implemented in `src/split.py`):

1. **Group = one capture minute of one day.** Timestamps have minute resolution, so a minute is the smallest time unit that can be trusted. All flows of a minute go to the same split.
2. **Scenario segments.** Each day is cut into contiguous segments: attack *episodes* (minutes of the same attack type no more than 30 min apart, bridged together) and benign stretches between them.
3. **Chronological assignment inside every segment.** The first ≈70 % of the segment's rows go to train, the next ≈15 % to val, the last ≈15 % to test. Rows are never shuffled: train always precedes val, which precedes test, *within each scenario*. This also makes every attack that lasts ≥3 minutes appear in all three splits.
4. **Session de-overlap.** A *session* is a chain of records with the same `Flow ID` (5-tuple), where each record starts within 1 min of the end of the previous one. CICFlowMeter cuts long TCP connections into several 120-second records. A plain `Flow ID` is not a session key, because ephemeral source ports get reused. A session that crosses a split boundary keeps only its records in the **earliest** split.
5. **Regime-shift hold-out.** The whole **DDoS** scenario (Friday afternoon, LOIC from a different attacker setup) is removed from train/val/test and saved as an *unseen-attack* slice for Part D.
6. **Duplicate control.** Duplicate (features + label) rows are removed within each split. Val/test rows whose feature vector already appears in an earlier split are removed.
""")

code(r"""
df = S.add_groups(df, window=CFG.GROUP_WINDOW)
df["split"], minutes = S.assign_splits(df, CFG.SPLIT_FRACTIONS)

seg = minutes.groupby("segment").agg(day=("day", "first"), start=("window", "min"), end=("window", "max"),
                                     minutes=("n", "size"), rows=("n", "sum"))
seg["scenario"] = minutes.groupby("segment")["attack"].agg(
    lambda s: s[s != "BENIGN"].value_counts().index[0] if (s != "BENIGN").any() else "BENIGN")
seg["train/val/test minutes"] = minutes.groupby("segment")["split"].agg(
    lambda s: "/".join(str((s == k).sum()) for k in S.SPLITS))
seg["start"] = seg["start"].dt.strftime("%H:%M"); seg["end"] = seg["end"].dt.strftime("%H:%M")
seg = seg.set_index(["day", "scenario"], append=True)
seg.query("scenario != 'BENIGN'")
""")

code(r"""
# timeline plot: minutes coloured by split, attack minutes marked
fig, axes = plt.subplots(5, 1, figsize=(14, 8), sharex=False)
cmap = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
for ax, day in zip(axes, D.DAY_ORDER):
    m = minutes[minutes.day == day]
    hrs = m.window.dt.hour + m.window.dt.minute / 60
    ax.bar(hrs, np.log10(m.n), width=1/60, color=m.split.map(cmap))
    att = m.attack != "BENIGN"
    ax.scatter(hrs[att], np.full(att.sum(), -0.3), s=4, c="red", marker="|")
    ax.set_ylabel(day[:3]); ax.set_xlim(8.5, 17.3)
axes[0].set_title("rows per minute (log10) coloured by split; red ticks = minutes with attack traffic")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cmap.values()]
axes[0].legend(handles, cmap.keys(), ncol=3, loc="upper right")
plt.tight_layout(); savefig("A_split_timeline"); plt.show()
""")

code(r"""
df = S.add_session_ids(df)
print("sessions:", df.session.nunique(), "| distinct Flow IDs:", df["Flow ID"].nunique())
before = df.split.value_counts()
df, sess_drop = S.enforce_session_disjoint(df)
print("rows removed because their session already started in an earlier split:")
display(sess_drop)
log_shape("session de-overlap (val/test rows of boundary-crossing sessions)", df)
""")

md(r"""
**Finding: session leakage in DoS Hulk.** Almost all removed rows are DoS Hulk. Hulk comes from one attacker (172.16.0.1 → 192.168.10.50:80) and keeps about 14 k keep-alive TCP connections open for the whole 25-minute attack. CICFlowMeter cuts each of them every ≈120 s, giving ≈16 records per connection. With a chronological split, a Hulk connection that started in the "train" minutes keeps producing records in the "val"/"test" minutes. A random row split would put records of the **same TCP connection** on both sides, which inflates test scores. The strict rule keeps only Hulk connections that *start* in val/test, so Hulk support in val/test is small. This is the price of zero session overlap and is reported honestly. Heartbleed is the extreme case: the whole attack is **one** long connection (11 records), so it cannot appear in more than one split without leakage and stays in train only.
""")

code(r"""
shift = df[df.Label == CFG.SHIFT_HOLDOUT].copy()
df = df[df.Label != CFG.SHIFT_HOLDOUT].copy()
print(f"held-out regime-shift scenario {CFG.SHIFT_HOLDOUT!r}: {len(shift):,} rows removed from train/val/test")
log_shape(f"hold out {CFG.SHIFT_HOLDOUT} as unseen-attack shift slice", df)

df, dup_counts = S.drop_cross_split_duplicates(df, FEATURES)
shift = shift.loc[~shift.duplicated(subset=FEATURES)]
print("duplicate removal:", json.dumps(dup_counts, indent=1))
print("shift slice after de-dup:", len(shift))
log_shape("drop within-split dups + val/test vectors already seen earlier", df)
pd.DataFrame(shape_log)
""")

md("### Proof of zero overlap and final proportions")

code(r"""
ov = S.overlap_report(df, ["group", "session"])
display(ov)
assert ov.overlap.sum() == 0, "overlap detected!"
# raw Flow ID strings DO repeat across splits (port reuse) -> reported for transparency
fid = S.overlap_report(df, ["Flow ID"]); fid["note"] = "5-tuple reused by unrelated connections (≥1 min gap); not a session"
display(fid)

props = df.split.value_counts().reindex(S.SPLITS).to_frame("rows")
props["share %"] = (100 * props.rows / props.rows.sum()).round(2)
props["target %"] = [100 * CFG.SPLIT_TARGET[s] for s in S.SPLITS]
props["attack rate %"] = (100 * df.groupby("split").y.mean()).reindex(S.SPLITS).round(2)
props["time span"] = [f"{df[df.split==s].ts.min():%a %H:%M} … {df[df.split==s].ts.max():%a %H:%M}" for s in S.SPLITS]
props
""")

md("### Class-distribution shift between splits")

code(r"""
sct = S.split_class_table(df)
display(sct)
sct.to_csv(CFG.TABLES / "A_split_class_distribution.csv")
rare = ["Bot", "Infiltration", "Heartbleed", "Web Attack - Sql Injection", "Web Attack - XSS", "DoS Hulk", "PortScan"]
print("rare / affected classes:"); display(sct.loc[[r for r in rare if r in sct.index], S.SPLITS])
""")

code(r"""
pct = sct[[f"{s} %" for s in S.SPLITS]].drop(index="BENIGN")
pct.columns = S.SPLITS
ax = pct.plot.barh(figsize=(10, 6), logx=True, color=[cmap[s] for s in S.SPLITS])
ax.set_xlabel("% of rows in the split (log)"); ax.set_title("Attack-class share per split (BENIGN omitted)")
plt.tight_layout(); savefig("A_split_class_shift"); plt.show()
""")

md(r"""
**Class shift.** Train has the "core" of every scenario; val/test contain the *later* minutes of each scenario.
* **DoS Hulk** shrinks dramatically in val/test (session de-overlap plus cross-split duplicate removal). Hulk val/test flows are *new* connections with *new* feature vectors.
* **PortScan** loses most rows to de-duplication. nmap generates thousands of identical 1–2-packet probes, so only a small set of distinct probes remains.
* **Heartbleed** exists in train only (one connection). **Infiltration** (29/3/4) and **SQL Injection** (8/8/5) have tiny support, so val/test metrics on them carry very high variance.
* The overall attack rate differs between splits: ≈11 % in train vs ≈1.7 % in val and ≈2.5 % in test. Most of the attack rows that were removed were repeated Hulk/PortScan flows. Val/test are therefore *harder and more realistic* (rare attacks in mostly benign traffic). This matters for PR-AUC: PR-AUC depends on the base rate, so absolute values are compared **within** a split, not across splits.

## A.4 Leakage audit of the features (train only)
Everything here uses **train rows only**, so the audit does not peek at val/test.
""")

code(r"""
tr = df[df.split == "train"]
audit_cols = FEATURES + list(F.FINGERPRINT_DROPS) + ["Destination Port", "Source Port", "Protocol"]
audit_cols = list(dict.fromkeys(audit_cols))
samp_tr = tr.sample(400_000, random_state=CFG.DEFAULT_SEED)
auc1 = F.single_feature_auc(samp_tr[audit_cols], samp_tr.y)
status = {c: ("DROPPED: identifier" if c in F.IDENTIFIER_DROPS else "DROPPED: fingerprint" if c in F.FINGERPRINT_DROPS else "kept") for c in audit_cols}
top = auc1.head(20).to_frame("single-feature ROC-AUC"); top["status"] = top.index.map(status)
top
""")

code(r"""
# Are Init_Win_bytes_* behaviour or attacker-machine fingerprints?
iw = tr[tr.y == 1].groupby("Label")[["Init_Win_bytes_forward", "Init_Win_bytes_backward", "Destination Port"]].agg(
    lambda s: f"{s.value_counts().index[0]} ({100*s.value_counts(normalize=True).iloc[0]:.0f}%)")
iw.columns = [c + "  top value (share)" for c in iw.columns]
display(iw)
b = tr[tr.y == 0]
print("BENIGN: distinct Init_Win_bytes_forward values:", b.Init_Win_bytes_forward.nunique(),
      "| top-3 share:", round(b.Init_Win_bytes_forward.value_counts(normalize=True).head(3).sum(), 3))
""")

md(r"""
**Fingerprint check.** For 9 of the 13 attack types, a single `Init_Win_bytes_forward` value covers 50–97 % of the flows. It is 29200, the Linux default of the Kali attacker; Bot uses 8192, a Windows default. `Init_Win_bytes_backward` is close to a constant per victim service (235 for the attacked web server: 99 % of Hulk flows). `Destination Port` is 100 % a single port for every attack except PortScan. Benign traffic shows 6,862 distinct window values. These columns therefore identify **which machine/script produced the flow** rather than **how it behaves**. A model trained on them learns "Kali's TCP stack → attack", which breaks as soon as the attacker changes OS or the attacked service changes. They are treated like IPs and dropped.

### Burst / capture-session check
Do retained volume/timing features (e.g. `Flow Duration`, packet counts) carry information about *which minute of the capture* a flow came from, beyond the attack itself? Below, a few features are tracked minute by minute inside long attack episodes. Stable distributions mean the feature describes the attack. Drift means it describes the burst.
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
for ax, lab in zip(axes, ["DoS Hulk", "FTP-Patator", "Web Attack - Brute Force"]):
    a = df[(df.Label == lab)]
    for feat in ["Flow Duration", "Total Fwd Packets", "Fwd Packet Length Max"]:
        med = a.groupby("window")[feat].median()
        ax.plot(med.index, F.signed_log1p(med.values), marker=".", label=feat)
    for s, c in cmap.items():
        w = a[a.split == s].window
        if len(w): ax.axvspan(w.min(), w.max(), color=c, alpha=.08)
    ax.set_title(f"{lab}: per-minute median (signed log1p)", fontsize=9); ax.tick_params(axis="x", labelrotation=45, labelsize=7)
axes[0].legend(fontsize=7); plt.tight_layout(); savefig("A_burst_check"); plt.show()
""")

md(r"""
Reading the plot (blue = train minutes, orange = val, green = test):
* **FTP-Patator** is flat for the whole episode. The features describe the brute-force tool itself, not a burst.
* **Web Attack – Brute Force** has a different first ≈4 minutes (larger packets: the tool first fetches the login page), then stays flat.
* **DoS Hulk** shows a clear **phase change around 11:00**: `Flow Duration` collapses by several orders of magnitude and `Fwd Packet Length Max` falls to 0. Late Hulk flows are short and carry no payload, which is consistent with a saturated server that stops completing HTTP exchanges. This phase falls almost entirely into the **test** minutes.

So volume and timing features *do* depend on the phase of a capture burst. They still describe what the traffic does, not which machine sent it, so they are **kept**. Dropping them would remove the signal itself. The chronological split is what keeps this honest: the model is trained on the early phase and tested on the later one, instead of seeing random rows from both. Hulk's small, late-phase test support is a realistic within-scenario shift and is analysed in Part D.

### Ablation: how much do the suspicious columns inflate performance?
A quick `HistGradientBoostingClassifier` (fixed hyper-parameters, 400 k-row train sample) is fit on several feature sets and evaluated by **val PR-AUC**. This is an audit tool only; tuned models come in Part B.
""")

code(r"""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
va = df[df.split == "val"]
sets = {
    "retained features (final)": FEATURES,
    "+ Destination Port": FEATURES + ["Destination Port"],
    "+ Init_Win_bytes_fwd/bwd": FEATURES + list(F.FINGERPRINT_DROPS),
    "only top-5 single-AUC kept features": [c for c in auc1.index if status.get(c) == "kept"][:5],
}
abl = []
for name, cols in sets.items():
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=CFG.DEFAULT_SEED)
    t0 = time.time(); m.fit(samp_tr[cols].replace([np.inf, -np.inf], np.nan), samp_tr.y)
    p = m.predict_proba(va[cols].replace([np.inf, -np.inf], np.nan))[:, 1]
    abl.append({"feature set": name, "n_features": len(cols), "val PR-AUC": round(average_precision_score(va.y, p), 4), "fit s": round(time.time() - t0, 1)})
abl = pd.DataFrame(abl); abl.to_csv(CFG.TABLES / "A_leakage_ablation.csv", index=False); abl
""")

md(r"""
How to read the ablation: if adding a column raises val PR-AUC, the model *uses* it as a shortcut. Here `Destination Port` adds about +0.003 and the two TCP-window fingerprints add about +0.005 PR-AUC. In other words, they cut the remaining error by roughly 40 % and 65 %. Because val shares attacker machines and services with train in this testbed, the shortcut still "works" here, which is exactly why it is dangerous: the gain comes from identity, not behaviour, and would vanish under a new attacker. The final models use the retained feature set only.

### Feature decision table (every column)
""")

code(r"""
rows = []
for c in list(D.ID_COLS) + D.META_COLS:
    rows.append({"feature": c, "decision": "dropped", "category": "identifier / leakage", "reason": F.IDENTIFIER_DROPS[c]})
for c in CONSTANT:
    rows.append({"feature": c, "decision": "dropped", "category": "constant", "reason": "Single value (0) in all 2.8 M rows; zero information."})
for c, r in F.DUPLICATE_COLUMN_DROPS.items():
    rows.append({"feature": c, "decision": "dropped", "category": "duplicate column", "reason": r})
for c, r in F.FINGERPRINT_DROPS.items():
    rows.append({"feature": c, "decision": "dropped", "category": "host fingerprint", "reason": r})
for c in FEATURES:
    why = "Behavioural flow statistic; no identifier content"
    if c in NEAR_CONSTANT: why = "Near-constant binary flag, kept: rare non-zero values may mark rare attacks"
    if c in ("Flow Bytes/s", "Flow Packets/s"): why += "; NaN/±Inf -> NaN -> train-median imputation"
    if c == "Protocol": why = "Transport protocol (0/6/17); describes traffic type, not a host"
    rows.append({"feature": c, "decision": "kept", "category": "flow feature", "reason": why})
rows.append({"feature": "Label", "decision": "target", "category": "target", "reason": "y = (Label != BENIGN); multi-class label kept for analysis only"})
ftab = pd.DataFrame(rows)
ftab["single-feature AUC (train)"] = ftab.feature.map(auc1.round(3))
ftab.to_csv(CFG.TABLES / "A_feature_decisions.csv", index=False)
print(ftab.decision.value_counts().to_dict(), "| total columns:", len(ftab))
ftab
""")

md("## A.5 Covariate shift between splits (PSI, train-quantile bins)")

code(r"""
psi = pd.DataFrame({
    "PSI train→val": {c: F.psi(tr[c].to_numpy(), va[c].to_numpy()) for c in FEATURES},
    "PSI train→test": {c: F.psi(tr[c].to_numpy(), df.loc[df.split == "test", c].to_numpy()) for c in FEATURES},
    "PSI train→DDoS slice": {c: F.psi(tr[c].to_numpy(), shift[c].to_numpy()) for c in FEATURES},
}).round(3).sort_values("PSI train→test", ascending=False)
psi.to_csv(CFG.TABLES / "A_psi.csv")
print("PSI rule of thumb: <0.1 stable, 0.1–0.25 moderate, >0.25 major shift")
print("features with major shift (>0.25):", {k: int((psi[k] > 0.25).sum()) for k in psi})
psi.head(12)
""")

md(r"""
Val/test show only small-to-moderate covariate shift relative to train. The held-out **DDoS slice** is strongly shifted on many features, so it is a real *regime shift* stress test for Part D.

## A.6 Train-only preprocessing and export
Pipeline: `±Inf → NaN` → signed `log1p` (flow counters span 9+ orders of magnitude) → `SimpleImputer(median)` → `RobustScaler`. It is **fit on train only** and then applied to val, test and the shift slice. All later notebooks load these exact arrays, so every model sees identical splits and preprocessing.
""")

code(r"""
X_tr_raw = df.loc[df.split == "train", FEATURES]
prep = F.make_preprocessor().fit(X_tr_raw)          # <-- fit on TRAIN ONLY
imp = prep.named_steps["imputer"]; sc = prep.named_steps["scaler"]
print("imputer statistics learned from train rows only:", X_tr_raw.shape)

out = {}
for name, part in [("train", df[df.split == "train"]), ("val", df[df.split == "val"]),
                   ("test", df[df.split == "test"]), ("shift", shift)]:
    X = prep.transform(part[FEATURES]).astype(np.float32)
    assert np.isfinite(X).all()
    np.save(CFG.DATA_PROCESSED / f"X_{name}.npy", X)
    meta = part[["Flow ID", "ts", "day", "group", "session", "Label", "y"]].reset_index(drop=True)
    meta.to_parquet(CFG.DATA_PROCESSED / f"meta_{name}.parquet", index=False)
    part[FEATURES].astype(np.float32).reset_index(drop=True).to_parquet(CFG.DATA_PROCESSED / f"raw_{name}.parquet", index=False)
    out[name] = (X.shape, round(float(meta.y.mean()), 4))
joblib.dump(prep, CFG.DATA_PROCESSED / "preprocessor.joblib")
json.dump({"features": FEATURES, "shift_holdout": CFG.SHIFT_HOLDOUT}, open(CFG.DATA_PROCESSED / "features.json", "w"), indent=1)
pd.DataFrame(out, index=["X shape", "attack rate"]).T
""")

code(r"""
# sanity: scaled train is centred (median≈0), val/test are NOT re-fitted
Xtr = np.load(CFG.DATA_PROCESSED / "X_train.npy"); Xte = np.load(CFG.DATA_PROCESSED / "X_test.npy")
print("train median |max| over features:", np.abs(np.median(Xtr, axis=0)).max().round(4))
print("test  median |max| over features:", np.abs(np.median(Xte, axis=0)).max().round(4), "(non-zero => scaler not refit on test)")
""")

md(r"""
## Summary of Part A
* **Cleaning:** 288,602 empty padding rows and 203 exact duplicate rows removed. Label encoding fixed. 12-hour timestamps repaired. NaN/±Inf (only in `Flow Bytes/s`, `Flow Packets/s`) are imputed with the train median.
* **Features:** 8 identifier/meta columns, 8 constant, 5 duplicate and 2 fingerprint columns dropped; **the remaining flow features are kept** (see `results/tables/A_feature_decisions.csv`).
* **Split:** group-aware (1-minute groups) and chronological inside every scenario. Overlap of groups and sessions between train/val/test is **0**, verified by the assertion above. Val/test vectors already seen in an earlier split are removed.
* **Leakage vectors found and neutralised:** identifiers/ports, attacker TCP-stack fingerprints, multi-record TCP sessions (DoS Hulk, Heartbleed), and massive cross-split duplicate vectors (PortScan, Hulk, short benign flows).
* **Shift slice:** the DDoS scenario is held out completely for the regime-shift stress test.
* **Preprocessing** is fit on train only. The exported arrays are shared by Parts B–D.
""")

build(C, Path(__file__).resolve().parents[1] / "notebooks" / "01_eda_leakage_split.ipynb")
print("ok")
