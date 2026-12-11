"""Builds notebooks/04_benchmark_shift_errors.ipynb (Part D)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nb import build

C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

md(r"""
# Part D — Multi-Seed Benchmarking, Regime-Shift Stress Test & Error Analysis

Inputs: the shared splits from Part A, the selected baselines from Part B (`results/tables/B_selected_models.json`) and the selected MLP configuration from Part C (`results/tables/C_selected_model.json`). Every threshold is chosen on **validation** with the same rule (max F1) and then locked. Test and the shift slices are only scored.

1. **D.1** Multi-seed test table (mean ± std): PR-AUC, Precision, Recall, Macro/Weighted F1, FPR, train time, inference latency, parameters.
2. **D.2** Regime shift: (a) the **unseen DDoS scenario** held out in Part A; (b) a **traffic-speed perturbation** of the test set (time compression / stretching); (c) Gaussian feature noise.
3. **D.3** Error analysis: confusion matrices plus concrete cases explained through feature geometry, decision boundaries and class imbalance.
""")

code(r"""
import sys, os, json, copy, time
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, torch, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve, confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from src import config as CFG, metrics as M, timing as T
from src.train_mlp import TrainConfig, train, predict_proba
from src.models import count_params

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
sns.set_theme(style="whitegrid")
def savefig(name): plt.savefig(CFG.FIGURES / f"{name}.png", dpi=130, bbox_inches="tight")

P = CFG.DATA_PROCESSED
FEATURES = json.load(open(P / "features.json"))["features"]
S_ALL = ["train", "val", "test", "shift"]
X = {s: np.load(P / f"X_{s}.npy") for s in S_ALL}
meta = {s: pd.read_parquet(P / f"meta_{s}.parquet") for s in S_ALL}
y = {s: meta[s].y.to_numpy() for s in S_ALL}
raw_test = pd.read_parquet(P / "raw_test.parquet")
prep = joblib.load(P / "preprocessor.joblib")
selB = json.load(open(CFG.TABLES / "B_selected_models.json"))
selC = json.load(open(CFG.TABLES / "C_selected_model.json"))
print("baselines:", selB); print("MLP variant:", selC["variant"], "| config:", selC["config"])
torch.set_num_threads(os.cpu_count())
hgb42 = joblib.load(CFG.CHECKPOINTS / "hgb.joblib")
""")

md(r"""
## D.1 Multi-seed evaluation
* **MLP:** the selected configuration is re-trained from scratch with seeds **42, 1024, 2026**. Each seed gets its own early stopping and its own validation threshold.
* **HGB:** re-trained with the same three `random_state` values. Early stopping and feature subsampling are off, so the only source of randomness is the **binning**: with more than 200 k rows, HGB computes its 255 bin edges from a random 200 k-row subsample drawn with `random_state`. Bin edges therefore move slightly between seeds.
* **Logistic Regression** (lbfgs, convex objective) is deterministic: one fit is reported, with std = 0 by construction.
""")

code(r"""
mlp_cfg = TrainConfig(**{k: v for k, v in selC["config"].items()})
records, mlp_models, mlp_proba, hgb_proba = [], {}, {}, {}

for seed in CFG.SEEDS:
    cfg = copy.copy(mlp_cfg); cfg.seed = seed
    model, hist, info = train(X["train"], y["train"], X["val"], y["val"], cfg)
    p = {s: predict_proba(model, X[s]) for s in S_ALL}
    t, _ = M.select_threshold(y["val"], p["val"])
    gpu = T.inference_ms_per_1k(lambda Z: predict_proba(model, Z), X["test"])
    cpu_model = copy.deepcopy(model).cpu()
    cpu = T.inference_ms_per_1k(lambda Z: predict_proba(cpu_model, Z, dev=torch.device("cpu")), X["test"])
    r = M.evaluate(y["test"], p["test"], t)
    records.append({"model": "MLP", "seed": seed, **r, "train_s": info["train_s"], "ms_1k_cpu": cpu["ms_per_1k_median"],
                    "ms_1k_gpu": gpu["ms_per_1k_median"], "params": info["params"], "best_epoch": info["best_epoch"]})
    mlp_models[seed], mlp_proba[seed] = model, {**p, "threshold": t}
    print(f"MLP seed {seed}: test PR-AUC {r['pr_auc']:.4f}, recall {r['recall']:.4f}, t={t:.3f}, epoch {info['best_epoch']}")

hp = {k: v for k, v in selB["HGB"].items() if k not in ("threshold", "train_s")}
for seed in CFG.SEEDS:
    m = HistGradientBoostingClassifier(**hp, max_leaf_nodes=None if hp["max_depth"] else 127, l2_regularization=1.0,
                                       class_weight="balanced", early_stopping=False, random_state=seed)
    m, fit_s = T.timed(m.fit, X["train"], y["train"])
    p = {s: m.predict_proba(X[s])[:, 1] for s in S_ALL}
    t, _ = M.select_threshold(y["val"], p["val"])
    cpu = T.inference_ms_per_1k(lambda Z: m.predict_proba(Z), X["test"])
    records.append({"model": "HGB", "seed": seed, **M.evaluate(y["test"], p["test"], t), "train_s": fit_s,
                    "ms_1k_cpu": cpu["ms_per_1k_median"], "ms_1k_gpu": np.nan, "params": np.nan})
    hgb_proba[seed] = {**p, "threshold": t}

lr_model = joblib.load(CFG.CHECKPOINTS / "logreg.joblib")
lr_p = {s: np.load(P / "preds" / f"LogReg_{s}.npy") for s in S_ALL}
lr_t = selB["LogReg"]["threshold"]
tB = pd.read_csv(CFG.TABLES / "B_timing.csv").set_index("model")
records.append({"model": "LogReg", "seed": "deterministic", **M.evaluate(y["test"], lr_p["test"], lr_t), "train_s": tB.loc["LogReg", "train time s"],
                "ms_1k_cpu": T.inference_ms_per_1k(lambda Z: lr_model.predict_proba(Z), X["test"])["ms_per_1k_median"],
                "ms_1k_gpu": np.nan, "params": lr_model.coef_.size + 1})
runs = pd.DataFrame(records); runs.to_csv(CFG.TABLES / "D_seed_runs.csv", index=False)
runs[["model", "seed", "pr_auc", "precision", "recall", "f1", "macro_f1", "weighted_f1", "fpr", "threshold", "train_s", "ms_1k_cpu", "ms_1k_gpu"]].round(4)
""")

code(r"""
cols = {"pr_auc": "PR-AUC", "precision": "Precision", "recall": "Recall", "macro_f1": "Macro F1", "weighted_f1": "Weighted F1",
        "fpr": "FPR", "train_s": "Train time (s)", "ms_1k_cpu": "Inference CPU (ms/1k)", "ms_1k_gpu": "Inference GPU (ms/1k)"}
def fmt(s):
    s = s.dropna()
    if s.empty: return "—"
    sd = s.std(ddof=1) if len(s) > 1 else 0.0
    return f"{s.mean():.4f} ± {sd:.4f}" if s.mean() < 10 else f"{s.mean():.1f} ± {sd:.1f}"
table = pd.DataFrame({m: {v: fmt(runs.loc[runs.model == m, k]) for k, v in cols.items()} for m in ["LogReg", "HGB", "MLP"]}).T
table["Trainable params"] = ["%d" % (lr_model.coef_.size + 1), f"— ({hp['max_iter']} trees, non-parametric)", f"{int(runs.loc[runs.model == 'MLP', 'params'].iloc[0]):,}"]
table["Seeds"] = ["1 (deterministic)", "3", "3"]
table.to_csv(CFG.TABLES / "D_main_table.csv"); table
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
curves = {"LogReg": lr_p["test"], "HGB": hgb_proba[42]["test"], **{f"MLP seed {s}": mlp_proba[s]["test"] for s in CFG.SEEDS}}
for name, p in curves.items():
    pr, rc, _ = precision_recall_curve(y["test"], p)
    ax[0].plot(rc, pr, lw=1.3, label=f"{name} (AP {M.pr_auc(y['test'], p):.3f})")
    ax[1].plot(rc, pr, lw=1.3)
ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision"); ax[0].set_title("Test PR curves"); ax[0].legend(fontsize=8)
ax[1].set_xlim(0.6, 1.0); ax[1].set_ylim(0.9, 1.0); ax[1].set_title("zoom"); ax[1].set_xlabel("recall")
plt.tight_layout(); savefig("D_pr_curves"); plt.show()
""")

code(r"""
lab = meta["test"].Label
det = pd.DataFrame({"test support": lab.value_counts(),
                    "LogReg": M.per_class_recall(lab, y["test"], lr_p["test"], lr_t),
                    "HGB": M.per_class_recall(lab, y["test"], hgb_proba[42]["test"], hgb_proba[42]["threshold"]),
                    "MLP (mean of 3 seeds)": pd.concat([M.per_class_recall(lab, y["test"], mlp_proba[s]["test"], mlp_proba[s]["threshold"]) for s in CFG.SEEDS], axis=1).mean(axis=1)})
det = det.sort_values("test support", ascending=False); det.to_csv(CFG.TABLES / "D_per_class_detection.csv")
print("share of flows flagged as ATTACK per original label at the locked thresholds (BENIGN row = false-alarm rate)")
det.round(4)
""")

md(r"""
### Threshold transfer: validation vs test
Parts B and C showed that the max-F1 threshold, chosen on validation, loses recall on test. The table below quantifies this for every model **without changing the locked thresholds**. It compares the recall the locked threshold achieved on validation with the recall it achieves on test, and also shows what a more permissive operating point (max recall at FPR ≤ 0.1 % on *validation*) would have given on test. This is a diagnostic, not a re-selection.
""")

code(r"""
rows = []
for name, pv, pt in [("LogReg", lr_p["val"], lr_p["test"]), ("HGB", hgb_proba[42]["val"], hgb_proba[42]["test"]),
                     ("MLP seed 42", mlp_proba[42]["val"], mlp_proba[42]["test"])]:
    sw = M.threshold_sweep(y["val"], pv)
    t_f1, _ = M.select_threshold(y["val"], pv)
    ok = sw[sw.fpr <= 0.001]; t_fpr = float(ok.loc[ok.recall.idxmax(), "threshold"])
    for rule, t in [("max F1 (locked)", t_f1), ("max recall @ val FPR<=0.1%", t_fpr)]:
        v = M.evaluate(y["val"], pv, t, as_row=True); te = M.evaluate(y["test"], pt, t, as_row=True)
        rows.append({"model": name, "rule": rule, "threshold": t, "val recall": v["recall"], "test recall": te["recall"],
                     "val FPR": v["fpr"], "test FPR": te["fpr"], "test precision": te["precision"]})
transfer = pd.DataFrame(rows); transfer.to_csv(CFG.TABLES / "D_threshold_transfer.csv", index=False); transfer.round(4)
""")

md(r"""
## D.2 Regime-shift stress tests

### (a) Unseen attack scenario: DDoS (LOIC, Friday afternoon)
No model has seen a single DDoS flow: the whole scenario was removed before the split in Part A. The shift slice is **all 124,756 DDoS flows plus the BENIGN flows of the test split**, so the false-alarm side is identical to the main test set. It is scored with the locked thresholds.
""")

code(r"""
ben = y["test"] == 0
def t_fpr(pv, cap=0.001):
    sw = M.threshold_sweep(y["val"], pv); ok = sw[sw.fpr <= cap]
    return float(ok.loc[ok.recall.idxmax(), "threshold"])
def shift_eval(p_test, p_shift, t, pv):
    yy = np.r_[np.zeros(ben.sum()), np.ones(len(p_shift))]
    pp = np.r_[p_test[ben], p_shift]
    r = M.evaluate(yy, pp, t)
    return {"PR-AUC (DDoS + test benign)": r["pr_auc"], "DDoS recall @ locked t": float((p_shift >= t).mean()),
            "FPR (test benign)": r["fpr"], "median DDoS score": float(np.median(p_shift)),
            "DDoS recall @ val-FPR<=0.1% t": float((p_shift >= t_fpr(pv)).mean())}
sh = [{"model": "LogReg", **shift_eval(lr_p["test"], lr_p["shift"], lr_t, lr_p["val"])}]
sh += [{"model": "HGB", **shift_eval(hgb_proba[42]["test"], hgb_proba[42]["shift"], hgb_proba[42]["threshold"], hgb_proba[42]["val"])}]
sh += [{"model": f"MLP seed {s}", **shift_eval(mlp_proba[s]["test"], mlp_proba[s]["shift"], mlp_proba[s]["threshold"], mlp_proba[s]["val"])} for s in CFG.SEEDS]
shift_tab = pd.DataFrame(sh).set_index("model")
shift_tab.loc["MLP mean"] = shift_tab.filter(like="MLP seed", axis=0).mean()
shift_tab.to_csv(CFG.TABLES / "D_shift_ddos.csv"); shift_tab.round(4)
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 3.5))
for name, p in [("LogReg", lr_p["shift"]), ("HGB", hgb_proba[42]["shift"]), ("MLP seed 42", mlp_proba[42]["shift"])]:
    ax.hist(p, bins=50, range=(0, 1), histtype="step", lw=1.8, label=name, density=True)
ax.set_yscale("log"); ax.set_xlabel("predicted attack probability"); ax.set_title("Scores on the unseen DDoS flows")
ax.legend(); plt.tight_layout(); savefig("D_ddos_scores"); plt.show()
""")

md(r"""
### (b) Traffic-speed perturbation of the test set
A physically consistent "regime" change: the same flows replayed **k times faster** (k > 1, e.g. a faster link or a more aggressive tool) or slower (k < 1). Applied to the **raw** test features before the train-fitted preprocessor:
* duration / inter-arrival / active / idle times are divided by k;
* per-second rates (`… /s`) are multiplied by k;
* packet counts, sizes, flags and header lengths are unchanged.

All thresholds stay locked. Note that k = 1 re-derives the test features from the raw values stored as float32 in Part A, so it is the reference point *for this experiment*. For HGB it does **not** exactly equal the main test result; see the numerical-fragility check right after the plot.
""")

code(r"""
TIME_COLS = [c for c in FEATURES if any(w in c for w in ["Duration", "IAT", "Active", "Idle"])]
RATE_COLS = [c for c in FEATURES if c.endswith("/s")]
print("time features:", len(TIME_COLS), "| rate features:", RATE_COLS)
KS = [0.1, 0.25, 0.5, 1, 2, 4, 10]
pert = []
for k in KS:
    R = raw_test.copy()
    R[TIME_COLS] = R[TIME_COLS] / k; R[RATE_COLS] = R[RATE_COLS] * k
    Xk = prep.transform(R[FEATURES]).astype(np.float32)
    preds = {"LogReg": (lr_model.predict_proba(Xk)[:, 1], lr_t),
             "HGB": (joblib.load(CFG.CHECKPOINTS / "hgb.joblib").predict_proba(Xk)[:, 1], selB["HGB"]["threshold"])}
    for s in CFG.SEEDS:
        preds[f"MLP{s}"] = (predict_proba(mlp_models[s], Xk), mlp_proba[s]["threshold"])
    for name, (p, t) in preds.items():
        r = M.evaluate(y["test"], p, t)
        pert.append({"k": k, "model": "MLP" if name.startswith("MLP") else name, "seed": name, "pr_auc": r["pr_auc"], "recall": r["recall"], "fpr": r["fpr"]})
pert = pd.DataFrame(pert)
pert_mean = pert.groupby(["k", "model"])[["pr_auc", "recall", "fpr"]].agg(["mean", "std"]).round(4)
pert_mean.to_csv(CFG.TABLES / "D_shift_speed.csv"); pert_mean
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for i, met in enumerate(["pr_auc", "recall", "fpr"]):
    for name, g in pert.groupby("model"):
        mm = g.groupby("k")[met].agg(["mean", "std"]).fillna(0)
        ax[i].errorbar(mm.index, mm["mean"], yerr=mm["std"], marker="o", capsize=3, label=name)
    ax[i].set_xscale("log"); ax[i].set_xlabel("speed factor k (log)"); ax[i].set_title(met); ax[i].axvline(1, c="grey", ls=":")
ax[2].set_yscale("log"); ax[0].legend()
plt.tight_layout(); savefig("D_shift_speed"); plt.show()
""")

md(r"""
### Numerical-fragility check
Re-deriving the scaled test features from the float32-stored raw values changes them by at most ≈2·10⁻⁶. That is pure floating-point rounding, with no change to the traffic. How much do the predictions move?
""")

code(r"""
X1 = prep.transform(raw_test[FEATURES]).astype(np.float32)
d = np.abs(X1 - X["test"])
frag = {"max |Δx|": float(d.max()), "rows with any |Δx| > 1e-6": int((d > 1e-6).any(axis=1).sum())}
rows = []
for name, f, t in [("LogReg", lambda Z: lr_model.predict_proba(Z)[:, 1], lr_t), ("HGB", lambda Z: hgb42.predict_proba(Z)[:, 1], selB["HGB"]["threshold"]),
                   ("MLP seed 42", lambda Z: predict_proba(mlp_models[42], Z), mlp_proba[42]["threshold"])]:
    p0, p1 = f(X["test"]), f(X1)
    rows.append({"model": name, "attack flows whose score changed (>1e-6)": int(((np.abs(p0 - p1) > 1e-6) & (y["test"] == 1)).sum()),
                 "max |Δscore|": float(np.abs(p0 - p1).max()), "recall before": float((p0[y["test"] == 1] >= t).mean()),
                 "recall after": float((p1[y["test"] == 1] >= t).mean())})
print(frag); pd.DataFrame(rows).round(4)
""")

md("### (c) Gaussian feature noise (in the scaled feature space, σ in units of the train IQR)")

code(r"""
rng = np.random.default_rng(CFG.DEFAULT_SEED)
noise = []
for sigma in [0, 0.05, 0.1, 0.2, 0.5]:
    Xn = (X["test"] + rng.normal(0, sigma, X["test"].shape)).astype(np.float32)
    for name, p, t in [("LogReg", lr_model.predict_proba(Xn)[:, 1], lr_t), ("HGB", hgb42.predict_proba(Xn)[:, 1], selB["HGB"]["threshold"])] + \
                      [(f"MLP", predict_proba(mlp_models[s], Xn), mlp_proba[s]["threshold"]) for s in CFG.SEEDS]:
        r = M.evaluate(y["test"], p, t); noise.append({"sigma": sigma, "model": name, "pr_auc": r["pr_auc"], "recall": r["recall"], "fpr": r["fpr"]})
noise = pd.DataFrame(noise).groupby(["sigma", "model"]).mean().round(4)
noise.to_csv(CFG.TABLES / "D_shift_noise.csv"); noise.unstack("model")
""")

md(r"""
## D.3 Error analysis
### Confusion matrices (test, locked thresholds; MLP = seed 42)
""")

code(r"""
pred_bin = {"LogReg": lr_p["test"] >= lr_t, "HGB": hgb_proba[42]["test"] >= hgb_proba[42]["threshold"],
            "MLP": mlp_proba[42]["test"] >= mlp_proba[42]["threshold"]}
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, (name, yhat) in zip(ax, pred_bin.items()):
    cm = confusion_matrix(y["test"], yhat)
    sns.heatmap(cm, annot=np.array([[f"{v:,}\n({v / cm[i].sum():.2%})" for v in row] for i, row in enumerate(cm)]), fmt="",
                cmap="Blues", cbar=False, ax=a, xticklabels=["BENIGN", "ATTACK"], yticklabels=["BENIGN", "ATTACK"])
    a.set_title(name); a.set_xlabel("predicted"); a.set_ylabel("true")
plt.tight_layout(); savefig("D_confusion"); plt.show()

err = pd.DataFrame({name: pd.Series(np.where(y["test"] == 1, ~yhat, yhat)).groupby(lab.values).sum() for name, yhat in pred_bin.items()})
err.insert(0, "support", lab.value_counts()); err = err.sort_values("support", ascending=False)
print("errors per original label (BENIGN row = false positives, other rows = missed attacks)"); err
""")

md(r"""
Helper tools used for the cases below (all fitted on **train** only):
* a k-NN index (k = 10) on a 300 k-row stratified train sample in the scaled feature space, to ask **what the training data around an error looks like**;
* train percentiles of each feature, to measure how far a flow lies outside the training range.
""")

code(r"""
rs = np.random.default_rng(CFG.DEFAULT_SEED)
tr_idx = np.r_[rs.choice(np.where(y["train"] == 0)[0], 200_000, replace=False), np.where(y["train"] == 1)[0][rs.permutation((y["train"] == 1).sum())[:100_000]]]
nn = NearestNeighbors(n_neighbors=10).fit(X["train"][tr_idx])
tr_lab = meta["train"].Label.to_numpy()[tr_idx]
def neighbours(rows):
    d, i = nn.kneighbors(X["test"][rows])
    labs = tr_lab[i]
    att = pd.Series(labs.ravel()); att = att[att != "BENIGN"]
    return pd.Series({"share of BENIGN neighbours": (labs == "BENIGN").mean(), "median NN distance": float(np.median(d[:, 0])),
                      "most common neighbour label": pd.Series(labs.ravel()).value_counts().index[0],
                      "most common ATTACK neighbour (share of attack neighbours)":
                          f"{att.value_counts().index[0]} ({att.value_counts(normalize=True).iloc[0]:.0%})" if len(att) else "—"})
lo, hi = np.percentile(X["train"], 0.5, axis=0), np.percentile(X["train"], 99.5, axis=0)
def out_of_range(rows):
    Z = X["test"][rows]; return float(((Z < lo) | (Z > hi)).mean(axis=1).mean())
raw_med = lambda rows, cols: raw_test.iloc[rows][cols].median()
""")

md("### Case 1 — Rare attack missed as BENIGN: Bot (0 % detected by all models)")

code(r"""
bot = np.where(lab == "Bot")[0]; ben_rows = np.where(lab == "BENIGN")[0]
print("Bot test flows:", len(bot), "| max score  LogReg %.3f  HGB %.3f  MLP %.3f" % (lr_p["test"][bot].max(), hgb_proba[42]["test"][bot].max(), mlp_proba[42]["test"][bot].max()))
display(pd.DataFrame({"Bot (test)": neighbours(bot), "BENIGN (test, sample)": neighbours(rs.choice(ben_rows, 3000, replace=False))}))
key = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Bwd Packet Length Mean", "Flow IAT Mean", "Protocol"]
cmp_ = pd.DataFrame({"Bot test median": raw_med(bot, key), "BENIGN test median": raw_med(ben_rows, key)})
bot_tr = np.where(meta["train"].Label == "Bot")[0]
cmp_["Bot train median"] = pd.read_parquet(P / "raw_train.parquet").iloc[bot_tr][key].median()
cmp_
""")

code(r"""
pca = PCA(2, random_state=CFG.DEFAULT_SEED).fit(X["train"][tr_idx])
Zb = pca.transform(X["train"][tr_idx][tr_lab == "BENIGN"][:30000]); Za = pca.transform(X["train"][tr_idx][tr_lab != "BENIGN"][:30000])
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(*Zb.T, s=1, alpha=.15, c="#4C72B0", label="train BENIGN"); ax.scatter(*Za.T, s=1, alpha=.15, c="#C44E52", label="train ATTACK")
ax.scatter(*pca.transform(X["test"][bot]).T, s=14, c="gold", edgecolor="k", lw=.3, label="test Bot (all missed)")
ax.set_title(f"PCA of the scaled feature space ({pca.explained_variance_ratio_.sum():.0%} variance)"); ax.legend(markerscale=6)
plt.tight_layout(); savefig("D_case_bot_pca"); plt.show()
""")

md("**Case 1: why Bot is missed (rare attack → BENIGN).**
* **What happens.** All 317 test Bot flows are missed by all three models. The highest scores they ever receive are 0.43 (LogReg), 0.87 (HGB) and 0.49 (MLP), so no reasonable threshold would catch them.
* **Feature geometry.** In the PCA plot, the test Bot flows collapse to one tiny spot *inside* the dense benign cloud: they are almost identical flows. Their medians are 3 + 3 packets, **0 bytes of forward payload**, 18 bytes back, ≈1 s duration. The **train** Bot flows looked different: they carried C&C payload (median 207 bytes forward, 134 back). So the late-Friday Bot traffic in test is a different behaviour (empty keep-alive / connection checks) from the early Bot traffic the models learned.
* **Neighbourhood / imbalance.** 66 % of their 10 nearest train neighbours are BENIGN. They sit 5× closer to train data than a typical benign flow (median NN distance 0.017 vs 0.085), i.e. in a very dense region shared by benign flows and the few empty Bot flows of train (the only attack neighbours are Bot, 100 %). With about 2 benign flows per Bot flow locally, a calibrated model cannot give them high scores; the max scores of ≈0.4–0.5 reflect exactly that ratio. In Part A, Bot also showed up among the *conflicting duplicate vectors* (737 rows): identical features, different labels.
* **Why it was "easy" before.** With destination port 8080 and the Windows TCP window 8192, which Part A removed as fingerprints, Bot is trivially separable. That separation measures the *machine*, not the behaviour.
* **What would help.** Single-flow features cannot detect beaconing. Host- or time-window aggregates (periodicity of connections to the same C&C endpoint, flow counts per host per minute) are the standard way to detect bots.")

md("### Case 2 — High-volume / bursty BENIGN flows raised as false positives")

code(r"""
fp_any = np.where((y["test"] == 0) & (pred_bin["HGB"] | pred_bin["MLP"] | pred_bin["LogReg"]))[0]
fp_tab = pd.DataFrame({name: [int(((y["test"] == 0) & yhat).sum())] for name, yhat in pred_bin.items()}, index=["false positives"])
display(fp_tab)
fp_tree = np.where((y["test"] == 0) & (pred_bin["HGB"] | pred_bin["MLP"]))[0]
display(pd.DataFrame({"FP (HGB or MLP)": neighbours(fp_tree), "all BENIGN test (sample)": neighbours(rs.choice(ben_rows, 3000, replace=False))}))
key2 = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Packets/s", "Flow Bytes/s", "Fwd Packet Length Max", "Bwd Packet Length Mean", "Flow IAT Mean"]
npk = lambda rows: (raw_test.iloc[rows]["Total Fwd Packets"] + raw_test.iloc[rows]["Total Backward Packets"])
print(f"flows with <= 3 packets: FP {(npk(fp_tree) <= 3).mean():.1%} vs all BENIGN {(npk(ben_rows) <= 3).mean():.1%}")
pd.DataFrame({"FP median": raw_med(fp_tree, key2), "BENIGN median": raw_med(ben_rows, key2)})
""")

code(r"""
fp_detail = meta["test"].iloc[fp_tree][["ts", "Label"]].assign(
    LogReg=lr_p["test"][fp_tree], HGB=hgb_proba[42]["test"][fp_tree], MLP=mlp_proba[42]["test"][fp_tree])
fp_detail = pd.concat([fp_detail.reset_index(drop=True), raw_test.iloc[fp_tree][key2].reset_index(drop=True)], axis=1)
print("false positives by day / hour:"); display(fp_detail.groupby([fp_detail.ts.dt.day_name(), fp_detail.ts.dt.hour]).size().sort_values(ascending=False).head(8))
fp_detail.sort_values("MLP", ascending=False).head(8).round({c: 3 for c in fp_detail.columns if c not in ("ts", "Label")})
""")

md("**Case 2: why benign flows raise alarms (false positives).**
* **Counts.** LogReg raises 3,234 false alarms (1.14 % of benign traffic), HGB 18 and MLP 26.
* **Where they are.** Only 27 % of the train neighbours of the HGB/MLP false positives are BENIGN (vs 99.9 % for a typical benign flow). The false positives are also ≈4× further from any train point (median NN distance 0.33 vs 0.09). They are **rare benign shapes in sparse regions that train data labels as attack**.
* **Two concrete shapes** (rows in the table above):
  1. **Micro-bursts** (Thursday ≈14:00): 2 forward + 1 backward packet, 6-byte payload, < 1 ms, so the *rates* are huge (3,500–6,300 packets/s, 11–21 kB/s). HGB and MLP score them 1.0. At the flow level they are indistinguishable from scan or flood probes.
  2. **Long silent connections** (e.g. Wednesday 17:02, Friday 11:47–11:53): 5–59 s long, 2–3 forward packets, **zero payload**, 0.07–0.8 packets/s. This is exactly the signature of *slow* DoS (slowloris / Slowhttptest holds connections open without sending data). The MLP scores all of them 1.0; HGB splits them (0.04–0.06 for some, 1.0 for others).
* **Why.** These are geometry and imbalance effects, not model bugs. Benign idle TCP sessions and slow-DoS sessions are physically the same at the flow level. In train, the region of "long + zero payload + few packets" is dominated by slow-DoS flows, and the class weight (7.8×) pushes the boundary further into benign territory. The MLP's smooth boundary covers the whole region; the trees cut it more narrowly, which is consistent with HGB raising fewer false alarms of this shape but missing more slow DoS (slowloris, Case 3).")

md("### Case 3 — MLP and trees disagree")

code(r"""
dis_mlp = np.where(pred_bin["MLP"] & ~pred_bin["HGB"])[0]      # MLP flags, HGB does not
dis_hgb = np.where(~pred_bin["MLP"] & pred_bin["HGB"])[0]      # HGB flags, MLP does not
agree = np.where(pred_bin["MLP"] == pred_bin["HGB"])[0]
summ = pd.DataFrame({
    "MLP flags, HGB not": [len(dis_mlp), (y["test"][dis_mlp] == 1).mean() if len(dis_mlp) else np.nan, out_of_range(dis_mlp) if len(dis_mlp) else np.nan],
    "HGB flags, MLP not": [len(dis_hgb), (y["test"][dis_hgb] == 1).mean() if len(dis_hgb) else np.nan, out_of_range(dis_hgb) if len(dis_hgb) else np.nan],
    "models agree": [len(agree), np.nan, out_of_range(rs.choice(agree, 20000, replace=False))]},
    index=["flows", "share that are real attacks", "mean share of features outside train [0.5, 99.5] pct"])
display(summ.round(4))
print("labels — MLP flags / HGB not:"); display(lab.iloc[dis_mlp].value_counts().head(8))
print("labels — HGB flags / MLP not:"); display(lab.iloc[dis_hgb].value_counts().head(8))
""")

code(r"""
# concrete example: the disagreement flow (true attack) with the largest score gap
cand = np.r_[dis_mlp, dis_hgb]
cand = cand[y["test"][cand] == 1] if (y["test"][cand] == 1).any() else cand
gap = np.abs(mlp_proba[42]["test"][cand] - hgb_proba[42]["test"][cand])
ex = cand[np.argsort(-gap)[:3]]
zz = pd.DataFrame(X["test"][ex], columns=FEATURES)
outside = ((X["test"][ex] < lo) | (X["test"][ex] > hi))
show = pd.DataFrame({"label": lab.iloc[ex].values, "MLP p": mlp_proba[42]["test"][ex], "HGB p": hgb_proba[42]["test"][ex],
                     "#features outside train range": outside.sum(axis=1)})
display(show.round(4))
for j, r in enumerate(ex):
    feats = [FEATURES[i] for i in np.where(outside[j])[0]][:6]
    print(f"example {j}: outside-range features -> {feats}")
""")

md("**Case 3: when the MLP and the trees disagree.**
* **Size.** The two models disagree on 707 test flows (0.24 %). 431 are flagged only by the MLP and 276 only by HGB, and in both groups ≈96 % are real attacks. Each model catches attacks the other misses.
* **Out of range.** Disagreements happen **out of the training range**. In disagreement flows, 2.0–2.2 % of the features lie outside the train [0.5, 99.5] percentile range, vs 0.37 % when the models agree: about 6× more extrapolation.
* **Concrete example (decision-boundary geometry).** Three PortScan flows have every feature within range except `Flow Bytes/s`. HGB gives 0.9996 and the MLP gives **0.000**.
  * A tree compares each feature with fixed split thresholds. A value beyond the largest threshold simply falls into the outermost bin, and the prediction is driven by the other, in-range features. This is constant extrapolation.
  * The MLP is a piecewise-linear function (GELU ≈ ReLU far from 0). Far outside the data it extrapolates *linearly*: one extreme coordinate multiplied by large learned weights dominates the logit and pushes it to −∞, which gives a confident wrong answer.
* **Where each model wins.** The MLP wins on **DoS slowloris** (320 of its 431 extra detections; test recall 0.91 vs 0.54). The smooth boundary covers the whole "long, low-payload connection" region (the same property that causes its false alarms in Case 2). HGB wins on **Slowhttptest** (145) and **PortScan** (64), where its axis-aligned cuts isolate narrow, specific value combinations.")

md("### Case 4 — Late-phase DoS: Slowhttptest / Hulk lose recall between validation and test")

code(r"""
rows4 = []
for cls in ["DoS Slowhttptest", "DoS Hulk", "DoS slowloris", "PortScan"]:
    for s in ["val", "test"]:
        idx = np.where(meta[s].Label == cls)[0]
        if not len(idx): continue
        p = mlp_proba[42][s][idx]; ph = hgb_proba[42][s][idx]
        rows4.append({"class": cls, "split": s, "n": len(idx), "MLP median p": np.median(p), "MLP recall": (p >= mlp_proba[42]["threshold"]).mean(),
                      "HGB median p": np.median(ph), "HGB recall": (ph >= hgb_proba[42]["threshold"]).mean(),
                      "share with score in [0.5, t)": ((p >= 0.5) & (p < mlp_proba[42]["threshold"])).mean()})
pd.DataFrame(rows4).round(4)
""")

code(r"""
sh_idx = np.where(lab == "DoS Slowhttptest")[0]
hit = mlp_proba[42]["test"][sh_idx] >= mlp_proba[42]["threshold"]
key4 = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets", "Fwd Packet Length Max", "Flow IAT Max"]
tr_sh = np.where(meta["train"].Label == "DoS Slowhttptest")[0]
pd.DataFrame({"train Slowhttptest median": pd.read_parquet(P / "raw_train.parquet").iloc[tr_sh][key4].median(),
              "test Slowhttptest DETECTED median": raw_test.iloc[sh_idx[hit]][key4].median(),
              "test Slowhttptest MISSED median": raw_test.iloc[sh_idx[~hit]][key4].median(),
              "BENIGN median": raw_test.iloc[ben_rows][key4].median()})
""")

md("**Case 4: late-phase slow DoS and the threshold-transfer problem.**
* **Validation could not see this class.** After session de-overlap, validation contains only **49** Slowhttptest flows, and HGB scores them at a median of 0.01. The max-F1 threshold was therefore chosen with almost no information about this class.
* **The model ranks it as attack, but the threshold cuts it.** Test contains 1,090 Slowhttptest flows. Both models rank them high (median score MLP 0.988, HGB 0.993), but *just below* the locked thresholds (0.994 / 0.995). **73 % of them score between 0.5 and the threshold.**
* **Missed flows are textbook Slowhttptest, not a feature shift.** Their medians equal train exactly: 63 s, 7 forward packets, 0 back, 0 bytes. Detected ones are a different sub-type that carries payload (535 bytes) and gets replies. The missed shape coincides with benign idle connections (Case 2, shape 2), so both models hedge at 0.98–0.99 instead of 1.0.
* **Why the threshold fails.** Validation has a base rate of only 1.7 % attacks. Max-F1 then favours a very conservative threshold at the edge of the polarised score distribution, where small shifts in score (Case 4), in features (numerical-fragility check) or in the attack mix move many flows across it.
* **What would work better.** The threshold-transfer table shows that an **FPR-budget rule** (max recall at ≤ 0.1 % FPR on validation) transfers much better: test recall **0.93 (HGB) / 0.91 (MLP)** instead of 0.75 / 0.77, at a test FPR of 0.10–0.11 %. That means ≈300 alarms on 284 k benign flows instead of 18–26. For an IDS, this trade-off should be set explicitly by the analyst's alarm budget.")

md(r"""
## Summary of Part D
**Main test table (mean ± std over seeds 42 / 1024 / 2026; thresholds locked on validation).**

| | LogReg | HGB | MLP |
|---|---|---|---|
| **PR-AUC** | 0.6134 | **0.9885 ± 0.0003** | 0.9774 ± 0.0039 |
| Precision | 0.6022 | 0.9968 ± 0.0003 | 0.9948 ± 0.0010 |
| Recall | 0.6617 | 0.7704 ± 0.0136 | 0.7644 ± 0.0089 |
| Macro F1 / Weighted F1 | 0.810 / 0.981 | 0.933 / 0.994 | 0.931 / 0.994 |
| FPR | 1.14 % | 0.01 % | 0.01 % |
| Train time | 46.8 s (CPU) | 9.1 ± 0.2 s (CPU) | 71 ± 12 s (GPU) |
| Inference (ms / 1k flows) | 0.034 (CPU) | 1.23 (CPU) | 0.42 (GPU) · 4.16 (CPU) |
| Trainable parameters | 64 | — (85 trees) | 560,769 |

**Conclusions**
1. **Accuracy.** HGB ranks best (PR-AUC 0.9885). The MLP is close (0.977) but its seed std is ≈13× larger. The single-seed Part C result (0.982) was its best seed. At the locked thresholds both detect ≈77 % of attacks with ≈0.01 % FPR. LogReg is far behind: the boundary is strongly non-linear.
2. **Graceful degradation depends on the kind of shift.**
   * **Smooth perturbations favour the MLP.**
     * *Gaussian noise:* at σ = 0.1, PR-AUC is MLP 0.971 vs HGB 0.803 vs LogReg 0.088.
     * *Traffic-speed change:* for every k ≠ 1 in [0.1, 4] the MLP has the higher PR-AUC (0.90–0.98 vs HGB 0.82–0.95); both are ≈0.81 at k = 10.
     * *Floating-point rounding of the inputs:* HGB changes 610 attack scores (up to Δ = 0.90; recall 0.755 → 0.672), while the MLP changes 0. Tree splits are hard cuts placed at bin edges that coincide with observed data values (many features are zero-inflated), so tiny perturbations can move a flow into another bin. The MLP's function is smooth.
   * **A genuinely new attack scenario (DDoS, never seen in training) favours the trees for ranking:** PR-AUC HGB 0.980 vs MLP 0.928 vs LogReg 0.902.
     * HGB still gives DDoS fairly high scores (median 0.90), consistent with its similarity to the DoS flows seen in training.
     * The MLP extrapolates *confidently to benign* (median 0.03).
     * At the locked thresholds, however, almost nothing is detected (HGB 1.4 %, MLP 16 %), and LogReg, with its lower threshold, detects 65 %. An FPR-budget threshold lifts HGB to 65 % DDoS recall.
3. **Errors (D.3).**
   * Bot is not learnable from single flows without fingerprints (benign-dominated region, conflicting vectors).
   * False alarms are benign micro-bursts and idle connections that are physically identical to probes and slow DoS.
   * The models disagree mainly on out-of-range flows: constant (tree) vs linear (MLP) extrapolation.
   * The largest single loss of recall comes from the **validation-calibrated max-F1 threshold**, not from the models: an FPR-budget rule would recover +13–18 pp test recall.
4. **Practical recommendation.** Use HGB as the primary detector: best ranking, cheapest training, robust to unseen DoS families. Run it with an **FPR-budget operating point**, and use the MLP as a second opinion that is more robust to noisy or rescaled measurements (and fast on GPU). Add host/time-window features for beaconing attacks such as Bot.
""")

build(C, Path(__file__).resolve().parents[1] / "notebooks" / "04_benchmark_shift_errors.ipynb")
print("ok")
