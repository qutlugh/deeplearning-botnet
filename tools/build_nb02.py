"""Builds notebooks/02_classical_baselines.ipynb (Part B)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nb import build

C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

md(r"""
# Part B — Classical Baselines & Hyper-parameter Tuning

Both baselines use **exactly the same splits and preprocessing** produced in notebook 01:
`data/processed/X_{train,val,test}.npy`, which went through signed log1p → median imputer → RobustScaler, all fit on train only.

| Model | Tuned on validation | Imbalance handling |
|---|---|---|
| Logistic Regression | `C` (inverse L2 strength) | `class_weight='balanced'` + validation threshold |
| HistGradientBoostingClassifier | `learning_rate`, `max_depth`, `min_samples_leaf`, number of boosting iterations | `class_weight='balanced'` + validation threshold |

Protocol (identical for the MLP in Part C):
1. Select hyper-parameters by **validation PR-AUC** (`average_precision_score`), the primary metric under heavy imbalance.
2. Select the operating threshold on **validation** with one fixed rule, *max F1* (`src/metrics.py`), then lock it.
3. Touch **test** only once, with the locked model and threshold.
4. Time training (s) and inference (ms per 1,000 flows) on the same hardware with the same procedure (`src/timing.py`).
""")

code(r"""
import sys, os, json, time, platform
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from src import config as CFG, metrics as M, timing as T

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
sns.set_theme(style="whitegrid")
CFG.set_seed(CFG.DEFAULT_SEED)
def savefig(name): plt.savefig(CFG.FIGURES / f"{name}.png", dpi=130, bbox_inches="tight")

P = CFG.DATA_PROCESSED
FEATURES = json.load(open(P / "features.json"))["features"]
X = {s: np.load(P / f"X_{s}.npy") for s in ["train", "val", "test", "shift"]}
meta = {s: pd.read_parquet(P / f"meta_{s}.parquet") for s in ["train", "val", "test", "shift"]}
y = {s: meta[s].y.to_numpy() for s in meta}
N_THREADS = os.cpu_count()
print("sklearn", sklearn.__version__, "| CPU threads:", N_THREADS, "|", platform.processor())
pd.DataFrame({s: {"rows": len(y[s]), "attacks": int(y[s].sum()), "attack rate %": round(100 * y[s].mean(), 2)} for s in ["train", "val", "test"]}).T
""")

md(r"""
## B.1 Logistic Regression
L2-regularised logistic regression (`lbfgs`), `class_weight='balanced'` (every attack flow weighted by n_benign/n_attack ≈ 7.8 in train). The grid covers `C` over five orders of magnitude, and convergence is checked through `n_iter_`.
""")

code(r"""
C_GRID = [1e-3, 1e-2, 1e-1, 1, 10, 100]
lr_rows, lr_models = [], {}
for c in C_GRID:
    # sklearn >= 1.10 deprecates `C` in favour of `alpha = 1/C` (identical model); we tune and report C
    m = LogisticRegression(alpha=1 / c, class_weight="balanced", solver="lbfgs", max_iter=5000, tol=1e-4)
    m, fit_s = T.timed(m.fit, X["train"], y["train"])
    p_val = m.predict_proba(X["val"])[:, 1]
    p_tr = m.predict_proba(X["train"])[:, 1]
    lr_rows.append({"C": c, "train PR-AUC": M.pr_auc(y["train"], p_tr), "val PR-AUC": M.pr_auc(y["val"], p_val),
                    "n_iter": int(m.n_iter_[0]), "converged": int(m.n_iter_[0]) < 5000, "fit s": fit_s})
    lr_models[c] = m
lr_grid = pd.DataFrame(lr_rows); lr_grid.to_csv(CFG.TABLES / "B_logreg_grid.csv", index=False)
lr_grid.round(4)
""")

code(r"""
best_C = lr_grid.loc[lr_grid["val PR-AUC"].idxmax(), "C"]
lr = lr_models[best_C]; lr_fit_s = float(lr_grid.loc[lr_grid.C == best_C, "fit s"].iloc[0])
print(f"selected C = {best_C:g}  (val PR-AUC {lr_grid['val PR-AUC'].max():.4f})")
ax = lr_grid.plot(x="C", y=["train PR-AUC", "val PR-AUC"], logx=True, marker="o", figsize=(6, 3.5))
ax.axvline(best_C, ls="--", c="grey"); ax.set_title("Logistic Regression: PR-AUC vs C"); plt.tight_layout(); savefig("B_logreg_C"); plt.show()
""")

md(r"""
## B.2 Tree ensemble — HistGradientBoostingClassifier
Gradient-boosted trees on histogram-binned features (256 bins), with `class_weight='balanced'` and internal early stopping **off**. Sklearn's built-in early stopping would hold out a *random* subset of train rows, which re-introduces the row-level mixing the split was built to avoid. Instead, every configuration is trained for a fixed maximum number of iterations. `staged_predict_proba` then scores **every boosting iteration on the validation set**, so the number of trees is tuned on validation like any other hyper-parameter.
""")

code(r"""
import itertools
GRID = {"learning_rate": [0.05, 0.1, 0.2], "max_depth": [6, None], "min_samples_leaf": [20, 200]}
MAX_ITER = {0.05: 400, 0.1: 300, 0.2: 200}
hgb_rows, curves = [], {}
for lr_, depth, leaf in itertools.product(*GRID.values()):
    m = HistGradientBoostingClassifier(learning_rate=lr_, max_depth=depth, max_leaf_nodes=None if depth else 127,
                                       min_samples_leaf=leaf, l2_regularization=1.0, max_iter=MAX_ITER[lr_],
                                       class_weight="balanced", early_stopping=False, random_state=CFG.DEFAULT_SEED)
    m, fit_s = T.timed(m.fit, X["train"], y["train"])
    staged = np.array([M.pr_auc(y["val"], pp[:, 1]) for i, pp in enumerate(m.staged_predict_proba(X["val"])) if (i + 1) % 5 == 0])
    iters = np.arange(5, 5 * len(staged) + 1, 5)
    key = f"lr={lr_}, depth={depth}, leaf={leaf}"
    curves[key] = (iters, staged)
    hgb_rows.append({"learning_rate": lr_, "max_depth": "None (127 leaves)" if depth is None else depth, "min_samples_leaf": leaf,
                     "best n_iter": int(iters[staged.argmax()]), "val PR-AUC @best": staged.max(),
                     "val PR-AUC @max_iter": staged[-1], "fit s (max_iter)": fit_s})
hgb_grid = pd.DataFrame(hgb_rows).sort_values("val PR-AUC @best", ascending=False)
hgb_grid.to_csv(CFG.TABLES / "B_hgb_grid.csv", index=False)
hgb_grid.round(4)
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 4))
for key, (it, sc) in curves.items():
    ax.plot(it, sc, lw=1.2, label=key)
ax.set_ylim(max(0.95, min(min(s) for _, s in curves.values())), 1.0)
ax.set_xlabel("boosting iterations"); ax.set_ylabel("val PR-AUC"); ax.set_title("HGB: validation PR-AUC per boosting iteration")
ax.legend(fontsize=7, ncol=2); plt.tight_layout(); savefig("B_hgb_staged"); plt.show()
""")

code(r"""
b = hgb_grid.iloc[0]
best_hgb = dict(learning_rate=float(b.learning_rate), max_depth=None if isinstance(b.max_depth, str) else int(b.max_depth),
                min_samples_leaf=int(b.min_samples_leaf), max_iter=int(b["best n_iter"]))
print("selected:", best_hgb)
# final model = refit with the selected number of iterations (clean training-time measurement)
hgb = HistGradientBoostingClassifier(**best_hgb, max_leaf_nodes=None if best_hgb["max_depth"] else 127, l2_regularization=1.0,
                                     class_weight="balanced", early_stopping=False, random_state=CFG.DEFAULT_SEED)
hgb, hgb_fit_s = T.timed(hgb.fit, X["train"], y["train"])
print(f"refit in {hgb_fit_s:.1f}s, val PR-AUC {M.pr_auc(y['val'], hgb.predict_proba(X['val'])[:, 1]):.4f}")
""")

md(r"""
## B.3 Validation-calibrated operating thresholds
For each model the threshold is swept on **validation** and the max-F1 point is locked. For context, the table also shows the best recall under FPR budgets of 0.1 % and 1 %, plus the naive 0.5 cut-off. `class_weight='balanced'` shifts the predicted probabilities upwards, so 0.5 is *not* a neutral choice: at 0.5 the balanced models raise far too many alarms.
""")

code(r"""
models = {"LogReg": lr, "HGB": hgb}
proba = {name: {s: m.predict_proba(X[s])[:, 1] for s in ["train", "val", "test", "shift"]} for name, m in models.items()}
thr, op_tabs = {}, []
for name in models:
    thr[name], _ = M.select_threshold(y["val"], proba[name]["val"])
    op = M.operating_points(y["val"], proba[name]["val"]); op.insert(0, "model", name); op_tabs.append(op)
op_tab = pd.concat(op_tabs); op_tab.to_csv(CFG.TABLES / "B_operating_points_val.csv", index=False)
print("locked thresholds:", {k: round(v, 4) for k, v in thr.items()})
op_tab.round(4)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, name in zip(axes, models):
    sw = M.threshold_sweep(y["val"], proba[name]["val"])
    for col in ["precision", "recall", "f1"]: ax.plot(sw.threshold, sw[col], label=col)
    ax.plot(sw.threshold, sw.fpr * 10, label="FPR × 10", ls=":")
    ax.axvline(thr[name], c="k", ls="--", lw=1); ax.text(thr[name], 0.02, f" t={thr[name]:.3f}", fontsize=8)
    ax.set_title(f"{name}: threshold sweep on validation"); ax.set_xlabel("threshold"); ax.set_ylim(0, 1.02)
axes[0].legend(fontsize=8); plt.tight_layout(); savefig("B_threshold_sweep"); plt.show()
""")

md(r"""
## B.4 Timing on identical hardware
* **Training time:** wall-clock time of `fit` for the selected configuration on the full train split (1.28 M flows × 63 features).
* **Inference latency:** `predict_proba` over the whole test split (≈291 k flows), with 1 warm-up run and the median of 5 runs, reported in **ms per 1,000 flows**.

All runs use the CPU with every available thread (sklearn/OpenMP default). The MLP in Part C is timed the same way, on CPU *and* on GPU.
""")

code(r"""
timing_rows = []
for name, m, fit_s in [("LogReg", lr, lr_fit_s), ("HGB", hgb, hgb_fit_s)]:
    inf = T.inference_ms_per_1k(lambda Z: m.predict_proba(Z), X["test"], repeats=5, warmup=1)
    timing_rows.append({"model": name, "train time s": round(fit_s, 2), "inference ms / 1k flows (median)": round(inf["ms_per_1k_median"], 4),
                        "min": round(inf["ms_per_1k_min"], 4), "max": round(inf["ms_per_1k_max"], 4), "device": f"CPU ({N_THREADS} threads)"})
timing = pd.DataFrame(timing_rows); timing.to_csv(CFG.TABLES / "B_timing.csv", index=False); timing
""")

md("## B.5 Locked evaluation on validation and test")

code(r"""
rows = []
for name in models:
    for s in ["val", "test"]:
        r = M.evaluate(y[s], proba[name][s], thr[name]); r.update(model=name, split=s); rows.append(r)
res = pd.DataFrame(rows).set_index(["model", "split"])[M.METRIC_ORDER + ["tp", "fp", "fn", "tn"]]
res.to_csv(CFG.TABLES / "B_results.csv"); res.round(4)
""")

code(r"""
rec = pd.DataFrame({name: M.per_class_recall(meta["test"].Label, y["test"], proba[name]["test"], thr[name]) for name in models})
rec.insert(0, "test support", meta["test"].Label.value_counts())
rec = rec.sort_values("test support", ascending=False)
rec.to_csv(CFG.TABLES / "B_per_class_detection_test.csv")
print("share of flows flagged as attack per original label (BENIGN row = false-alarm rate):")
rec.round(4)
""")

md("### Model inspection")

code(r"""
coef = pd.Series(lr.coef_[0], index=FEATURES).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
pd.concat([coef.head(10), coef.tail(10)]).plot.barh(ax=ax[0], color=["#4C72B0"] * 10 + ["#C44E52"] * 10)
ax[0].set_title(f"LogReg coefficients (C={best_C:g}); red = pushes towards ATTACK", fontsize=9)
rng = np.random.default_rng(CFG.DEFAULT_SEED)
idx = rng.choice(len(y["val"]), 60_000, replace=False)
pi = permutation_importance(hgb, X["val"][idx], y["val"][idx], scoring="average_precision", n_repeats=3, random_state=CFG.DEFAULT_SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values().tail(15)
imp.plot.barh(ax=ax[1], color="#55A868"); ax[1].set_title("HGB permutation importance (Δ val PR-AUC, 60k-row sample)", fontsize=9)
plt.tight_layout(); savefig("B_model_inspection"); plt.show()
pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False).to_csv(CFG.TABLES / "B_hgb_permutation_importance.csv")
""")

code(r"""
# export for Part D (scores on every split incl. the DDoS shift slice) + fitted models
out = CFG.DATA_PROCESSED / "preds"; out.mkdir(exist_ok=True)
for name in models:
    for s in ["train", "val", "test", "shift"]:
        np.save(out / f"{name}_{s}.npy", proba[name][s].astype(np.float32))
joblib.dump(lr, CFG.CHECKPOINTS / "logreg.joblib"); joblib.dump(hgb, CFG.CHECKPOINTS / "hgb.joblib")
summary = {"LogReg": {"C": best_C, "threshold": thr["LogReg"], "train_s": lr_fit_s},
           "HGB": {**{k: v for k, v in best_hgb.items()}, "threshold": thr["HGB"], "train_s": hgb_fit_s}}
json.dump(summary, open(CFG.TABLES / "B_selected_models.json", "w"), indent=1, default=str)
summary
""")

md(r"""
## Summary of Part B

| | LogReg (C = 10) | HGB (lr 0.2, unlimited depth / 127 leaves, min_leaf 20, 85 trees) |
|---|---|---|
| val PR-AUC | 0.631 | 0.995 |
| **test PR-AUC** | **0.613** | **0.988** |
| test Precision / Recall @ locked t | 0.602 / 0.662 | 0.997 / 0.755 |
| test FPR @ locked t | 1.14 % | 0.006 % |
| train time | 46.8 s | 9.5 s |
| inference | 0.035 ms / 1k flows | 1.36 ms / 1k flows |

**Findings**
1. **The linear model is not enough.** LogReg reaches 0.97 PR-AUC on *train* but only 0.63 on val: the attack/benign boundary in this feature space is strongly non-linear. Coefficients are large (±40) and have opposite signs on correlated features (e.g. `Flow IAT Mean` + vs `Flow Duration` −), which is the multicollinearity noted in Part A. L2 regularisation trades this off, and the curve flattens above C = 1. At 1 % FPR it still misses about a third of attacks (test recall 0.66).
2. **The tree ensemble is near-ceiling on threshold-free metrics** (test PR-AUC 0.988). Deeper trees (127 leaves) beat depth-6 trees in every pairing, and the number of trees matters. Validation PR-AUC peaks at 45–205 iterations depending on the learning rate and then slowly declines, i.e. boosting starts to overfit. This is why the number of iterations was tuned on validation.
3. **The validation threshold transfers poorly for HGB.** HGB scores are extremely polarised (the sweep is almost flat between 0.01 and 0.99), so the max-F1 rule picked t = 0.995 at the very edge of the distribution. On val that costs almost no recall (0.957). On test, recall drops to 0.755, because the later minutes of several scenarios produce flows the trees score *below* 0.995. The worst cases are DoS Slowhttptest (37 % detected), slowloris (54 %) and Bot (0 %). The threshold rule was fixed before test was seen and is **not** changed here. Its sensitivity is analysed in Part D.
4. **Bot is not detected by either model** (0 of 317 test flows; also 0 % on val). In Part A, Bot was the attack most tied to fingerprints: port 8080 (88 %) and a Windows TCP window of 8192 (86 %). Without those identifiers, Bot C&C flows look like ordinary small benign HTTP flows. This is a key case for the error analysis.
5. **Remaining fingerprint risk.** HGB's third most important feature is `min_seg_size_forward`, the minimum TCP header size, which also depends on the sender's TCP options and therefore partly on its OS. It was kept in Part A because it is not attacker-unique (benign hosts share the same values). Its large importance is a caveat worth mentioning in the defence.
6. **Cost.** LogReg is about 40× cheaper at inference. HGB trains faster than LogReg here, because lbfgs needs about 780 iterations on correlated features. Wall-clock times vary by roughly ±15 % between runs (a previous run gave 54.6 s / 12.1 s), and only their order of magnitude should be compared.
""")

build(C, Path(__file__).resolve().parents[1] / "notebooks" / "02_classical_baselines.ipynb")
print("ok")
