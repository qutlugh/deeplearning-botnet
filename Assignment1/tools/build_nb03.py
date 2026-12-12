"""Builds notebooks/03_mlp_training.ipynb (Part C)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nb import build

C = []
md = lambda s: C.append(("md", s))
code = lambda s: C.append(("code", s))

md(r"""
# Part C — PyTorch MLP: Design, Imbalance Handling & Calibration

Same splits and preprocessing as Parts A/B (`data/processed/X_*.npy`). Code: `src/models.py` (architecture, focal loss) and `src/train_mlp.py` (training loop).

| Requirement | Implementation |
|---|---|
| custom `nn.Module`, ≥ 2 hidden layers | `FlowMLP`: input projection 63→256, 2 residual blocks (256→512→256 each), bottleneck 256→64, output 64→1 |
| non-linear activations | GELU |
| normalisation | LayerNorm (pre-norm inside the residual blocks) |
| dropout | after every hidden layer, tuned |
| **explicit architectural choice** | **residual (skip) connections + bottleneck head**, trained with a **cosine-annealing LR schedule**; justified by an ablation below |
| optimizer | AdamW (`lr` and `weight_decay` tuned on validation) |
| imbalance | `BCEWithLogitsLoss(pos_weight = n_benign / n_attack ≈ 7.84)` computed on train; compared with focal loss |
| early stopping | on **validation PR-AUC**, patience 6 epochs, best checkpoint restored |
| threshold | same rule as the baselines (max F1 on validation), locked before test |

**Why LayerNorm and not BatchNorm?** Attacks make up ≈11 % of train, so a 2,048-row batch has a fluctuating number of attack rows, and BatchNorm's batch statistics would depend on that mix. LayerNorm normalises each flow on its own, so training and inference behave identically.
""")

code(r"""
import sys, os, json, time, copy
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, torch
from dataclasses import replace
from src import config as CFG, metrics as M, timing as T
from src.models import FlowMLP, count_params
from src.train_mlp import TrainConfig, train, predict_proba, build_model, device

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
sns.set_theme(style="whitegrid")
def savefig(name): plt.savefig(CFG.FIGURES / f"{name}.png", dpi=130, bbox_inches="tight")

P = CFG.DATA_PROCESSED
X = {s: np.load(P / f"X_{s}.npy") for s in ["train", "val", "test", "shift"]}
meta = {s: pd.read_parquet(P / f"meta_{s}.parquet") for s in ["train", "val", "test", "shift"]}
y = {s: meta[s].y.to_numpy() for s in meta}
print("torch", torch.__version__, "| device:", device(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print({s: X[s].shape for s in X})
""")

md("## C.1 Architecture")

code(r"""
base = TrainConfig(max_epochs=30, patience=6, seed=CFG.DEFAULT_SEED)
m0 = build_model(X["train"].shape[1], base)
print(m0)
print(f"trainable parameters: {count_params(m0):,}")
print(f"plain (no residual) variant: {count_params(build_model(X['train'].shape[1], replace(base, residual=False))):,}")
""")

md(r"""
## C.2 Hyper-parameter search on validation
Stage 1 tunes `lr × weight_decay` (3 × 3) with the base architecture (dropout 0.2, BCE with `pos_weight`). Stage 2 tunes dropout at the best (lr, wd). Every run uses seed 42, AdamW, a cosine LR over at most 30 epochs, and early stopping on validation PR-AUC. **Selection metric: best validation PR-AUC.**
""")

code(r"""
runs = []
def run(cfg, tag):
    model, hist, info = train(X["train"], y["train"], X["val"], y["val"], cfg)
    runs.append({"tag": tag, "lr": cfg.lr, "weight_decay": cfg.weight_decay, "dropout": cfg.dropout, "loss": cfg.loss,
                 "residual": cfg.residual, "best val PR-AUC": info["best_val_pr_auc"], "best epoch": info["best_epoch"],
                 "epochs run": info["epochs_run"], "train s": info["train_s"], "params": info["params"]})
    return model, hist, info

results = {}
for lr in [3e-4, 1e-3, 3e-3]:
    for wd in [1e-5, 1e-4, 1e-3]:
        cfg = replace(base, lr=lr, weight_decay=wd)
        results[(lr, wd)] = run(cfg, "stage1 lr×wd")
        print(f"lr={lr:g} wd={wd:g} -> val PR-AUC {results[(lr, wd)][2]['best_val_pr_auc']:.4f} (epoch {results[(lr, wd)][2]['best_epoch']})")
stage1 = pd.DataFrame(runs)
best_lr, best_wd = stage1.loc[stage1["best val PR-AUC"].idxmax(), ["lr", "weight_decay"]]
print("best lr / wd:", best_lr, best_wd)
stage1.pivot(index="lr", columns="weight_decay", values="best val PR-AUC").round(4)
""")

code(r"""
for d in [0.1, 0.3]:
    cfg = replace(base, lr=best_lr, weight_decay=best_wd, dropout=d)
    results[("dropout", d)] = run(cfg, "stage2 dropout")
grid = pd.DataFrame(runs); grid.to_csv(CFG.TABLES / "C_mlp_grid.csv", index=False)
best_dropout = float(grid.loc[grid["best val PR-AUC"].idxmax(), "dropout"])
print("best dropout:", best_dropout)
grid.round(4)
""")

md(r"""
### Ablations at the selected hyper-parameters (3 seeds each)
In the grid above, all configurations land within ≈0.003 val PR-AUC of each other. That is about the size of the run-to-run noise, so a single-seed comparison cannot justify a design choice. Every ablation variant is therefore trained with **3 seeds (42, 1024, 2026)** and compared by **mean ± std** of validation PR-AUC.
1. **Loss:** `BCEWithLogitsLoss(pos_weight)` vs **focal loss** (α = 0.75, γ = 2) vs plain unweighted BCE (no imbalance handling).
2. **Architecture:** residual blocks (2 × 256→512→256 with skip) vs a plain MLP with the same number of hidden layers and width (2 × 256→256, no skip, 3.4× fewer parameters).
3. **Schedule:** cosine annealing vs constant LR.

The final variant is the one with the best **mean** validation PR-AUC. Its seed-42 model is the Part C model. Part D re-trains the final variant over the seeds for the test-set table.
""")

code(r"""
best_cfg = replace(base, lr=best_lr, weight_decay=best_wd, dropout=best_dropout)
VARIANTS = {
    "residual + cosine + BCE(pos_weight)": best_cfg,
    "focal loss (alpha .75, gamma 2)": replace(best_cfg, loss="focal"),
    "unweighted BCE (no imbalance handling)": replace(best_cfg, loss="bce_plain"),
    "plain MLP (no residual)": replace(best_cfg, residual=False),
    "constant LR (no cosine)": replace(best_cfg, scheduler="none"),
}
abl, abl_rows = {}, []
for name, cfg in VARIANTS.items():
    for seed in CFG.SEEDS:
        model_, hist_, info_ = run(replace(cfg, seed=seed), "ablation")
        abl_rows.append({"variant": name, "seed": seed, "best val PR-AUC": info_["best_val_pr_auc"],
                         "best epoch": info_["best_epoch"], "train s": info_["train_s"], "params": info_["params"]})
        if seed == CFG.DEFAULT_SEED:
            abl[name] = (model_, hist_, info_)
        else:
            del model_
    print(name, [round(r["best val PR-AUC"], 4) for r in abl_rows if r["variant"] == name])
abl_runs = pd.DataFrame(abl_rows); abl_runs.to_csv(CFG.TABLES / "C_mlp_ablation_runs.csv", index=False)
abl_tab = abl_runs.groupby("variant", sort=False).agg(**{
    "val PR-AUC mean": ("best val PR-AUC", "mean"), "val PR-AUC std": ("best val PR-AUC", "std"),
    "best epoch mean": ("best epoch", "mean"), "train s mean": ("train s", "mean"), "params": ("params", "first")}).reset_index()
abl_tab.to_csv(CFG.TABLES / "C_mlp_ablation.csv", index=False); abl_tab.round(4)
""")

md(r"""
## Final model and learning curves
**Selection rule.** The final variant is the best mean validation PR-AUC **among the variants that meet the design requirements**, i.e. that use an imbalance-aware loss (`pos_weight` or focal). The unweighted-BCE run is a *reference* that measures what the imbalance handling contributes. It is reported, but it is not eligible.
""")

code(r"""
eligible = abl_tab[~abl_tab.variant.str.startswith("unweighted")]
final_key = eligible.loc[eligible["val PR-AUC mean"].idxmax(), "variant"]
model, hist, info = abl[final_key]
print("final model:", final_key); print({k: v for k, v in info.items() if k != "config"})
H = pd.DataFrame(hist); H.to_csv(CFG.TABLES / "C_learning_curve.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(H.epoch, H.train_loss, marker=".", label="train (weighted)"); ax[0].plot(H.epoch, H.val_loss, marker=".", label="val (weighted)")
ax[0].set_title("loss"); ax[0].legend()
ax[1].plot(H.epoch, H.val_pr_auc, marker=".", c="C2"); ax[1].set_title("validation PR-AUC")
ax[2].plot(H.epoch, H.lr, marker=".", c="C4"); ax[2].set_title("learning rate")
for a in ax: a.axvline(info["best_epoch"], ls="--", c="grey"); a.set_xlabel("epoch")
plt.tight_layout(); savefig("C_learning_curves"); plt.show()
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, (_, h, inf) in abl.items():
    h = pd.DataFrame(h); ax.plot(h.epoch, h.val_pr_auc, marker=".", label=f"{k} (best {inf['best_val_pr_auc']:.4f})")
ax.set_xlabel("epoch"); ax.set_ylabel("val PR-AUC"); ax.set_title("Ablations (seed 42): validation PR-AUC per epoch"); ax.legend(fontsize=7)
plt.tight_layout(); savefig("C_ablation_curves"); plt.show()
""")

md(r"""
## C.3 Operating threshold (validation only)
The same rule as for the baselines: sweep thresholds on validation, take max F1, lock the threshold. FPR-budget alternatives and the naive 0.5 are shown for comparison.
""")

code(r"""
proba = {s: predict_proba(model, X[s]) for s in ["train", "val", "test", "shift"]}
thr, _ = M.select_threshold(y["val"], proba["val"])
op = M.operating_points(y["val"], proba["val"]); op.to_csv(CFG.TABLES / "C_operating_points_val.csv", index=False)
print(f"locked MLP threshold: {thr:.4f}")
sw = M.threshold_sweep(y["val"], proba["val"])
fig, ax = plt.subplots(figsize=(7, 4))
for col in ["precision", "recall", "f1"]: ax.plot(sw.threshold, sw[col], label=col)
ax.plot(sw.threshold, sw.fpr * 10, ls=":", label="FPR × 10"); ax.axvline(thr, c="k", ls="--"); ax.text(thr, .03, f" t={thr:.3f}")
ax.set_ylim(0, 1.02); ax.set_xlabel("threshold"); ax.set_title("MLP threshold sweep on validation"); ax.legend(fontsize=8)
plt.tight_layout(); savefig("C_threshold_sweep"); plt.show()
op.round(4)
""")

md("## Timing (same procedure as Part B)")

code(r"""
torch.set_num_threads(os.cpu_count())
rows = []
gpu_inf = T.inference_ms_per_1k(lambda Z: predict_proba(model, Z), X["test"])
rows.append({"model": "MLP", "device": f"GPU ({torch.cuda.get_device_name(0)})", "train time s": round(info["train_s"], 1),
             "inference ms / 1k flows (median)": round(gpu_inf["ms_per_1k_median"], 4)})
cpu_model = copy.deepcopy(model).cpu()
cpu_inf = T.inference_ms_per_1k(lambda Z: predict_proba(cpu_model, Z, dev=torch.device("cpu")), X["test"])
rows.append({"model": "MLP", "device": f"CPU ({os.cpu_count()} threads)", "train time s": "—",
             "inference ms / 1k flows (median)": round(cpu_inf["ms_per_1k_median"], 4)})
timing = pd.DataFrame(rows); timing["params"] = info["params"]; timing.to_csv(CFG.TABLES / "C_timing.csv", index=False); timing
""")

md("## Locked evaluation on validation and test")

code(r"""
res = pd.DataFrame([{**M.evaluate(y[s], proba[s], thr), "split": s} for s in ["val", "test"]]).set_index("split")
res = res[M.METRIC_ORDER + ["tp", "fp", "fn", "tn"]]; res.to_csv(CFG.TABLES / "C_results.csv"); display(res.round(4))
rec = M.per_class_recall(meta["test"].Label, y["test"], proba["test"], thr).rename("MLP detected share").to_frame()
rec.insert(0, "test support", meta["test"].Label.value_counts()); rec = rec.sort_values("test support", ascending=False)
rec.to_csv(CFG.TABLES / "C_per_class_detection_test.csv"); rec.round(4)
""")

code(r"""
out = CFG.DATA_PROCESSED / "preds"; out.mkdir(exist_ok=True)
for s in proba: np.save(out / f"MLP_{s}.npy", proba[s].astype(np.float32))
torch.save(model.state_dict(), CFG.CHECKPOINTS / "mlp_seed42.pt")
sel = {"variant": final_key, "threshold": thr, **{k: v for k, v in info.items()}}
json.dump(sel, open(CFG.TABLES / "C_selected_model.json", "w"), indent=1, default=str)
{k: sel[k] for k in ["variant", "threshold", "best_epoch", "best_val_pr_auc", "params", "train_s"]}
""")

md(r"""
## Summary of Part C
| | Final MLP (seed 42) |
|---|---|
| architecture | 63 → 256 → 2 × residual block (256→512→256) → 64 → 1, LayerNorm, GELU, dropout 0.2, **560,769 parameters** |
| training | AdamW lr 3e-3, weight decay 1e-3, cosine LR over 30 epochs, `BCEWithLogitsLoss(pos_weight = 7.84)`, batch 2048 |
| early stopping | best val PR-AUC at epoch 28 of 30 (checkpoint restored) |
| val PR-AUC / test PR-AUC | 0.9922 / **0.9819** |
| locked threshold (val max F1) | 0.994: val recall 0.957 → test recall 0.775, test precision 0.996, test FPR 0.009 % |
| train time | 98.6 s (GPU) |
| inference | 0.42 ms / 1k flows on GPU · 4.81 ms / 1k flows on CPU |

**Findings**
1. **The MLP design is not the bottleneck.** Every configuration in the grid and every ablation lands between 0.989 and 0.993 val PR-AUC. In the 3-seed ablations, the differences between variants (≤ 0.002) are of the same size as the seed-to-seed std (0.0002–0.0019). The remaining errors come from the data (Bot, late-phase DoS; see Part D), not from the network.
2. **Imbalance handling.** Unweighted BCE matches the weighted loss on PR-AUC (0.9919 ± 0.0002 vs 0.9911 ± 0.0010). This is expected for two reasons. PR-AUC only depends on the *ranking* of scores, and to first order `pos_weight = w` shifts the optimal logit by log w (a prior correction): it changes calibration and therefore the threshold, not the ranking. Also, after de-duplication the train split is only moderately imbalanced (11 % attacks). Focal loss is slightly worse (0.9899 ± 0.0006) and peaks earlier (≈10 epochs). Following the requirements, the final model uses the class-weighted loss. The unweighted run is reported only as a reference.
3. **Residual connections** give +0.0006 mean val PR-AUC over a plain MLP of equal depth and width, which is less than one std. This is not a significant gain, and the plain network has 3.4× fewer parameters. Residual blocks are kept as the justified architectural choice for *optimisation stability* (pre-norm skip paths), not for a measured accuracy gain, and this is stated openly.
4. **Cosine annealing** is the choice with a measurable benefit: the same mean as constant LR (0.9911 vs 0.9908) with **half the seed variance** (std 0.0010 vs 0.0019). The learning curve shows why. At high LR, val PR-AUC jumps around (dips at epochs 4 and 15); as the LR decays, it settles and reaches its best value at epoch 28.
5. **Learning curves.** Val loss bottoms out around epoch 9 and then drifts up slightly, while val PR-AUC keeps improving until epoch 28. The network grows more confident (worse calibrated) on a few hard flows while still ranking better. Early stopping on **PR-AUC**, the metric that matters for detection, avoids stopping at the loss minimum.
6. **Threshold transfer.** As with HGB, the max-F1 threshold sits at the edge of a polarised score distribution (0.994). Recall falls from 0.957 (val) to 0.775 (test), mainly on DoS Slowhttptest (26 % detected), PortScan (42 %) and Bot (0 %). The MLP detects late-phase DoS Hulk better than HGB (80 % vs 77 %). On validation, an FPR ≤ 0.1 % operating point (t = 0.67) would trade 10× more alarms for +0.4 pp recall. Part D measures how each rule transfers to test.
7. **Versus the baselines** (test PR-AUC): LogReg 0.613 « MLP 0.982 < HGB 0.988. The MLP is ≈3× faster than HGB at inference on GPU, but ≈3.5× slower on CPU.
""")

build(C, Path(__file__).resolve().parents[1] / "notebooks" / "03_mlp_training.ipynb")
print("ok")
