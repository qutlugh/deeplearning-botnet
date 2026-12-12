# Assignment 1 — Leakage-free intrusion detection on CIC-IDS2017

**Course:** DLC — Deep Learning in Cybersecurity, Astana IT University, 2026–2027
**Weight:** 25 points (1st attestation) · submission via Moodle + individual oral defence in English
**Task:** binary flow classification (BENIGN vs attack) on CIC-IDS2017. A PyTorch MLP is benchmarked against Logistic Regression and a gradient-boosted tree ensemble on identical, leakage-free splits.

The full assignment text is in [Assignment1_DLC.pdf](Assignment1_DLC.pdf). The step-by-step work plan (in Russian) is in [PLAN.md](PLAN.md).

---

## 1. What the assignment requires, and where it is done

| Part | Requirement (from the assignment) | Where / how it is satisfied | Status |
|---|---|---|---|
| **A** (7 pts) | Dataset shape, class counts, **exact** NaN / ±Inf / constant / near-constant / duplicate counts | `01_eda_leakage_split.ipynb` §A.1–A.3 | ✅ |
| | Drop identifiers (Flow ID, IPs, ports, timestamps); audit remaining features for target/session leakage; document **every** dropped/retained feature | §A.4–A.5, `results/tables/A_feature_decisions.csv` (all 87 columns: 63 kept, 23 dropped, 1 target — each with a reason) | ✅ |
| | 70 / 15 / 15 split **without random row shuffling** (chronological / group-aware) | §A.6: 1-minute groups, chronological inside every attack scenario | ✅ |
| | **Prove zero overlap** of session/group keys; report class-distribution shift (rare classes) | §A.7: `assert` on time groups and sessions = 0; `A_split_class_distribution.csv`, PSI table | ✅ |
| | Scalers and imputers fit **only on train** | §A.8: `inf→NaN → signed log1p → median imputer → RobustScaler`, fit on train | ✅ |
| **B** (5 pts) | Logistic Regression, `C` tuned on validation, imbalance handling | `02_classical_baselines.ipynb`: `C` ∈ {10⁻³…10²}, `class_weight='balanced'` | ✅ |
| | Tree ensemble with validation-tuned depth / leaf size / learning rate | HistGradientBoosting: lr × depth × min_leaf grid, number of trees tuned on validation | ✅ |
| | Train time (s) and inference latency (ms / 1,000 flows) on identical hardware | `B_timing.csv` (median of 5 runs) | ✅ |
| **C** (7 pts) | Custom `nn.Module`, ≥ 2 hidden layers, GELU/ReLU, BatchNorm/LayerNorm, Dropout + a **justified** architectural choice | `src/models.py`, `03_mlp_training.ipynb`: residual pre-norm blocks + cosine LR, justified by a 3-seed ablation | ✅ |
| | AdamW with `lr` and `weight_decay` tuned on validation; class-weighted and/or focal loss | 3 × 3 lr × wd grid + dropout; `BCEWithLogitsLoss(pos_weight=7.84)`; focal loss compared | ✅ |
| | Early stopping on validation PR-AUC with checkpoint restoration; learning curves | `src/train_mlp.py` (patience 6, best state restored); `C_learning_curves.png` | ✅ |
| | No blind 0.5 cutoff: sweep thresholds on validation, lock for test | max-F1 threshold on validation, locked; `C_threshold_sweep.png` | ✅ |
| **D** (6 pts) | MLP on ≥ 3 seeds (42, 1024, 2026), mean ± std on test next to both baselines: PR-AUC, Precision, Recall, Macro/Weighted F1, FPR, train time, ms / 1k flows, parameter count | `04_benchmark_shift_errors.ipynb` §D.1, `D_main_table.csv` | ✅ |
| | Regime-shift check: how gracefully MLP vs tree / linear models degrade | §D.2: unseen attack scenario (DDoS) + traffic-speed and noise perturbations | ✅ |
| | Confusion matrices + **≥ 3 concrete error cases** explained via feature geometry, decision boundaries, class imbalance | §D.3: 4 cases (missed Bot, benign false alarms, MLP vs HGB disagreement, slow DoS vs threshold) | ✅ |
| General | Full dataset or documented subset; state compute constraints | Full dataset used, no subsampling; hardware listed below | ✅ |
| | Python 3.10+, PyTorch, scikit-learn, pandas, NumPy, matplotlib/seaborn, Jupyter, Git | Python 3.12, see `requirements.txt`; one commit per part | ✅ |
| | Cite reused code/data; disclose Generative AI use | References and disclosure sections below | ⚠️ disclosure to be finalised by the author |

**Primary metric:** PR-AUC (average precision) on the attack class. **Threshold rule** for every model: maximise F1 on validation (ties → highest threshold), then lock it for test and all shift slices.

---

## 2. Part A — Data engineering, leakage audit, split

**Dataset.** 8 daily CSVs (`GeneratedLabelledFlows`), 3,119,345 rows × 87 columns.
- 288,602 fully empty padding rows were removed (all in Thursday-WebAttacks), leaving **2,830,743 flows**.
- Label bytes `\x96` were normalised.
- Timestamps use a 12-hour clock without AM/PM; they were repaired (hour < 8 → +12 h).

**Classes.**
- 80.3 % BENIGN; 14 attack types (BENIGN : attack = 4.1 : 1).
- The largest attack classes are DoS Hulk 231,073, PortScan 158,930 and DDoS 128,027.
- The rarest are Infiltration 36, Web Attack SQL Injection 21 and Heartbleed 11.

**Exact audit counts.**

| Check | Result |
|---|---|
| NaN | 1,358 (`Flow Bytes/s`) |
| +Inf | 1,509 (`Flow Bytes/s`) + 2,867 (`Flow Packets/s`) → 2,867 rows affected; −Inf: 0 |
| Constant columns | 8 (all bulk-rate columns, `Bwd PSH/URG Flags`) |
| Near-constant (≥ 99.9 % one value) | 4 (`CWE`, `Fwd URG`, `RST`, `ECE` flag counts) |
| Identical column pairs | 12 (e.g. `Fwd Header Length.1`, `Subflow Fwd Packets`) |
| Exact duplicate rows (all columns) | 203 |
| Duplicate feature vectors | 786,647 (28 %; 157,005 of the 158,930 PortScan flows) |
| Feature vectors with conflicting labels | 1,117 vectors carried by 256,855 rows |
| Physically impossible negative values | e.g. `Flow Duration` 115 rows, `Flow IAT Min` 2,891 rows |

**Leakage vectors found and removed.**
1. **Identifiers:** Flow ID, source/destination IP and port, timestamp, day, source file. The destination port alone adds +0.003 validation PR-AUC.
2. **Attacker TCP-stack fingerprints:** `Init_Win_bytes_forward/backward` add +0.005 validation PR-AUC. They identify the attacking *machine*, not the behaviour.
3. **Multi-record TCP sessions.** The same Flow ID chain continues across records; DoS Hulk keep-alive connections produce ~16 records each. Sessions are defined as Flow ID chains with ≤ 1 min gap; a session crossing a split boundary is kept only in the earliest split.
4. **Duplicates:** deduplicated within each split, and vectors already seen in train are removed from validation/test.

**Kept:** 63 behavioural flow features. Every decision is in `A_feature_decisions.csv`.

**Split.**
- Rows are grouped into 1-minute groups.
- Every attack scenario is a chronological segment: episodes are bridged within 30 min, and each segment is cut into its first ≈ 70 / 15 / 15 % in time.
- **DDoS is held out entirely** (124,756 flows) as an unseen-attack shift slice.

| | Train | Validation | Test |
|---|---|---|---|
| Rows | 1,279,636 (69.0 %) | 282,924 (15.3 %) | 291,052 (15.7 %) |
| Attack rate | 11.32 % | 1.67 % | 2.54 % |
| Overlap of time groups / sessions with other splits | **0 / 0** (asserted) | **0 / 0** | **0 / 0** |

**Class shift across splits.**
- DoS Hulk is 9.5 % of train but only 148 / 302 flows in validation / test: its long sessions are almost all removed as cross-split leakage.
- Heartbleed (5 flows after dedup) exists only in train.
- Slowhttptest has 49 flows in validation vs 1,090 in test.
- PSI finds 0 features with major shift between train and validation/test, but 46 for the DDoS slice.

**Preprocessing (fit on train only).** ±Inf → NaN → signed `log1p` → median imputer → `RobustScaler`.

Figures: `A_class_counts.png`, `A_split_timeline.png`, `A_split_class_shift.png`, `A_burst_check.png`, `A_correlation.png`, `A_feature_distributions.png`, `A_timestamp_repair.png`.

---

## 3. Part B — Classical baselines

| Model | Tuned on validation | Val PR-AUC | Test PR-AUC | Precision | Recall | FPR | Threshold | Train s | ms / 1k flows |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression (L2, lbfgs, balanced) | `C` ∈ {0.001 … 100} → **C = 10** | 0.631 | 0.613 | 0.602 | 0.662 | 1.14 % | 0.735 | 46.8 | 0.035 |
| HistGradientBoosting (balanced) | lr {0.05, 0.1, 0.2} × depth {6, None/127 leaves} × min_leaf {20, 200}; trees chosen per iteration on validation → **lr 0.2, 127 leaves, min_leaf 20, 85 trees** | 0.995 | 0.988 | 0.997 | 0.755 | 0.006 % | 0.995 | 9.5 | 1.36 |

- HGB's internal early stopping was switched off, because it holds out a *random* subset of train rows and would re-introduce row mixing. The number of trees is tuned with `staged_predict_proba` on validation instead.
- Timing is on the same CPU (16 threads): median of 5 inference runs after a warm-up.
- The linear model cannot separate the classes well. Validation PR-AUC is 0.63, compared with 0.97 on train, so the boundary is strongly non-linear.

Figures: `B_logreg_C.png`, `B_hgb_staged.png`, `B_threshold_sweep.png`, `B_model_inspection.png`.

---

## 4. Part C — PyTorch MLP

**Architecture** (`src/models.py`, 560,769 trainable parameters):

```
Linear(63→256) → LayerNorm → GELU → Dropout
2 × ResidualBlock:  x + Dropout( Linear(512→256) · GELU · Linear(256→512) · LayerNorm(x) )
LayerNorm → Linear(256→64) [bottleneck] → GELU → Dropout → Linear(64→1)  (logit)
```

**Justified choice: residual pre-norm blocks + cosine-annealed LR.**
- The skip path lets the network learn corrections on top of an identity mapping, so the deeper model trains as easily as a shallow one.
- Cosine annealing halves the seed-to-seed variance (std 0.0010 vs 0.0019 with a constant LR).

**Training.**
- AdamW, batch 2,048, up to 30 epochs.
- `BCEWithLogitsLoss(pos_weight = n_benign / n_attack = 7.84)`.
- Early stopping on **validation PR-AUC** (patience 6, min Δ 1e-4); the best state dict is restored.
- **Tuning on validation:**
  - lr ∈ {3e-4, 1e-3, 3e-3} × weight_decay ∈ {1e-5, 1e-4, 1e-3}, then dropout ∈ {0.1, 0.2, 0.3}.
  - Result: **lr 3e-3, wd 1e-3, dropout 0.2**.

**Ablation (3 seeds each, validation PR-AUC mean ± std):**

| Variant | Val PR-AUC |
|---|---|
| **residual + cosine + BCE(pos_weight)** (selected) | 0.9911 ± 0.0010 |
| focal loss (α 0.75, γ 2) | 0.9899 ± 0.0006 |
| plain MLP, no residual (166,529 params) | 0.9905 ± 0.0009 |
| constant LR, no cosine | 0.9908 ± 0.0019 |
| unweighted BCE (no imbalance handling, not eligible) | 0.9919 ± 0.0002 |

- All variants lie within noise. Unweighted BCE is excluded because the assignment requires imbalance-aware loss.

**Final run (seed 42):**
- Training: 28 of 30 epochs (best epoch 28), validation PR-AUC 0.9922.
- Locked threshold 0.994.
- **Test:** PR-AUC 0.982, precision 0.996, recall 0.775, FPR 0.009 %.
- **Cost:** 98.6 s to train on GPU; inference 0.42 ms / 1k flows on GPU, 4.81 on CPU.

**Learning curves.** Validation loss is lowest around epoch 9, while validation PR-AUC keeps improving until epoch 28. Weighted loss and ranking quality are different objectives, which is why early stopping uses PR-AUC.

Figures: `C_learning_curves.png`, `C_ablation_curves.png`, `C_threshold_sweep.png`.

---

## 5. Part D — Multi-seed benchmark, regime shift, error analysis

### 5.1 Main table (test set, mean ± std over seeds 42 / 1024 / 2026, thresholds locked on validation)

| | LogReg | HGB | MLP |
|---|---|---|---|
| **PR-AUC** (primary) | 0.6134 | **0.9885 ± 0.0003** | 0.9774 ± 0.0039 |
| Precision | 0.6022 | 0.9968 ± 0.0003 | 0.9948 ± 0.0010 |
| Recall | 0.6617 | 0.7704 ± 0.0136 | 0.7644 ± 0.0089 |
| Macro F1 | 0.8102 | 0.9330 ± 0.0044 | 0.9307 ± 0.0030 |
| Weighted F1 | 0.9807 | 0.9937 ± 0.0004 | 0.9935 ± 0.0003 |
| FPR @ validation threshold | 1.14 % | 0.01 % | 0.01 % |
| Train time (s) | 46.8 (CPU) | 9.1 ± 0.2 (CPU) | 71 ± 12 (GPU) |
| Inference (ms / 1k flows) | 0.034 (CPU) | 1.23 (CPU) | 0.42 (GPU) · 4.16 (CPU) |
| Trainable parameters | 64 | — (85 trees) | 560,769 |

- LogReg is deterministic (std 0).
- HGB varies slightly with the seed: with > 200 k rows, its bin edges are computed from a random subsample.
- The MLP's seed std is ≈ 13× larger than HGB's; the single-seed Part C result (0.982) was its best seed.
- **Per-class detection at the locked thresholds (MLP / HGB):** Bot 0 / 0 %; Slowhttptest 25 / 37 %; PortScan 42 / 60 %; slowloris 87 / 54 %; Web Brute Force 99 / 99 %.

### 5.2 Regime-shift stress test

| Shift | LogReg | HGB | MLP (mean of 3 seeds) |
|---|---|---|---|
| **Unseen attack scenario: DDoS** + test benign — PR-AUC | 0.902 | **0.980** | 0.928 |
| DDoS recall @ locked threshold | **65 %** | 1.4 % | 16 % |
| DDoS recall @ "≤ 0.1 % val FPR" threshold | 51 % | **65 %** | 25 % |
| Traffic slowed 10× (time ×10, rates ÷10) — PR-AUC | 0.608 | 0.815 | **0.920** |
| Traffic sped up 10× — PR-AUC | 0.468 | **0.815** | 0.804 |
| Gaussian noise σ = 0.1 (train-IQR units) — PR-AUC | 0.088 | 0.803 | **0.971** |
| Gaussian noise σ = 0.2 — PR-AUC | 0.045 | 0.520 | **0.891** |

Conclusions:
- **Smooth perturbations: the MLP degrades most gracefully.**
  - It stays robust under noise and under speed changes from 0.1× to 4×.
  - HGB is numerically fragile. Re-deriving the test features from float32 values changes them by ≤ 2·10⁻⁶, yet this moves 610 HGB attack scores (recall 0.755 → 0.672) and **0** MLP scores. Tree splits are hard cuts placed at observed data values.
- **A genuinely new attack family:** HGB ranks DDoS best, while the MLP confidently extrapolates DDoS towards benign (median score 0.03).
- **Threshold transfer:** the conservative max-F1 thresholds (0.994–0.995) catch almost none of the DDoS flows, so how gracefully a model degrades depends on the operating point as much as on the model.

Figures: `D_ddos_scores.png`, `D_shift_speed.png`, `D_pr_curves.png`.

### 5.3 Error analysis (confusion matrices in `D_confusion.png`)

1. **Rare attack missed as BENIGN: Bot (317 / 317 missed by all models).**
   - Test Bot flows are empty connection checks: 3 + 3 packets, 0 forward payload, ≈ 1 s.
   - Train Bot flows carried C&C payload (median 207 / 134 bytes).
   - In feature space they sit in a dense benign region: 66 % of their train neighbours are BENIGN, and Bot also appears among the conflicting-label vectors.
   - A calibrated model cannot score them above ≈ 0.5. They were only "easy" through the port-8080 / TCP-window fingerprints removed in Part A.
   - **Fix:** host- or time-window aggregates (beaconing periodicity).
2. **Benign flows causing false alarms (HGB 18, MLP 26, LogReg 3,234).**
   - The false positives are rare benign shapes in sparse, attack-labelled regions: only 27 % of their neighbours are benign (vs 99.9 % for a typical benign flow), and they lie 4× further from train data.
   - **Micro-bursts:** 3 packets in < 1 ms, i.e. 3,500–6,300 packets/s, which look like scan or flood probes.
   - **Long silent connections:** 5–59 s with zero payload, physically identical to slow DoS.
   - The class weight (7.8×) pushes the boundary further into these regions.
3. **MLP vs trees disagree (707 flows, ≈ 96 % of them real attacks).**
   - Disagreements have 6× more out-of-training-range features.
   - **Example:** PortScan flows with an extreme `Flow Bytes/s` score HGB 0.9996 vs MLP 0.000.
     - A tree extrapolates constantly: the out-of-range value falls into the last bin.
     - A GELU network extrapolates linearly: one extreme coordinate dominates the logit.
   - The MLP wins on slowloris (smooth coverage of "long, low-payload" flows: recall 0.91 vs 0.54).
   - HGB wins on Slowhttptest and PortScan (narrow axis-aligned regions).
4. **Late-phase slow DoS vs the locked threshold.**
   - Validation contains only 49 Slowhttptest flows, so the threshold was chosen almost blind for this class.
   - On test, 73 % of the 1,090 flows score in [0.5, threshold).
   - The missed flows are textbook Slowhttptest (63 s, 7 packets, 0 bytes) and overlap benign idle connections.
   - An **FPR-budget threshold** (max recall at ≤ 0.1 % validation FPR) would raise test recall from 0.75 / 0.77 to **0.93 (HGB) / 0.91 (MLP)**, at a test FPR of 0.10–0.11 %.

### 5.4 Overall conclusion
- HGB is the strongest and cheapest primary detector.
- The MLP is a close second with clear advantages on noisy or rescaled measurements and fast GPU inference.
- The largest remaining loss comes from the validation-calibrated max-F1 operating point, not from the models.
- Per-flow features cannot capture beaconing attacks such as Bot.

---

## 6. Reproduce

```powershell
# Python 3.12 environment (kept outside OneDrive)
uv venv $HOME\.venvs\dlc-a1 --python 3.12
$env:VIRTUAL_ENV="$HOME\.venvs\dlc-a1"
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
& $HOME\.venvs\dlc-a1\Scripts\python.exe -m ipykernel install --user --name dlc-a1
```
1. Download `GeneratedLabelledFlows.zip` (folder `CSVs`) from https://www.unb.ca/cic/datasets/ids-2017.html. Put the 8 daily CSV files into `Assignment1/data/raw/`.
2. Run the notebooks in `Assignment1/notebooks/` in order (01 → 04) with the `dlc-a1` kernel. Notebook 01 writes the shared splits and the preprocessor to `data/processed/`; notebooks 02 and 03 save the models that notebook 04 reuses.
3. The notebooks are generated from `tools/build_nb*.py`. To rebuild one, run `python tools/build_nb01.py`.

Seeds are fixed (`src/config.py`: 42, 1024, 2026).

## 7. Hardware and constraints
AMD Ryzen 7 7435HS (8C/16T), 23.7 GB RAM, NVIDIA RTX 4060 Laptop GPU (8 GB), Windows 11. Software: Python 3.12.16, PyTorch 2.11 (CUDA 12.8), scikit-learn 1.10, pandas 3.1, NumPy 2.5. The full dataset fits in memory, so **no subsampling** was needed. All timings were measured on this machine; repeated runs vary by about ±15 %.

## 8. Layout
```
Assignment1/
├── Assignment1_DLC.pdf   assignment text
├── PLAN.md               step-by-step plan and status (Russian)
├── requirements.txt
├── src/                  config, data loading/cleaning (data.py), splitting (split.py),
│                         features & preprocessing (features.py), metrics & thresholds (metrics.py),
│                         timing (timing.py), MLP (models.py, train_mlp.py)
├── notebooks/            01_eda_leakage_split · 02_classical_baselines · 03_mlp_training · 04_benchmark_shift_errors
├── tools/                notebook builders (build_nb01–04.py)
├── results/figures/      all plots (A_*, B_*, C_*, D_*)
├── results/tables/       all result tables (CSV / JSON)
└── data/                 raw/ CSVs and processed/ splits — not versioned
```

## 9. References
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018. Dataset: Canadian Institute for Cybersecurity, University of New Brunswick.
- T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. *Focal Loss for Dense Object Detection.* ICCV 2017 (focal loss variant).
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016 (residual connections).
- I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization* (AdamW), ICLR 2019; *SGDR: Stochastic Gradient Descent with Warm Restarts* (cosine annealing), ICLR 2017.
- scikit-learn, PyTorch, pandas, NumPy, matplotlib, seaborn: official documentation.

## 10. Generative AI disclosure
<!-- Fill in before submission: which tools, for what, what you verified yourself. -->
Claude (Anthropic) was used as a coding assistant to scaffold the project structure, write the data-loading, splitting and preprocessing code, and draft the notebook text. All numbers in the notebooks come from executed code. The author(s) reviewed the split logic, the leakage findings and the feature decisions, and is (are) able to explain them in the defence.

## 11. Team
<!-- names / student IDs and who did what -->
