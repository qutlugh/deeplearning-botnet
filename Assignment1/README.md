# DLC Assignment 1 — Leakage-free intrusion detection on CIC-IDS2017

Deep Learning in Cybersecurity (Astana IT University, 2026–2027).
Binary flow classification (BENIGN vs attack) on CIC-IDS2017: a PyTorch MLP benchmarked against Logistic Regression and a gradient-boosted tree ensemble, using leakage-free splits.

The step-by-step plan is in [PLAN.md](PLAN.md).

## Status

| Part | Notebook | Status |
|---|---|---|
| A — EDA, leakage audit, split | `notebooks/01_eda_leakage_split.ipynb` | done |
| B — Classical baselines | `notebooks/02_classical_baselines.ipynb` | done |
| C — PyTorch MLP | `notebooks/03_mlp_training.ipynb` | done |
| D — Multi-seed, shift, errors | `notebooks/04_benchmark_shift_errors.ipynb` | done |

## Key Part A results
- 2,830,743 flows after removing 288,602 empty padding rows. Classes: 80.3 % BENIGN and 14 attack types (Heartbleed has 11 flows).
- Split: group-aware (1-minute groups) and chronological inside every attack scenario. **0 overlap** of time groups and sessions across train/val/test. Final shares are 69.0 / 15.3 / 15.7 %.
- Leakage vectors found and removed:
  - identifiers and ports;
  - attacker TCP-stack fingerprints (`Init_Win_bytes_*`);
  - multi-record TCP sessions (DoS Hulk, Heartbleed);
  - 28 % duplicate feature vectors (nearly all PortScan flows).
- The **DDoS** scenario is held out completely as an unseen-attack regime-shift slice.
- 63 flow features are kept. Every drop and keep decision is listed in `results/tables/A_feature_decisions.csv`.

## Key Part B / C results (test set, single run, thresholds locked on validation)
| Model | Selected on val | Test PR-AUC | Precision | Recall | FPR | Train s | ms / 1k flows |
|---|---|---|---|---|---|---|---|
| Logistic Regression | C = 10, balanced | 0.613 | 0.602 | 0.662 | 1.14 % | 46.8 | 0.035 |
| HistGradientBoosting | lr 0.2, 127 leaves, 85 trees, balanced | 0.988 | 0.997 | 0.755 | 0.006 % | 9.5 | 1.36 |
| PyTorch residual MLP | lr 3e-3, wd 1e-3, dropout 0.2, cosine, BCE(pos_weight), 560,769 params | 0.982 | 0.996 | 0.775 | 0.009 % | 98.6 (GPU) | 0.42 GPU / 4.81 CPU |

No model detects Bot once the port and TCP-window fingerprints are removed. The validation max-F1 thresholds (HGB 0.995, MLP 0.994) transfer poorly to the later minutes covered by test. In the MLP ablations over 3 seeds, all variants fall within noise (0.990–0.992 val PR-AUC); cosine annealing halves the seed variance. Multi-seed test statistics are in Part D.

## Final benchmark (Part D, test set, mean ± std over seeds 42 / 1024 / 2026)
| | LogReg | HGB | MLP |
|---|---|---|---|
| **PR-AUC** | 0.6134 | **0.9885 ± 0.0003** | 0.9774 ± 0.0039 |
| Precision | 0.6022 | 0.9968 ± 0.0003 | 0.9948 ± 0.0010 |
| Recall | 0.6617 | 0.7704 ± 0.0136 | 0.7644 ± 0.0089 |
| Macro F1 / Weighted F1 | 0.810 / 0.981 | 0.933 / 0.994 | 0.931 / 0.994 |
| FPR | 1.14 % | 0.01 % | 0.01 % |
| Train time | 46.8 s (CPU) | 9.1 s (CPU) | 71 s (GPU) |
| Inference, ms / 1k flows | 0.034 (CPU) | 1.23 (CPU) | 0.42 (GPU) · 4.16 (CPU) |
| Trainable params | 64 | — (85 trees) | 560,769 |

**Regime shift:**
- **Unseen DDoS** (PR-AUC): HGB 0.980 > MLP 0.928 > LogReg 0.902. At the locked thresholds, recall is only 1.4 % (HGB) and 16 % (MLP).
- **Gaussian noise σ = 0.1:** MLP 0.971 vs HGB 0.803.
- **Traffic slowed 10×:** MLP 0.92 vs HGB 0.82.
- **Float rounding alone** changes 610 HGB attack scores, and none of the MLP's.

**Errors:**
- Bot is not detectable per flow without fingerprints.
- False alarms are benign micro-bursts and idle connections.
- The models disagree on out-of-range flows: constant extrapolation in trees vs linear extrapolation in the MLP.
- An FPR-budget threshold (≤ 0.1 % on validation) would raise test recall to 0.93 (HGB) / 0.91 (MLP).

## Reproduce
```powershell
# Python 3.12 environment (kept outside OneDrive)
uv venv $HOME\.venvs\dlc-a1 --python 3.12
$env:VIRTUAL_ENV="$HOME\.venvs\dlc-a1"
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
& $HOME\.venvs\dlc-a1\Scripts\python.exe -m ipykernel install --user --name dlc-a1
```
1. Download `GeneratedLabelledFlows.zip` (folder `CSVs`) from https://www.unb.ca/cic/datasets/ids-2017.html. Put the 8 daily CSV files into `data/raw/`.
2. Run the notebooks in order with the `dlc-a1` kernel. Notebook 01 writes the shared splits and the preprocessor to `data/processed/`.
3. Notebooks are generated from `tools/build_nb*.py`. To rebuild one: `python tools/build_nb01.py`.

## Hardware
AMD Ryzen 7 7435HS (8C/16T), 23.7 GB RAM, NVIDIA RTX 4060 Laptop GPU (8 GB), Windows 11. Python 3.12.16, PyTorch 2.11 (CUDA 12.8), scikit-learn 1.10, pandas 3.1. The full dataset fits in memory, so no subsampling of the dataset is needed.

## Layout
```
src/        config, loading/cleaning (data.py), splitting (split.py), features & preprocessing (features.py),
            metrics & threshold selection (metrics.py), timing (timing.py), MLP (models.py, train_mlp.py)
notebooks/  one notebook per assignment part
tools/      notebook builders
results/    figures/ and tables/ produced by the notebooks
data/       raw/ CSVs and processed/ splits (not versioned)
```

## References
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018. Dataset: Canadian Institute for Cybersecurity, University of New Brunswick.
- scikit-learn, PyTorch, pandas, NumPy, matplotlib, seaborn: standard library documentation.

## Generative AI disclosure
<!-- Fill in before submission: which tools, for what, what you verified yourself. -->
Claude (Anthropic) was used as a coding assistant to scaffold the project structure, write the data-loading, splitting and preprocessing code, and draft the notebook text. All numbers in the notebooks come from executed code. The author(s) reviewed the split logic, the leakage findings and the feature decisions, and is (are) able to explain them in the defence.

## Team
<!-- names / student IDs and who did what -->
