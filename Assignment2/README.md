# Assignment 2 — Operation Night Shift

Two deep learning detectors for a SOC: a character-level CNN for phishing URLs and an LSTM/GRU for anomalous HDFS log sequences.
The assignment text (`Assignment2_DLC.pdf`) and the work log (`PLAN.md`, in Russian) are in the Git repository.

## Datasets

Not included. Put these four files in `data/raw/`:

| File | Source |
|---|---|
| `PhiUSIIL_Phishing_URL_Dataset.csv` | [UCI, PhiUSIIL Phishing URL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) |
| `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` | [Zenodo, Loghub](https://zenodo.org/records/8196385): `HDFS_v1.zip`, folder `preprocessed` |

## Run order

1. `pip install -r requirements.txt`
2. Run the notebooks in order: `01_urls_baseline`, `02_char_cnn`, `03_redteam`, `04_hdfs_rnn`, `05_handover`.

Notebooks 01, 02 and 04 write the models to `models/`; notebooks 03 and 05 and `predict.py` read them. With the saved models, `predict.py` works without the datasets.
Each notebook took about 1.5 minutes or less on an RTX 4060 Laptop GPU; the CPU also works but is slower.

Labels everywhere: 1 = phishing / anomaly, 0 = legitimate / normal. Seed: 42.

## Files

| Path | Content |
|---|---|
| `src/` | data loading, splits, models, training, metrics |
| `notebooks/` | the five executed notebooks |
| `models/` | CNN and GRU checkpoints (`.pt`, with vocabulary, length and threshold), both baselines (`.joblib`). In the Moodle archive only, not in Git |
| `results/` | tables, figures, `predict.py` outputs |
| `redteam_urls.csv` | the red-team URLs |
| `report/` | the report as `.docx` (editable) and `.pdf`. In the archive, the PDF is at the top level |
| `tools/` | scripts that build the notebooks, screenshots, report and archive, in Git only. **Rebuilding a notebook or the report overwrites manual edits** |

## Results

### Task 1 — data, split, baseline (`01_urls_baseline`)

235,795 URLs, 42.8 % phishing, 220,086 domains. Split by domain: 165,452 / 35,380 / 34,963 rows, 0 shared domains
(about 200 per split pair are still shared if `www.` is ignored).

**Shortcut:** 100 % of legitimate URLs start with `https://www.` and have nothing after the domain; only 2.4 % of phishing URLs start that way.
This rule alone gives F1 = 0.988 with no false alarms.

| Baseline on validation (TF-IDF 3–5, C = 10) | PR-AUC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|
| Raw URL | 0.9992 | 0.9971 | 0.9993 | 0.9949 | 0.05 % |
| Normalised URL (format check) | 0.9457 | 0.8711 | 0.9369 | 0.8140 | 4.08 % |

### Task 2 — character-level CNN (`02_char_cnn`)

Embedding(73, 32) → Conv1d(128 filters, kernel 5) → ReLU → global max pooling → dropout 0.3 → Linear. 23,073 parameters, L = 75, best epoch 5.

| Test split (scored once) | PR-AUC | F1 | Precision | Recall | FPR | FP | FN |
|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.9995 | 0.9978 | 0.9992 | 0.9964 | 0.06 % | 12 | 53 |
| Char CNN | 0.9993 | 0.9982 | 0.9995 | 0.9969 | 0.03 % | 7 | 46 |

All 46 missed phishing URLs have the format `https://www.domain`, the format of the legitimate class. In that format the CNN finds 45 % of phishing (38 of 84);
in every other format it finds 100 %.

### Task 3 — red team (`03_redteam`)

Ten URLs (5 evasions, 5 false alarms) fool the CNN. They were drafted with an AI assistant and selected from 18 candidates by the CNN score, so this is not a success rate.
**When only the format changes** (`https://www.host` ↔ `http://host/` and similar) **and the host name stays the same, all ten decisions flip.** The CNN reads the format, not the intent.

### Task 4 — GRU for HDFS logs (`04_hdfs_rnn`)

150,000 blocks, 2.93 % anomalies, median length 19, 29 event types. Test: 21,642 blocks with a sequence seen in train, 858 unseen.
Embedding(31, 16) → GRU(64) → Linear. 16,305 parameters, L = 41, best epoch 10 of 10 (validation PR-AUC was still rising).

| Test split (scored once) | Blocks | PR-AUC | F1 | FPR | FP | FN |
|---|---|---|---|---|---|---|
| Event counts + LogReg | all | 0.9512 | 0.9791 | 0.12 % | 26 | 2 |
| GRU | all | 0.9994 | 0.9855 | 0.03 % | 7 | 12 |
| Event counts + LogReg | unseen | 0.8911 | 0.9402 | 2.75 % | 19 | 2 |
| GRU | unseen | 0.9959 | 0.9636 | 0.58 % | 4 | 8 |

**Order test:** shuffling the events inside each test sequence lowers the GRU's PR-AUC from 0.9994 to 0.0625, so the GRU depends on order.
3 of the 12 missed anomalies are longer than L = 41: the GRU never sees their end.

### Task 5 — forecast (`05_handover`)

| Expected on new data from the same source | PR-AUC | Alerts per 10,000 | False alarms per 10,000 legitimate / normal |
|---|---|---|---|
| URLs (42 % phishing) | 0.999 | 4,230 | 3.5 |
| Log blocks (2.9 % anomalies) | 0.99–1.00 | 290 | 3.2 |

The URL forecast holds only for legitimate URLs written as `https://www.domain`. All six ordinary legitimate links with a path, `http`, a trailing slash or no `www.` that we tried were flagged.

## Scoring new data

```
python predict.py input.csv output.csv
```

The input needs a column `url` or `events` (`E5 E22 E5` or `[E5,E22,E5]`). The output adds `score` (0 to 1) and `alert` (0 or 1). Runs on the CPU.
On the full test splits it reproduces the notebooks' true and false positives exactly.
