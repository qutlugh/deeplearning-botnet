# Assignment 2 — Operation Night Shift

Two deep learning detectors for a SOC: a character-level CNN for phishing URLs and an LSTM/GRU for anomalous HDFS log sequences.
Assignment text: [Assignment2_DLC.pdf](Assignment2_DLC.pdf). Work plan and log (in Russian): [PLAN.md](PLAN.md).

## Datasets

Not included. Put these four files in `data/raw/`:

| File | Source |
|---|---|
| `PhiUSIIL_Phishing_URL_Dataset.csv` | [UCI, PhiUSIIL Phishing URL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) |
| `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv` | [Zenodo, Loghub](https://zenodo.org/records/8196385): `HDFS_v1.zip`, folder `preprocessed` |

## Run order

1. `pip install -r requirements.txt`
2. Run the notebooks in order: `01_urls_baseline`, `02_char_cnn`, `03_redteam`, `04_hdfs_rnn`, `05_handover`.

Labels everywhere: 1 = phishing / anomaly, 0 = legitimate / normal. Seed: 42.

## Results
