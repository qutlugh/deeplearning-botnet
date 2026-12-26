"""Builds notebooks/05_handover.ipynb."""
from pathlib import Path

from nb import build

CELLS = [
("md", """
# 05 · Handover: predict.py, forecast and CISO brief (Task 5)"""),
("code", """
import subprocess, sys
sys.path.insert(0, "..")
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
from src import logs, urls
from src.config import PREDICTIONS, ROOT, SEED, TABLES, set_seed
sys.path.insert(0, str(ROOT))
from predict import score_events, score_urls
set_seed()

# call predict.py as a user would and show what it prints
def run(*args):
    done = subprocess.run([sys.executable, "predict.py", *map(str, args)], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    print("$ python predict.py", *args)
    print(done.stdout or done.stderr)"""),
("md", "## 5.1 predict.py on the red-team URLs"),
("code", """
# score the ten red-team URLs
run("redteam_urls.csv", "results/predictions/redteam_urls_scored.csv")"""),
("md", "## 5.2 predict.py on 20 random blocks from the test split"),
("code", """
# the same sample and split as in notebook 04; keep only the test part
blocks = logs.add_split(logs.load_blocks())
blocks = blocks[blocks.split == "test"].reset_index(drop=True)
# 20 random blocks, written without their labels
sample = blocks.sample(20, random_state=SEED)
pd.DataFrame({"BlockId": sample.BlockId, "events": sample.events.map(" ".join)}).to_csv(PREDICTIONS / "hdfs_20_blocks.csv", index=False)
run("results/predictions/hdfs_20_blocks.csv", "results/predictions/hdfs_20_blocks_scored.csv")
# compare the alerts with the true labels, which predict.py did not see
scored = pd.read_csv(PREDICTIONS / "hdfs_20_blocks_scored.csv")
print("true anomalies in the sample:", int(sample.y.sum()), "  alerts:", int(scored.alert.sum()),
      "  alerts equal to the true labels:", int((scored.alert.to_numpy() == sample.y.to_numpy()).sum()), "of 20")"""),
("md", """
## 5.3 Forecast

Expected alerts per 10,000 inputs = 10,000 × (recall × p + FPR × (1 − p)), where p is the share of attacks. The ranges come from 300 bootstrap samples of the test split."""),
("code", """
# test URLs, the same split as in notebooks 01 and 02
pages = urls.add_split(urls.load_urls())
pages = pages[pages.split == "test"]
rng = np.random.default_rng(SEED)

# point estimates from the test split and 95 % ranges from the bootstrap
def forecast(y, score, threshold):
    alert = score >= threshold
    ap, per_10k = [], []
    # draw the test rows again with replacement and measure how much the numbers vary
    for _ in range(300):
        i = rng.integers(0, len(y), len(y))
        ap.append(average_precision_score(y[i], score[i]))
        per_10k.append(alert[i].mean() * 10_000)
    fpr = alert[y == 0].mean()
    return {"PR-AUC": average_precision_score(y, score), "PR-AUC low": np.quantile(ap, .025), "PR-AUC high": np.quantile(ap, .975),
            "share of attacks": y.mean(), "recall": alert[y == 1].mean(), "FPR": fpr,
            "alerts per 10,000": alert.mean() * 10_000, "low": np.quantile(per_10k, .025), "high": np.quantile(per_10k, .975),
            "false alarms per 10,000 legitimate": fpr * 10_000}

# one column per detector
result = pd.DataFrame({
    "URLs (CNN)": forecast(pages.y.to_numpy(), *score_urls(pages.URL.tolist())),
    "log blocks (GRU)": forecast(blocks.y.to_numpy(), *score_events(blocks.events.map(" ".join).tolist())),
})
result.to_csv(TABLES / "T5_forecast.csv")
result.round(4)"""),
("code", """
# The number of alerts depends on the share of attacks p
pd.DataFrame({name: {f"p = {p:.1%}": 10_000 * (r.recall * p + r.FPR * (1 - p)) for p in [0.001, 0.01, 0.0293, 0.10, 0.424]}
              for name, r in result.items()}).round(0).astype(int)"""),
("md", """
**URLs from unseen domains.** We expect PR-AUC of about 0.999 and about 4,230 alerts per 10,000 URLs *if the new URLs are collected like PhiUSIIL* (42 % phishing, legitimate URLs written as
`https://www.domain`). This is the test result, and the test domains were unseen too. If the legitimate URLs are ordinary links with paths or without `www.`, this forecast fails:
all six such links in notebook 03 were flagged. Then most inputs raise an alert, and PR-AUC falls towards the share of phishing in the data.

**New log blocks.** We expect PR-AUC between 0.99 and 1.00 (validation 0.997, test 0.999, unseen sequences 0.996) and about 290 alerts per 10,000 blocks at 2.9 % anomalies, of which about 3 are false.
If more sequences are new, we expect more false alarms: the FPR on unseen sequences is 0.58 % instead of 0.03 %.

The 20 random blocks contain no anomaly, so they show only that the tool stays silent on normal blocks. Detection is measured on the full test split."""),
("md", "## 5.4 CISO brief\n\n" + (Path(__file__).resolve().parents[1] / "report" / "ciso_brief.txt").read_text(encoding="utf-8")),
("md", """
## Answer

**Why could the detectors perform worse on real new traffic, even with a correct split?** The split removes shared domains, but train and test still come from the same collection. They share its habits:
the format of legitimate URLs, the 42 % share of phishing, the time period, and one Hadoop cluster with one software version. Real traffic differs in all of these. Phishing is much rarer, so the same FPR gives far lower precision.
Attackers adapt to the detector. A software update can add log events that the vocabulary does not know. A correct split measures performance on new samples from the same source, not on a new source."""),
]

if __name__ == "__main__":
    build(CELLS, Path(__file__).resolve().parents[1] / "notebooks" / "05_handover.ipynb")
