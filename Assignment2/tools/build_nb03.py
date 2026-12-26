"""Builds notebooks/03_redteam.ipynb."""
from pathlib import Path

from nb import build

CELLS = [
("md", """
# 03 · Red team: URLs that fool the CNN (Task 3)

All domains are made up. The URLs are only strings: they were never opened or resolved.

**How the list was made.** An AI assistant drafted 18 candidate URLs, the CNN scored them, and 10 URLs that fooled it were kept in `redteam_urls.csv`.
So "10 of 10 fooled" is the result of a selection, not a success rate. The other 8 candidates are shown in section 3.2."""),
("code", """
import sys
sys.path.insert(0, "..")
from urllib.parse import urlsplit
import pandas as pd
from src.config import ROOT, TABLES
sys.path.insert(0, str(ROOT))
from predict import score_urls          # loads models/url_cnn.pt and the validation threshold
# show long URLs in full
pd.set_option("display.max_colwidth", 90)

# score the URLs with the CNN and compare each alert with the intent
def score_table(df):
    score, threshold = score_urls(df.url.tolist())
    out = df.assign(score=score.round(4), alert=(score >= threshold).astype(int))
    out["fooled"] = (out.alert == 1) != (out.intent == "phishing")   # the alert disagrees with the intent
    return out, threshold"""),
("md", "## 3.1 The ten red-team URLs"),
("code", """
# the ten selected URLs at the validation threshold
redteam, threshold = score_table(pd.read_csv(ROOT / "redteam_urls.csv"))
redteam.to_csv(TABLES / "T3_redteam_scored.csv", index=False)
print(f"validation threshold: {threshold:.4f}   fooled: {redteam.fooled.sum()} of {len(redteam)}")
redteam"""),
("md", "## 3.2 The candidates that were not selected"),
("code", """
# the eight candidates that were drafted but not selected
others = pd.DataFrame([
    ("https://www.kaspi-login-verify.com", "phishing", "shortcut format"),
    ("http://kaspi-login-verify.com/", "phishing", "same domain without the shortcut"),
    ("https://www.microsoft.com.signin-helpdesk.net", "phishing", "brand in subdomain"),
    ("https://www.paypa1-billing.com", "phishing", "look-alike characters"),
    ("https://www.campus-portal-help.com/login/verify/session/update", "phishing", "long path"),
    ("https://www.brookfield-library.org", "legitimate", "shortcut format"),
    ("https://www.mapleton-bakery.com/menu", "legitimate", "ordinary path"),
    ("https://www.Riverton-College.edu", "legitimate", "capital letters"),
], columns=["url", "intent", "technique"])
others, _ = score_table(others)
print(f"fooled: {others.fooled.sum()} of {len(others)}")
others"""),
("md", """
## 3.3 Is it the technique or the format?

We keep the host names of the ten URLs and change only the format: evasions become `http://host/`, false alarms become `https://www.host`."""),
("code", """
# take only the host name from each URL
host = redteam.url.map(lambda u: urlsplit(u).hostname.removeprefix("www."))
# write the same host in the format of the other class and score again
flipped = redteam[["url", "intent", "technique"]].copy()
flipped["url"] = [f"http://{h}/" if i == "phishing" else f"https://www.{h}" for h, i in zip(host, redteam.intent)]
flipped, _ = score_table(flipped)
flipped.insert(1, "original score", redteam.score)
flipped.to_csv(TABLES / "T3_format_flip.csv", index=False)
print(f"fooled after changing only the format: {flipped.fooled.sum()} of {len(flipped)}")
flipped"""),
("md", """
## Answers

**Weakness and fix.** The CNN checks how the URL is written, not whether it is phishing: when we change only the format and keep the host name, all ten decisions flip.
A brand name in the subdomain or look-alike characters do not raise the score, because the format `https://www.domain` outweighs them.
Fix: collect legitimate URLs with paths, with `http` and without `www.`, and train on normalised URLs, so that the format no longer predicts the class.

**Could a real attacker control these features?** Yes, all of them. The attacker chooses the domain name, creates a `www` subdomain, gets a free TLS certificate for `https://`
and can serve the fake login page at the root of the site, without a path. None of this needs access to the model."""),
]

if __name__ == "__main__":
    build(CELLS, Path(__file__).resolve().parents[1] / "notebooks" / "03_redteam.ipynb")
