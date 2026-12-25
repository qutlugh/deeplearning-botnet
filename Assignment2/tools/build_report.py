"""Builds report/DLC_A2_<TeamName>_report.pdf. Team data: report/team.json. Tables are read from results/tables."""
import html
import json
import re
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT, TABLES = ROOT / "report", ROOT / "results" / "tables"
FIG, SHOT = (ROOT / "results" / "figures").as_uri(), (REPORT / "screenshots").as_uri()
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
team = json.loads((REPORT / "team.json").read_text(encoding="utf-8"))


def table(rows, header, caption):
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><caption>{caption}</caption><tr>{head}</tr>{body}</table>"


def metrics(name, r, columns):
    fmt = {"FPR": lambda v: f"{v:.2%}", "FP": lambda v: f"{int(v)}", "FN": lambda v: f"{int(v)}"}
    return [name] + [fmt.get(c, lambda v: f"{v:.4f}")(r[c]) for c in columns]


check = pd.read_csv(TABLES / "T1_format_check.csv", index_col=0)
t2 = pd.read_csv(TABLES / "T2_test_results.csv", index_col=0)
red = pd.read_csv(TABLES / "T3_redteam_scored.csv")
flip = pd.read_csv(TABLES / "T3_format_flip.csv")
t4 = pd.read_csv(TABLES / "T4_test_results.csv", index_col=[0, 1])
cols = ["PR-AUC", "F1", "Precision", "Recall", "FPR", "FP", "FN"]

tab1 = table([metrics("TF-IDF, raw URL (validation)", check.loc["raw URL"], cols[:5]) + ["", ""],
              metrics("TF-IDF, normalised URL (validation)", check.loc["normalised URL"], cols[:5]) + ["", ""],
              metrics("TF-IDF + LogReg (test)", t2.loc["TF-IDF + LogReg"], cols),
              metrics("Character CNN (test)", t2.loc["Char CNN"], cols)], ["Model"] + cols,
             "Table 1. URL detectors. The test split was scored once.")
tab2 = table([[f"<code>{html.escape(r.url)}</code>", r.intent, r.technique, f"{r.score:.4f}", "yes" if r.fooled else "no", f"{f.score:.4f}"]
              for r, f in zip(red.itertuples(), flip.itertuples())],
             ["URL", "Intent", "Technique", "Score", "Fooled", "Score after format change"],
             "Table 2. Red-team URLs at the validation threshold 0.1514. Last column: same host name, other format.")
tab3 = table([metrics(f"{m}, {s}", t4.loc[(m, s)], cols) for s in ["all blocks", "unseen sequences"] for m in ["Event counts + LogReg", "GRU"]],
             ["Model, test blocks"] + cols, "Table 3. Log detectors on the test split, scored once (22,500 blocks, 858 of them unseen).")

commits = subprocess.run(["git", "log", "--reverse", "--format=%h|%s", "--", "."], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.split("\n")
commit_table = table([[f"<code>{c.split('|')[0]}</code>", html.escape(c.split("|", 1)[1])] for c in commits if c], ["Commit", "Message"],
                     "Commits for Assignment 2 (repository: github.com/qutlugh/deeplearning-botnet)")

SHOTS = {
    "T1_1_class_comparison": "Task 1. Data overview, class comparison and the shortcut rule",
    "T1_2_zero_overlap": "Task 1. Domain split and zero-overlap check",
    "T1_3_baseline": "Task 1. TF-IDF baseline: choice of C and threshold",
    "T1_4_format_check": "Task 1. Format check",
    "T2_1_model": "Task 2. CNN class and parameter count",
    "T2_2_training_loop": "Task 2. Training loop",
    "T2_3_learning_curves": "Task 2. Learning curves",
    "T2_4_test_table": "Task 2. Test table and confusion matrix",
    "T3_1_scored_table": "Task 3. Scored red-team table",
    "T3_2_format_flip": "Task 3. Same host names, other format",
    "T4_1_statistics_seen_unseen": "Task 4. Statistics, split, seen and unseen sequences",
    "T4_2_model": "Task 4. GRU class and parameter count",
    "T4_3_learning_curves": "Task 4. Training and learning curves",
    "T4_4_test_table": "Task 4. Test table",
    "T4_5_order_test": "Task 4. Order test",
    "T4_6_three_sequences": "Task 4. Two detected anomalies and one missed anomaly",
    "T5_1_predict_urls": "Task 5. predict.py on the red-team URLs",
    "T5_2_predict_blocks": "Task 5. predict.py on 20 random test blocks",
}
shots = "".join(f'<figure class="shot"><figcaption><b>A{i}.</b> {t}</figcaption><img src="{SHOT}/{n}.png"></figure>' for i, (n, t) in enumerate(SHOTS.items(), 1))
number = {n: f"A{i}" for i, n in enumerate(SHOTS, 1)}
brief = html.escape((REPORT / "ciso_brief.txt").read_text(encoding="utf-8").strip())
members = table([[html.escape(m["name"]), html.escape(m["tasks"])] for m in team["members"]], ["Member", "Tasks"], "Contributions")

main = f"""
<h1>Operation Night Shift: a CNN for Phishing URLs and a GRU for Log Anomalies</h1>
<p class="by">Assignment 2, Deep Learning in Cybersecurity · Team: {html.escape(team['team_name'])} · {html.escape(', '.join(m['name'] for m in team['members']))}</p>

<h2>1. Abstract</h2>
<p>We built two detectors for a security operations centre: a character-level CNN that flags phishing URLs and a GRU that flags abnormal HDFS log sequences.
On test domains it never saw, the CNN reaches PR-AUC {t2.loc['Char CNN','PR-AUC']:.4f}, but this number is misleading. Every legitimate URL in the dataset is written as <code>https://www.domain</code>, and the CNN learned this format.
When we kept the host name and changed only the format, all ten of our red-team decisions flipped. The GRU reaches PR-AUC {t4.loc[('GRU','all blocks'),'PR-AUC']:.4f} on all test blocks and {t4.loc[('GRU','unseen sequences'),'PR-AUC']:.4f} on sequences
that do not occur in training. We recommend deploying the log detector in alert mode and not letting the URL detector block email yet.</p>

<h2>2. Introduction</h2>
<p><b>Case 1</b> is a wave of emails with links to fake login pages; the detector sees only the URL string. <b>Case 2</b> is a Hadoop cluster whose storage blocks fail silently; the detector sees the sequence of log events of each block.
For both cases we measure three things: how well a deep model works on data it has not seen, whether it beats a simple baseline, and what it really relies on.
Class 1 means phishing or anomaly. Every setting and threshold was chosen on validation, with seed 42. The main metric is PR-AUC, because it does not depend on a threshold and suits rare classes.</p>

<h2>3. URL detection (Tasks 1 and 2)</h2>
<p><b>Data.</b> PhiUSIIL [1] has 235,795 URLs from 220,086 domains; 42.8 % are phishing after we invert the label. Figure 1 shows that legitimate URLs are short (median 27 characters, maximum 58), while phishing URLs have a long tail.
The format separates the classes much better than the length. All legitimate URLs start with <code>https://www.</code> and have nothing after the domain; only 2.4 % of phishing URLs start that way.
The rule “phishing if the URL does not start with <code>https://www.</code>” needs no training and gives F1 = 0.988 with no false alarms. This is the <b>shortcut</b> ({number['T1_1_class_comparison']}).</p>
<figure><img src="{FIG}/T1_url_length.png" style="width:66%"><figcaption>Figure 1. URL length by class.</figcaption></figure>
<p><b>Split.</b> We split 70/15/15 by domain, not by URL. One phishing site often has many URLs (<code>ipfs.io</code> alone has 1,197), so a split by URL would put the same domain in train and test and reward memory of domain names.
The three parts share 0 domains ({number['T1_2_zero_overlap']}). The dataset treats <code>www.a.com</code> and <code>a.com</code> as different domains; if <code>www.</code> is ignored, 207 of about 33,000 test domains also occur in train.</p>
<p><b>Baseline and format check.</b> The baseline is TF-IDF on character 3- to 5-grams (the 200,000 most frequent in train) with balanced logistic regression; C = 10 was best on validation ({number['T1_3_baseline']}).
After we remove the scheme, <code>www.</code> and the trailing slash, validation PR-AUC falls from {check.loc['raw URL','PR-AUC']:.3f} to {check.loc['normalised URL','PR-AUC']:.3f} and the false positive rate rises from {check.loc['raw URL','FPR']:.2%} to {check.loc['normalised URL','FPR']:.1%} ({number['T1_4_format_check']}).
So the dataset mostly tests how the two classes were collected: home pages against full phishing links. Even the normalised score is optimistic, because 28 % of phishing URLs keep a path and no legitimate URL has one.</p>
<p><b>CNN.</b> Embedding (32) → Conv1d (128 filters, kernel 5) → ReLU → global max pooling → dropout 0.3 → linear layer: 23,073 parameters ({number['T2_1_model']}). URLs are cut or padded to L = 75, the 95th percentile of training lengths.
Training used weighted loss, Adam and early stopping; epoch 5 was best (Figure 2, {number['T2_2_training_loop']}, {number['T2_3_learning_curves']}).
A kernel of size 5 looks at five neighbouring characters, for example <code>://ww</code> or <code>login</code>. Global max pooling keeps the strongest match of each filter, so a pattern is found at any position and the output size does not depend on the URL length. The model does not keep the position or the number of matches.</p>
{tab1}
<figure class="pair"><img src="{FIG}/T2_cnn_curves.png"><img src="{FIG}/T4_rnn_curves.png"><figcaption>Figure 2. Learning curves of the CNN (top) and the GRU (bottom).</figcaption></figure>
<p><b>Is the CNN worth it?</b> Not on this dataset. The CNN makes 53 errors on 34,963 test URLs and TF-IDF makes 65; with one seed this is not evidence of a real difference ({number['T2_4_test_table']}). TF-IDF is simpler to train and explain.
Both models rely on the format. The format check showed this for TF-IDF; for the CNN, all 46 missed phishing URLs are written as <code>https://www.domain</code>. In that format it finds only 38 of 84 phishing URLs (45 %); in every other format it finds all 14,741.</p>

<h2>4. Red team (Task 3)</h2>
<p>We used made-up domains and never opened a URL. An AI assistant drafted 18 candidates; we kept 10 that fooled the CNN, so “10 of 10” is a selection, not a success rate. Four of the other eight did not fool it; these are listed in notebook 03.</p>
{tab2}
<p><b>Weakness and fix.</b> The CNN reads the format, not the intent. With the same host names and only another format, all ten decisions flip (last column, {number['T3_2_format_flip']}); brand names and look-alike characters do not raise the score.
The fix is to collect legitimate URLs with paths, with <code>http</code> and without <code>www.</code>, and to train on normalised URLs.
<b>Could an attacker control these features?</b> Yes, all of them: a <code>www</code> subdomain and a TLS certificate are free, and the fake page can be served at the root of the site, without a path.</p>

<h2>5. Log detection (Task 4)</h2>
<p><b>Data and split.</b> We took a stratified sample of 150,000 blocks from HDFS_v1 [2, 3]: 2.93 % anomalies, 29 event types, sequence length median 19, 95th percentile 28, maximum 298. Only the event list was used as input, because the same file also contains the answer.
The split is 70/15/15 by block. Of 22,500 test blocks, 21,642 have a sequence that also occurs in train and 858 do not ({number['T4_1_statistics_seen_unseen']}).
In Assignment 1 we removed duplicates; here we keep them, because different blocks really go through the same steps and removing them would change the class balance and the false-alarm rate. But a model can solve seen sequences by memory, so we report unseen ones separately.</p>
<p><b>Models.</b> The baseline is a vector of event counts with balanced logistic regression. The recurrent model is Embedding (16) → GRU (64) → last hidden state → linear layer: 16,305 parameters ({number['T4_2_model']}). We chose a GRU because the sequences are short and it has three quarters of the recurrent weights of an LSTM.
L = 41 keeps 99.94 % of training blocks uncut. The best epoch was the last one allowed, 10 (Figure 2), so longer training might still help.</p>
{tab3}
<p>The GRU ranks blocks better and raises fewer false alarms (7 against 26), but it misses more anomalies (12 against 2). On unseen sequences its F1 falls to {t4.loc[('GRU','unseen sequences'),'F1']:.3f}; this part has only 167 anomalies, so the numbers are less certain ({number['T4_4_test_table']}).</p>
<p><b>Order test.</b> We shuffled the events inside every test sequence. The counts stay the same, but the GRU's PR-AUC falls from 0.999 to 0.063 and it flags 40 % of normal blocks ({number['T4_5_order_test']}). So the GRU does use the order of events. This does not prove that order is necessary: the count baseline ignores it and still reaches F1 = 0.979.</p>
<p><b>Examples</b> ({number['T4_6_three_sequences']}). <i>Detected 1:</i> only two events, a receive request (E5) and an allocation (E22). Nothing was stored, so the write stopped at the start. <i>Detected 2:</i> a normal write, but the deletion fails twice with E20, “Unexpected error trying to delete block”; this sequence never occurred in train.
<i>Missed:</i> the same error E20, but as event 223 of 223, after more than 200 ordinary “Served block” events. The GRU reads only the first 41 events, where the block looks normal. Three of the 12 missed anomalies were cut in this way.</p>

<h2>6. Forecast, case files and CISO brief (Task 5)</h2>
<p><b>Tool.</b> <code>predict.py</code> reads a CSV with a column <code>url</code> or <code>events</code> and adds <code>score</code> and <code>alert</code>. On both full test splits it reproduces the notebooks' alerts. We ran it on the red-team URLs (5 alerts) and on 20 random test blocks (0 alerts; the sample contains no anomaly) ({number['T5_1_predict_urls']}, {number['T5_2_predict_blocks']}).</p>
<p><b>Forecast for URLs from unseen domains:</b> PR-AUC 0.999 and about 4,230 alerts per 10,000 URLs, if they are collected like PhiUSIIL. This is our test result (95 % bootstrap range 4,187 to 4,281), and the test domains were unseen too.
If the legitimate URLs are ordinary links, the forecast fails: the CNN flagged all six legitimate links with a path, a trailing slash, <code>http</code> or no <code>www.</code> that we wrote. Then most inputs raise an alert, and PR-AUC falls towards the share of phishing.
<b>Forecast for new log blocks:</b> PR-AUC between 0.99 and 1.00 (validation 0.997, test 0.999, unseen 0.996) and about 290 alerts per 10,000 blocks at 2.9 % anomalies (range 269 to 311), about 3 of them false.</p>
<p><b>Case files.</b> We had not received the hidden case files when this report was written, so it contains no results for them. <code>predict.py</code> can score them without changes.</p>
<div class="brief"><b>CISO brief.</b> {brief}</div>

<h2>7. Discussion, limitations and conclusion</h2>
<p><b>Why could real traffic be worse, even with a correct split?</b> Our split removes shared domains, but train and test come from the same collection. They share the format of legitimate URLs, the 42 % share of phishing, the time period, and one Hadoop cluster. In real traffic phishing is much rarer, so the same false positive rate gives much lower precision; attackers adapt; and a software update can add log events that the model does not know.</p>
<p><b>Limitations.</b> We trained with one seed, so small differences between models are not meaningful. We re-ran the notebooks after editing their text; no choice was changed after the test split was scored, and the test results stayed identical. The red-team set is small and was selected. The normalised model was checked only on validation. The GRU ignores everything after event 41.</p>
<p><b>Conclusion.</b> The URL detector has the higher risk although its test score is almost perfect: it learned how the dataset was collected. The log detector depends on real event sequences and also works on sequences it has not seen. A score is useful only when we know what the model used to reach it.</p>

<h2>8. References</h2>
<ol class="refs">
<li>A. Prasad, S. Chandra. PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. <i>Computers &amp; Security</i>, 136, 2024. Data: archive.ics.uci.edu/dataset/967</li>
<li>J. Zhu, S. He, P. He, J. Liu, M. R. Lyu. Loghub: A large collection of system log datasets for AI-driven log analytics. <i>ISSRE</i>, 2023. Data: zenodo.org/records/8196385</li>
<li>W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan. Detecting large-scale system problems by mining console logs. <i>SOSP</i>, 2009.</li>
<li>Software: PyTorch 2.11, scikit-learn 1.10, pandas 3.1, NumPy 2.5, matplotlib 3.11.</li>
</ol>
"""

appendix = f"""
<h2 class="break">Appendix A: screenshots</h2>
<p>Each image shows the code cell, its output and its execution counter. The images were rendered from the executed notebooks with <code>tools/make_screenshots.py</code>.</p>
{shots}
<h2 class="break">Appendix B: contributions and AI disclosure</h2>
{members}
{commit_table}
<h3>Use of generative AI</h3>
<p>Tool: Claude Code (Anthropic, model Claude Opus 5.6). It was used for almost all of the work in this submission:</p>
<ul>
<li>the work plan, the source code (<code>src/</code>, <code>predict.py</code>, <code>tools/</code>) and all five notebooks;</li>
<li>running the experiments and drafting the answers to the questions in the notebooks;</li>
<li>the red-team URLs: 18 candidates drafted, 10 selected by the CNN score;</li>
<li>the text of this report, including the CISO brief, and the screenshots.</li>
</ul>
<p>All numbers come from executed code in the notebooks. Commits made with the tool carry the line “Co-Authored-By: Claude Opus 5.6”.</p>
"""

CSS = """
@page { size: A4; margin: 16mm 17mm 15mm; @bottom-center { content: counter(page); font: 9pt Calibri, sans-serif; color: #555; } }
body { font: 10pt/1.33 Calibri, 'Segoe UI', sans-serif; color: #111; margin: 0; }
h1 { font-size: 16.5pt; margin: 0 0 2px; line-height: 1.2; } .by { color: #444; margin: 0 0 6px; }
h2 { font-size: 12.5pt; margin: 10px 0 3px; break-after: avoid; } h3 { font-size: 11pt; margin: 10px 0 3px; }
p { margin: 0 0 5px; } code { font: 8.8pt Consolas, monospace; overflow-wrap: anywhere; }
table { border-collapse: collapse; width: 100%; margin: 5px 0 8px; font-size: 8.8pt; break-inside: avoid; }
caption { text-align: left; font-size: 9pt; color: #333; padding-bottom: 2px; }
th, td { border-bottom: 1px solid #ccc; padding: 1.5px 5px; text-align: left; } th { border-bottom: 1.5px solid #333; } td code { font-size: 7.8pt; }
figure { margin: 4px 0 7px; text-align: center; break-inside: avoid; } figcaption { font-size: 9pt; color: #333; }
.pair img { width: 78%; display: block; margin: 0 auto 3px; } .brief { border: 1px solid #888; padding: 6px 9px; margin: 6px 0; break-inside: avoid; }
.refs { margin: 0; padding-left: 18px; font-size: 9pt; } .break { break-before: page; }
.shot { text-align: left; margin-bottom: 14px; } .shot img { max-width: 100%; max-height: 235mm; border: 1px solid #ddd; }
"""


def to_pdf(body, target):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>DLC A2 report</title><style>{CSS}</style></head><body>{body}</body></html>', encoding="utf-8")
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--allow-file-access-from-files", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                        f"--print-to-pdf={target}", page.as_uri()], check=True, capture_output=True, timeout=120)
    return len(re.findall(rb"/Type\s*/Page\b", Path(target).read_bytes()))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main_pages = to_pdf(main, Path(tmp) / "main.pdf")
    target = REPORT / f"DLC_A2_{team['team_name']}_report.pdf"
    print(f"main text: {main_pages} pages; whole report: {to_pdf(main + appendix, target)} pages, {target.stat().st_size / 1e6:.1f} MB -> {target.name}")
    assert 3 <= main_pages <= 5, "the main text must have 3-5 pages"
