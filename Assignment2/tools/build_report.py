"""Builds the report from the course template: report/DLC_A2_TeamName_report.docx and .pdf.

Needs python-docx, pandas, pywin32 and Microsoft Word. All result tables are read from results/tables.
Running it again overwrites manual edits in the .docx file.
"""
import re
import subprocess
from pathlib import Path

import docx
import pandas as pd
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORT, TABLES, FIGURES = ROOT / "report", ROOT / "results" / "tables", ROOT / "results" / "figures"
TARGET = REPORT / "DLC_A2_TeamName_report.docx"
TEXT_WIDTH = 6.27  # inches: A4 with 1-inch margins, as in the template

# ---------------------------------------------------------------- document and styles
doc = docx.Document()
section = doc.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Inches(1)
section.different_first_page_header_footer = True


def set_font(style, size, bold=None, name="Times New Roman"):
    style.font.name, style.font.size, style.font.bold = name, Pt(size), bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in list(fonts.attrib):                       # theme fonts would win over the name
        if "Theme" in key:
            del fonts.attrib[key]
    for key in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(key), name)


def spacing(style, before, after, keep=False):
    f = style.paragraph_format
    f.space_before, f.space_after, f.line_spacing, f.keep_with_next = Pt(before), Pt(after), 1.0, keep


S = doc.styles
set_font(S["Normal"], 11); spacing(S["Normal"], 0, 5)
set_font(S["Title"], 12, True); spacing(S["Title"], 0, 8, True)
for border in S["Title"].element.findall(".//" + qn("w:pBdr")):
    border.getparent().remove(border)
for level, size, before in [(1, 12, 9), (2, 11.5, 7), (3, 11, 5)]:
    set_font(S[f"Heading {level}"], size, True); spacing(S[f"Heading {level}"], before, 3, True)
    S[f"Heading {level}"].font.italic = level == 3
set_font(S["Caption"], 10, False); spacing(S["Caption"], 2, 7)
S["Caption"].font.italic = False
code_style = S.add_style("Code listing", 1)
set_font(code_style, 8, name="Consolas"); spacing(code_style, 0, 8)
code_style.paragraph_format.element.get_or_add_pPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="F5F5F5"/>'))


# ---------------------------------------------------------------- helpers
def add_runs(paragraph, text, size=None):
    """Inline marks: **bold**, *italic*, `code`, [[placeholder]] (yellow, to be filled in by the team)."""
    for part in re.split(r"(\*\*.+?\*\*|`.+?`|\[\[.+?\]\]|\*.+?\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            run = paragraph.add_run(part[2:-2]); run.bold = True
        elif part.startswith("`"):
            run = paragraph.add_run(part[1:-1]); run.font.name = "Consolas"
            run.font.size = Pt((size or 11) - 1.5)
            continue
        elif part.startswith("[["):
            run = paragraph.add_run("[" + part[2:-2] + "]"); run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif part.startswith("*"):
            run = paragraph.add_run(part[1:-1]); run.italic = True
        else:
            run = paragraph.add_run(part)
        if size:
            run.font.size = Pt(size)
    return paragraph


def para(text, style=None, align=None):
    p = add_runs(doc.add_paragraph(style=style), text)
    if align is not None:
        p.alignment = align
    return p


def bullets(items):
    for item in items:
        p = para(item, "List Bullet")
        p.paragraph_format.space_after = Pt(2)


def table(rows, header, caption, widths, size=9):
    """Caption above the table, header row repeated on every page."""
    c = add_runs(doc.add_paragraph(style="Caption"), caption)
    c.paragraph_format.keep_with_next, c.paragraph_format.space_after, c.paragraph_format.space_before = True, Pt(2), Pt(5)
    t = doc.add_table(rows=1 + len(rows), cols=len(header), style="Table Grid")
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for r, values in enumerate([[f"**{h}**" for h in header]] + rows):
        for cell, value, width in zip(t.rows[r].cells, values, widths):
            cell.width = Inches(width)
            p = add_runs(cell.paragraphs[0], str(value), size)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.keep_with_next = r < len(rows) and len(rows) < 12
        t.rows[r]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    doc.paragraphs[-1].runs or doc.paragraphs[-1].add_run(" ").font.__setattr__("size", Pt(3))


def picture(path, width, alt, max_height=8.0):
    image = Image.open(path)
    width = min(width, max_height * image.width / image.height)
    p = doc.add_paragraph()
    p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_after = WD_ALIGN_PARAGRAPH.CENTER, True, Pt(1)
    p.add_run().add_picture(str(path), width=Inches(width))._inline.docPr.set("descr", alt)
    return p


def caption(text):
    para(text, "Caption", WD_ALIGN_PARAGRAPH.CENTER)


M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def m_text(text):
    return f'<m:r><m:t xml:space="preserve">{text}</m:t></m:r>'


def m_frac(top, bottom):
    return f"<m:f><m:num>{top}</m:num><m:den>{bottom}</m:den></m:f>"


def m_sub(base, sub):
    return f"<m:sSub><m:e>{m_text(base)}</m:e><m:sub>{m_text(sub)}</m:sub></m:sSub>"


def formula(body, number):
    """A real Word equation with its number at the right margin."""
    t = doc.add_table(rows=1, cols=2)
    t.autofit = False
    left, right = t.rows[0].cells
    left.width, right.width = Inches(5.67), Inches(0.6)
    left.paragraphs[0]._p.append(parse_xml(f"<m:oMathPara {M}><m:oMath>{body}</m:oMath></m:oMathPara>"))
    right.paragraphs[0].add_run(f"({number})")
    right.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for cell in (left, right):
        cell.vertical_alignment = 1
        cell.paragraphs[0].paragraph_format.space_after = Pt(2)


def listing(title, code):
    """Source code as real text, not as a picture."""
    p = para(title, "Caption")
    p.paragraph_format.keep_with_next, p.paragraph_format.space_before = True, Pt(6)
    p = doc.add_paragraph(style="Code listing")
    lines = re.sub(r"\n{3,}", "\n\n", code).rstrip("\n").split("\n")  # one empty line instead of two
    for i, line in enumerate(lines):
        run = p.add_run(line)
        if i < len(lines) - 1:
            run.add_break()


# ---------------------------------------------------------------- results
check = pd.read_csv(TABLES / "T1_format_check.csv", index_col=0)
t2 = pd.read_csv(TABLES / "T2_test_results.csv", index_col=0)
red, flip = pd.read_csv(TABLES / "T3_redteam_scored.csv"), pd.read_csv(TABLES / "T3_format_flip.csv")
t4 = pd.read_csv(TABLES / "T4_test_results.csv", index_col=[0, 1])
COLS = ["PR-AUC", "F1", "Precision", "Recall", "FPR", "FP", "FN"]


def metric_row(name, r):
    out = [name]
    for c in COLS:
        v = r.get(c)
        out.append("–" if v is None or pd.isna(v) else f"{v:.2%}" if c == "FPR" else f"{int(v)}" if c in ("FP", "FN") else f"{v:.4f}")
    return out


SHOTS = [  # file, caption, explanation of the step
    ("T1_1_data_overview", "Task 1. Number of rows, unique domains and class balance", "We load only `URL`, `Domain` and `label` and invert the label, because the file uses 1 for legitimate. The classes are fairly balanced (57 % and 43 %). The 425 repeated URLs cannot leak between the parts, because equal URLs have the same domain."),
    ("T1_2_class_comparison", "Task 1. Class comparison", "The length histograms overlap, so length alone is weak. The format features are much stronger: every legitimate URL starts with `https://www.` and none has a slash after the domain."),
    ("T1_3_shortcut_rule", "Task 1. The shortcut used as a rule", "One rule without any training finds 97.6 % of phishing with no false alarms. A trained model must be compared with this number, not with chance."),
    ("T1_4_zero_overlap", "Task 1. Split by domain and zero-overlap check", "GroupShuffleSplit runs twice: 70/30 and then 50/50. The assert stops the notebook if two parts share a domain. We also counted the domains that match after `www.` is removed, because the dataset lists them as different."),
    ("T1_5_baseline", "Task 1. TF-IDF baseline: choice of C and threshold", "The vectoriser is fitted on train only. C is chosen by validation PR-AUC and the threshold by validation F1. Only the 200,000 most frequent n-grams are kept, so that the saved model stays small."),
    ("T1_6_format_check", "Task 1. Format check", "The same baseline is trained once more on normalised URLs. The large drop shows how much of the score came from the scheme, `www.` and the trailing slash."),
    ("T2_1_model", "Task 2. CNN class and number of trainable parameters", "The table under the class shows where the 23,073 parameters are: most of them (20,480) are the weights of the 128 convolution filters."),
    ("T2_2_training_loop", "Task 2. Training loop and training log", "The loop trains one epoch, measures validation PR-AUC, keeps the best weights and stops after two epochs without improvement. Training stopped after epoch 7, and the weights of epoch 5 were restored."),
    ("T2_3_learning_curves", "Task 2. CNN learning curves", "The validation loss stops falling after epoch 4 while the training loss still falls, which is the start of overfitting. Early stopping ends the training there."),
    ("T2_4_test_table", "Task 2. Test results of the CNN and TF-IDF", "Both models score the same test URLs, each with its own validation threshold. The difference is 12 errors out of 34,963 URLs."),
    ("T2_5_confusion_matrix", "Task 2. Confusion matrix and analysis of the missed URLs", "The printout below the matrix explains the errors: all 46 missed phishing URLs have the format of the legitimate class."),
    ("T3_1_scored_table", "Task 3. Scored red-team URLs", "“Fooled” is true when the alert disagrees with the real intent. The five phishing URLs score below the threshold and the five legitimate ones score close to 1."),
    ("T3_2_format_flip", "Task 3. The same host names in the other format", "This is a controlled test: only the format changes. All ten decisions change, so the format causes the errors, not the words in the domain."),
    ("T4_1_statistics", "Task 4. Sample statistics", "The sample keeps the 2.93 % share of anomalies. Most blocks are short (median 19 events), but a few are very long, which matters for the choice of L."),
    ("T4_2_seen_unseen", "Task 4. Split and seen/unseen sequences", "Only 3.8 % of the test blocks have a new sequence, but 19.5 % of them are anomalies, against 2.3 % of the seen blocks. New behaviour is itself a warning sign."),
    ("T4_3_model", "Task 4. GRU class and number of trainable parameters", "Packing gives the GRU the real length of each sequence, so the last hidden state is the state after the last real event and not after padding."),
    ("T4_4_learning_curves", "Task 4. GRU training log and learning curves", "The positive class has weight 33, because anomalies are rare. Validation PR-AUC was still rising at epoch 10, the maximum allowed by the assignment."),
    ("T4_5_test_table", "Task 4. Test results on all blocks and on unseen sequences", "Both models are worse on unseen sequences. The GRU loses less in PR-AUC and raises fewer false alarms."),
    ("T4_6_order_test", "Task 4. Order test", "The assert proves that the event counts did not change. Only the order is different, so the whole drop in PR-AUC comes from the order."),
    ("T4_7_three_sequences", "Task 4. Two detected anomalies and one missed anomaly", "The examples were chosen by fixed rules (most frequent detected, highest score among unseen, lowest score among missed), so they are not hand-picked."),
    ("T5_1_predict_urls", "Task 5. `predict.py` on the red-team URLs", "The tool detects the column `url` and uses the CNN. The first five rows are phishing URLs that the model misses; the output file holds all ten rows."),
    ("T5_2_predict_blocks", "Task 5. `predict.py` on 20 random test blocks", "The tool detects the column `events` and uses the GRU. The random sample contains no anomaly, and the tool raises no alert."),
    ("T5_3_forecast", "Task 5. Forecast with bootstrap ranges", "The 95 % ranges show the random variation of the test result. They do not include the risk that new data come from a different source."),
    ("T5_4_alerts_by_share", "Task 5. Alerts per 10,000 inputs for different shares of attacks", "The table applies formula (4). With 0.1 % phishing, about 10 of 13 alerts would be real, and this holds only if legitimate URLs keep the dataset's format."),
]
A = {name: f"Figure A{i}" for i, (name, _, _) in enumerate(SHOTS, 1)}

# ---------------------------------------------------------------- title page (course template)
C = WD_ALIGN_PARAGRAPH.CENTER
p = doc.add_paragraph(); p.alignment = C; p.paragraph_format.space_after = Pt(48)
p.add_run().add_picture(str(REPORT / "assets" / "aitu_logo.png"), width=Pt(139.5))._inline.docPr.set("descr", "Astana IT University logo")
for text, after in [("**DLC - Deep Learning in Cybersecurity Report**", 2), ("**School of Cybersecurity**", 2), ("Fall, 2026", 2), ("Assignment #2", 130),
                    ("[[Full name 1, barcode]]", 2), ("[[Full name 2, barcode]]", 2), ("[[Full name 3, barcode]]", 150), ("**28 of December 2026**", 0)]:
    p = doc.add_paragraph(); p.alignment = C; p.paragraph_format.space_after = Pt(after)
    add_runs(p, text, 12)
    if "[[" in text:
        p.runs[0].bold = True
doc.add_page_break()

# ---------------------------------------------------------------- main text
para("Assignment Report 2: Operation Night Shift — a CNN for phishing URLs and a GRU for log anomalies", "Title")
H = doc.add_heading
gru_all, gru_new = t4.loc[("GRU", "all blocks")], t4.loc[("GRU", "unseen sequences")]

H("Abstract", 1)
para(f"We built two detectors for a security operations centre: a character-level CNN for phishing URLs and a GRU for abnormal HDFS log sequences. The CNN reaches PR-AUC {t2.loc['Char CNN','PR-AUC']:.4f} on unseen domains, but this number is misleading: every legitimate URL in the dataset is written as `https://www.domain`, and the CNN learned this format. When we changed only the format of ten URLs, all ten decisions flipped. The GRU reaches PR-AUC {gru_all['PR-AUC']:.4f} on all test blocks and {gru_new['PR-AUC']:.4f} on unseen sequences. We recommend the log detector in alert mode; the URL detector must not block email yet.")

H("1. Introduction", 1)
para("**Case 1** is a wave of emails with links to fake login pages; the detector sees only the URL string. **Case 2** is a Hadoop cluster (HDFS) whose storage blocks fail silently; the detector sees the sequence of log events of each block. We measure how well each deep model works on unseen data, whether it beats a simple baseline, and what it really relies on. Class 1 means phishing or anomaly.")

H("2. Objectives", 1)
bullets(["Build splits without leakage: by domain for URLs, by block for logs, with a separate check of repeated sequences.",
         "Train a character-level CNN and a GRU and compare them with TF-IDF and event-count baselines.",
         "Find the shortcut that the URL model uses and write URLs that break it.",
         "Deliver a scoring tool, a performance forecast and a brief for the CISO."])

H("3. Libraries and frameworks", 1)
para("Python 3.12; PyTorch 2.11 (both networks and training); scikit-learn 1.10 (splits, TF-IDF, logistic regression, metrics); pandas 3.1 and NumPy 2.5 (data); matplotlib 3.11 (figures); joblib 1.6 (saving the baselines); Jupyter (notebooks). Every setting, epoch and threshold was chosen on validation, with seed 42.")

H("4. Main part", 1)
H("4.1. Part 1, Case 1: URL detection (Tasks 1 and 2)", 2)
para(f"**Data and shortcut.** PhiUSIIL [1] has 235,795 URLs from 220,086 domains; 42.8 % are phishing after we invert the label ({A['T1_1_data_overview']}). Phishing URLs have a long tail of lengths (Figure 1), but the format separates the classes much better. `https://` starts 48.7 % of phishing URLs and `www.` occurs in 41.5 %, but only 2.4 % start with `https://www.`. All legitimate URLs start that way and have nothing after the domain. This **shortcut** alone, used as a rule, gives F1 = 0.988 with no false alarms ({A['T1_2_class_comparison']}, {A['T1_3_shortcut_rule']}).")
picture(FIGURES / "T1_url_length.png", 3.8, "Histogram of URL length for legitimate and phishing URLs")
caption("Figure 1. URL length by class")
para(f"**Why split by domain?** One phishing site often has many URLs (`ipfs.io` alone has 1,197). A split by URL would put the same domain in train and test and reward memory of domain names. Our 70/15/15 split shares 0 domains ({A['T1_4_zero_overlap']}). If `www.` is ignored, 207 of about 33,000 test domains also occur in train.")
para(f"**Baseline and format check.** The baseline is TF-IDF on character 3- to 5-grams with balanced logistic regression; C = 10 was the best of 0.1, 1 and 10 ({A['T1_5_baseline']}). After we remove the scheme, `www.` and the trailing slash, validation PR-AUC falls from {check.loc['raw URL','PR-AUC']:.3f} to {check.loc['normalised URL','PR-AUC']:.3f} (Table 1, {A['T1_6_format_check']}). So the dataset mostly tests how the two classes were collected: home pages against full phishing links.")
para(f"**CNN.** Embedding (32) → Conv1d (128 filters, kernel 5) → ReLU → global max pooling → dropout 0.3 → linear layer, 23,073 parameters ({A['T2_1_model']}). URLs are cut or padded to L = 75, the 95th percentile of training lengths. The loss is weighted binary cross-entropy (1), where *z* is the logit, σ the sigmoid, *y* the label, *N* the number of URLs and *w* = negatives / positives; training uses Adam and early stopping ({A['T2_2_training_loop']}, {A['T2_3_learning_curves']}). The threshold maximises F1 (2) on validation; the false positive rate (3) shows the cost for normal users.")
formula(m_text("L = −") + m_frac(m_text("1"), m_text("N")) + m_text(" ∑ [ w·y·log σ(z) + (1 − y)·log(1 − σ(z)) ]"), 1)
formula(m_sub("F", "1") + m_text(" = ") + m_frac(m_text("2·Precision·Recall"), m_text("Precision + Recall")), 2)
formula(m_text("FPR = ") + m_frac(m_text("FP"), m_text("FP + TN")), 3)
para("**What does a kernel of size 5 see?** Five neighbouring characters, for example `://ww` or `login`. Global max pooling keeps the strongest match of each filter, so a pattern is found at any position and the output size does not depend on the URL length.")
W = [2.1, .65, .6, .7, .6, .6, .4, .4]
table([metric_row("TF-IDF, raw URL (validation)", check.loc["raw URL"]), metric_row("TF-IDF, normalised (validation)", check.loc["normalised URL"]),
       metric_row("TF-IDF (test)", t2.loc["TF-IDF + LogReg"]), metric_row("Character CNN (test)", t2.loc["Char CNN"])],
      ["Model"] + COLS, "Table 1. URL detectors; the test split was scored once", W)
para(f"**Is the CNN worth it?** Not on this dataset. The CNN makes 53 errors on 34,963 test URLs and TF-IDF makes 65 ({A['T2_4_test_table']}); with one seed this is not evidence of a real difference, and TF-IDF is simpler. All 46 phishing URLs that the CNN misses are written as `https://www.domain`. In that format it finds only 38 of 84 phishing URLs (45 %); in every other format it finds all 14,741 ({A['T2_5_confusion_matrix']}).")

H("4.2. Part 1, Case 1: Red team (Task 3)", 2)
para("The domains in Table 2 are made up and were never opened. An AI assistant drafted 18 candidates and we kept 10 that fooled the CNN, so “10 of 10” is a selection, not a success rate; the other eight are in notebook 03.")
table([[f"`{r.url}`", "phishing" if r.intent == "phishing" else "legit.", r.technique, f"{r.score:.4f}", "yes" if r.fooled else "no", f"{f.score:.4f}"] for r, f in zip(red.itertuples(), flip.itertuples())],
      ["URL", "Intent", "Technique", "Score", "Fooled", "Score, other format"], "Table 2. Red-team URLs at the validation threshold 0.1514; last column: same host name, other format", [2.75, .65, 1.25, .55, .55, .6], 8.5)
para(f"**Weakness and fix.** The CNN reads the format, not the intent: with the same host names in the other format, all ten decisions flip ({A['T3_1_scored_table']}, {A['T3_2_format_flip']}). The fix is to collect legitimate URLs with paths, with `http` and without `www.`, and to train on normalised URLs. **Could an attacker control these features?** Yes, all of them: a `www` subdomain and a TLS certificate are free, and the fake page can be served without a path.")

H("4.3. Part 2, Case 2: Log detection (Task 4)", 2)
para(f"**Data and split.** We use a stratified sample of 150,000 HDFS blocks [2, 3]: 2.93 % anomalies, 29 event types, sequence length median 19, 95th percentile 28, maximum 298 ({A['T4_1_statistics']}). The split is 70/15/15 by block. Of 22,500 test blocks, 21,642 have a sequence that also occurs in train and 858 do not ({A['T4_2_seen_unseen']}). **Why keep repeated sequences?** Different blocks really go through the same steps; removing them would change the class balance and the false-alarm rate. But a model can solve seen sequences by memory, so unseen ones are reported separately.")
para(f"**Models.** The baseline is a vector of event counts with balanced logistic regression. The recurrent model is Embedding (16) → GRU (64) → last hidden state → linear layer, 16,305 parameters ({A['T4_3_model']}). We chose a GRU because the sequences are short and it has three quarters of the recurrent weights of an LSTM. L = 41 keeps 99.94 % of training blocks uncut. The best epoch was 10, the last one allowed (Figure 2, {A['T4_4_learning_curves']}).")
picture(FIGURES / "T4_rnn_curves.png", 5.4, "GRU loss and validation PR-AUC by epoch")
caption("Figure 2. Learning curves of the GRU (the CNN curves are in Figure A9)")
table([metric_row(f"{n}, {s}", t4.loc[(m, k)]) for k, s in [("all blocks", "all"), ("unseen sequences", "unseen")] for m, n in [("Event counts + LogReg", "Event counts"), ("GRU", "GRU")]],
      ["Model, test blocks"] + COLS, "Table 3. Log detectors on the test split, scored once", W)
para(f"Table 3 shows that the GRU ranks blocks better and raises fewer false alarms (7 against 26), but it misses more anomalies (12 against 2). The unseen part has only 167 anomalies, so its numbers are less certain ({A['T4_5_test_table']}).")
para(f"**Does the GRU use the order of events?** Yes. After we shuffle the events inside every test sequence (the first 41, which the GRU reads), the counts stay the same, but PR-AUC falls from 0.999 to 0.063 and 40 % of normal blocks are flagged ({A['T4_6_order_test']}). This does not prove that order is necessary: the count baseline ignores it and still reaches F1 = 0.979.")
para(f"**Examples** ({A['T4_7_three_sequences']}). *Detected 1:* only a receive request (E5) and an allocation (E22); nothing was stored, so the write stopped at the start. *Detected 2:* a normal write, but the deletion fails twice with E20, “Unexpected error trying to delete block”. *Missed:* the same error, but as event 223 of 223, after more than 200 ordinary “Served block” events. The GRU reads only the first 41 events, where the block looks normal; three of the 12 missed anomalies were cut in this way.")

H("4.4. Part 3: The handover (Task 5)", 2)
para(f"**Tool.** `predict.py` reads a CSV with a column `url` or `events` and adds `score` and `alert`. On both full test splits it reproduces the notebooks' alerts. It raised 5 alerts on the red-team URLs and none on 20 random test blocks, which contain no anomaly ({A['T5_1_predict_urls']}, {A['T5_2_predict_blocks']}).")
para("**Forecast.** The expected number of alerts per 10,000 inputs depends on the share of attacks *p*:")
formula(m_text("Alerts = 10,000·( Recall·p + FPR·(1 − p) )"), 4)
para(f"For URLs from unseen domains we expect PR-AUC 0.999 and about 4,230 alerts (range 4,187 to 4,281), if they are collected like PhiUSIIL; the test domains were unseen too. For ordinary legitimate links this fails: the CNN flagged all six that we tried with a path, a trailing slash, `http` or no `www.`, so most inputs would raise an alert. For new log blocks we expect PR-AUC between 0.99 and 1.00 (validation 0.997, test 0.999, unseen 0.996) and about 290 alerts (range 269 to 311), about 3 of them false ({A['T5_3_forecast']}, {A['T5_4_alerts_by_share']}).")
para("**Case files.** We had not received the hidden case files when this report was written, so it has no results for them.")
para("**CISO brief.** " + (REPORT / "ciso_brief.txt").read_text(encoding="utf-8").strip())
box = doc.paragraphs[-1]._p.get_or_add_pPr()
box.append(parse_xml(f'<w:pBdr {nsdecls("w")}>' + "".join(f'<w:{s} w:val="single" w:sz="6" w:space="4" w:color="666666"/>' for s in ("top", "left", "bottom", "right")) + "</w:pBdr>"))

H("5. Conclusion", 1)
para("**Discussion. Why could real traffic be worse, even with a correct split?** Train and test come from the same collection: the same URL format, the same 42 % share of phishing, the same period and one Hadoop cluster. In real traffic phishing is much rarer, so the same FPR gives lower precision; attackers adapt; and a software update can add log events that the model does not know.")
para("**Limitations.** We used one seed, so small differences between models are not meaningful. The red-team set is small and selected. The GRU ignores everything after event 41. We re-ran the notebooks after editing text and comments; no choice changed after the test split was scored, and the test results stayed identical.")
para("**Conclusion.** The URL detector is the riskier one although its test score is almost perfect: it learned how the dataset was collected. The log detector uses real event sequences and also works on new ones. A score is useful only when we know what the model used to reach it.")

H("6. Reference List", 1)
for i, ref in enumerate(["A. Prasad, S. Chandra. PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. *Computers & Security*, 136, 2024. Data: archive.ics.uci.edu/dataset/967",
                         "J. Zhu, S. He, P. He, J. Liu, M. R. Lyu. Loghub: A large collection of system log datasets for AI-driven log analytics. *ISSRE*, 2023. Data: zenodo.org/records/8196385",
                         "W. Xu, L. Huang, A. Fox, D. Patterson, M. I. Jordan. Detecting large-scale system problems by mining console logs. *SOSP*, 2009."], 1):
    p = add_runs(doc.add_paragraph(), f"[{i}] {ref}", 10)
    p.paragraph_format.space_after = Pt(2)

# ---------------------------------------------------------------- appendices
doc.add_page_break()
H("Appendix A. Screenshots", 1)
para("Each figure shows the code cell, its output and its execution counter, with an explanation of the step. The images were rendered from the executed notebooks. The notebooks with the same code as text are attached to the submission; the shared modules are listed in Appendix C.")
for name, title, explanation in SHOTS:
    p = para(explanation)
    p.paragraph_format.keep_with_next, p.paragraph_format.space_before = True, Pt(8)
    for part in sorted((REPORT / "screenshots").glob(f"{name}_[0-9].png")):
        picture(part, TEXT_WIDTH, title.replace("`", ""), 7.9)
    caption(f"{A[name]}. {title}")

doc.add_page_break()
H("Appendix B. Contributions and AI disclosure", 1)
para("Table B1 shows who did which tasks. Table B2 lists the commits.")
table([[f"[[Full name {i}]]", "[[tasks done by this member]]", "[[commit hashes]]"] for i in (1, 2, 3)], ["Member", "Tasks", "Commits"], "Table B1. Contributions of the team members", [2, 2.6, 1.6])
log = subprocess.run(["git", "log", "--reverse", "--format=%h|%s", "--", "."], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
table([[f"`{line.split('|')[0]}`", line.split("|", 1)[1]] for line in log], ["Commit", "Message"], "Table B2. Commits for Assignment 2 (github.com/qutlugh/deeplearning-botnet)", [.9, 5.3])
para("**Use of generative AI.** Claude Code (Anthropic) was used to write the code and the notebooks, to draft the red-team URLs, and to draft the answers and this report. All results come from executed code.")

doc.add_page_break()
H("Appendix C. Source code", 1)
para("The shared modules and the scoring tool as text. The five notebooks, with all their code and outputs, are attached to the submission as files.")
number = 1
for path, purpose in [("src/config.py", "paths, seed, constants"), ("src/metrics.py", "metrics and threshold selection"), ("src/urls.py", "URL loading, split, normalisation, encoding"),
                      ("src/logs.py", "HDFS loading, sample, split, encoding"), ("src/models.py", "CNN and GRU"), ("src/train.py", "training loop and scoring"), ("predict.py", "scoring tool")]:
    listing(f"Listing C{number}. `{path}`: {purpose}", (ROOT / path).read_text(encoding="utf-8"))
    number += 1

# ---------------------------------------------------------------- header and footer with page number (not on the title page)
header = section.header.paragraphs[0]
add_runs(header, "DLC - Deep Learning in Cybersecurity · Assignment #2", 9)
footer = section.footer.paragraphs[0]
footer.alignment = C
for kind, text in [("begin", None), (None, "PAGE"), ("end", None)]:
    run = footer.add_run()
    if kind:
        el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
    else:
        el = OxmlElement("w:instrText"); el.text = text
    run._r.append(el)
doc.core_properties.title, doc.core_properties.author = "DLC Assignment 2 report", ""
doc.save(TARGET)

# ---------------------------------------------------------------- PDF through a separate Word process
import win32com.client  # noqa: E402

word = win32com.client.DispatchEx("Word.Application")
try:
    word.Visible, word.DisplayAlerts = False, 0
    d = word.Documents.Open(str(TARGET), ReadOnly=True)
    d.ExportAsFixedFormat(str(TARGET.with_suffix(".pdf")), 17, CreateBookmarks=1)
    d.Close(False)
finally:
    word.Quit()
print("saved", TARGET.name, "and .pdf")
