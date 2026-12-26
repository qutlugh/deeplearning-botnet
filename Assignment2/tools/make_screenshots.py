"""Renders executed notebook cells (code, output, execution counter) to report/screenshots/*.png with headless Edge.

The window is narrow, so that the text stays readable on a printed A4 page without zooming.
Tall images are cut into parts at an empty row.
"""
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat
import numpy as np
from nbconvert import HTMLExporter
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "screenshots"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
WIDTH, SCALE, MAX_HEIGHT = 800, 2, 960   # CSS pixels; 800 px are printed 6.27 inches wide
STYLE = """<style>
pre { white-space: pre-wrap !important; overflow-wrap: anywhere; }
body, .jp-Notebook { padding: 4px !important; }
.jp-RenderedHTMLCommon table { font-size: 12px !important; }
.jp-RenderedHTMLCommon td, .jp-RenderedHTMLCommon th { padding: 3px 5px !important; white-space: normal !important; }
.jp-RenderedHTMLCommon td:nth-child(2) { overflow-wrap: anywhere; }
.jp-InputPrompt, .jp-OutputPrompt { flex: 0 0 58px !important; min-width: 58px !important; }
</style>"""

# file name: (notebook, execution counters of the cells)
SHOTS = {
    "T1_1_data_overview": ("01_urls_baseline", [2]),
    "T1_2_class_comparison": ("01_urls_baseline", [3]),
    "T1_3_shortcut_rule": ("01_urls_baseline", [4]),
    "T1_4_zero_overlap": ("01_urls_baseline", [5]),
    "T1_5_baseline": ("01_urls_baseline", [6, 7]),
    "T1_6_format_check": ("01_urls_baseline", [8, 9]),
    "T2_1_model": ("02_char_cnn", [3]),
    "T2_2_training_loop": ("02_char_cnn", [4, 5]),
    "T2_3_learning_curves": ("02_char_cnn", [6]),
    "T2_4_test_table": ("02_char_cnn", [8]),
    "T2_5_confusion_matrix": ("02_char_cnn", [9, 10]),
    "T3_1_scored_table": ("03_redteam", [2]),
    "T3_2_format_flip": ("03_redteam", [4]),
    "T4_1_statistics": ("04_hdfs_rnn", [2]),
    "T4_2_seen_unseen": ("04_hdfs_rnn", [3]),
    "T4_3_model": ("04_hdfs_rnn", [5]),
    "T4_4_learning_curves": ("04_hdfs_rnn", [6, 7]),
    "T4_5_test_table": ("04_hdfs_rnn", [8]),
    "T4_6_order_test": ("04_hdfs_rnn", [9]),
    "T4_7_three_sequences": ("04_hdfs_rnn", [10]),
    "T5_1_predict_urls": ("05_handover", [2]),
    "T5_2_predict_blocks": ("05_handover", [3]),
    "T5_3_forecast": ("05_handover", [4]),
    "T5_4_alerts_by_share": ("05_handover", [5]),
}


def split_tall(image):
    """Cut an image that is higher than one page at the uniform row nearest to the page limit."""
    limit, parts = MAX_HEIGHT * SCALE, []
    while image.height > limit:
        pixels = np.asarray(image.convert("L")).astype(int)
        # a row is empty when neighbouring pixels do not differ inside the text area
        empty = np.abs(np.diff(pixels[:, 160:-60], axis=1)).max(axis=1) < 6
        rows = np.flatnonzero(empty[: limit])
        cut = int(rows[-1])
        parts.append(image.crop((0, 0, image.width, cut)))
        image = image.crop((0, cut, image.width, image.height))
    return parts + [image]


def shoot(item):
    """Export the chosen cells to HTML, photograph the page and save the cropped image."""
    name, (notebook, counters) = item
    nb = nbformat.read(ROOT / "notebooks" / f"{notebook}.ipynb", as_version=4)
    nb.cells = [c for c in nb.cells if c.cell_type == "code" and c.execution_count in counters]
    assert len(nb.cells) == len(counters), name
    html, _ = HTMLExporter(template_name="lab", mathjax_url="", require_js_url="", jquery_url="").from_notebook_node(nb)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page, png = Path(tmp) / "page.html", Path(tmp) / "shot.png"
        page.write_text(html.replace("</head>", STYLE + "</head>"), encoding="utf-8")
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp}/profile",
                        f"--force-device-scale-factor={SCALE}", f"--window-size={WIDTH},3600", f"--screenshot={png}", page.as_uri()],
                       check=True, capture_output=True, timeout=90)
        image = Image.open(png).convert("RGB")
        background = Image.new("RGB", image.size, image.getpixel((2, image.height - 3)))
        left, top, right, bottom = ImageChops.difference(image, background).getbbox()
        assert bottom < image.height - 5, f"{name}: the cells are taller than the window"
        parts = split_tall(image.crop((0, max(top - 10, 0), image.width, bottom + 12)))
        for i, part in enumerate(parts, 1):
            part.quantize(64).save(OUT / f"{name}_{i}.png", optimize=True)
    return name, [p.height // SCALE for p in parts]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(shoot, SHOTS.items()):
            print(*result)
