"""Renders executed notebook cells (code, output, execution counter) to report/screenshots/*.png with headless Edge."""
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "screenshots"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# file name: (notebook, execution counters of the cells)
SHOTS = {
    "T1_1_class_comparison": ("01_urls_baseline", [2, 3, 4]),
    "T1_2_zero_overlap": ("01_urls_baseline", [5]),
    "T1_3_baseline": ("01_urls_baseline", [6, 7]),
    "T1_4_format_check": ("01_urls_baseline", [8, 9]),
    "T2_1_model": ("02_char_cnn", [3]),
    "T2_2_training_loop": ("02_char_cnn", [4, 5]),
    "T2_3_learning_curves": ("02_char_cnn", [6]),
    "T2_4_test_table": ("02_char_cnn", [8, 9]),
    "T3_1_scored_table": ("03_redteam", [2]),
    "T3_2_format_flip": ("03_redteam", [4]),
    "T4_1_statistics_seen_unseen": ("04_hdfs_rnn", [2, 3]),
    "T4_2_model": ("04_hdfs_rnn", [5]),
    "T4_3_learning_curves": ("04_hdfs_rnn", [6, 7]),
    "T4_4_test_table": ("04_hdfs_rnn", [8]),
    "T4_5_order_test": ("04_hdfs_rnn", [9]),
    "T4_6_three_sequences": ("04_hdfs_rnn", [10]),
    "T5_1_predict_urls": ("05_handover", [2]),
    "T5_2_predict_blocks": ("05_handover", [3]),
}


def shoot(item):
    name, (notebook, counters) = item
    nb = nbformat.read(ROOT / "notebooks" / f"{notebook}.ipynb", as_version=4)
    nb.cells = [c for c in nb.cells if c.cell_type == "code" and c.execution_count in counters]
    assert len(nb.cells) == len(counters), name
    html, _ = HTMLExporter(template_name="lab", mathjax_url="", require_js_url="", jquery_url="").from_notebook_node(nb)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page, png = Path(tmp) / "page.html", Path(tmp) / "shot.png"
        page.write_text(html, encoding="utf-8")
        subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp}/profile",
                        "--force-device-scale-factor=1.5", "--window-size=1150,3200", f"--screenshot={png}", page.as_uri()],
                       check=True, capture_output=True, timeout=90)
        image = Image.open(png).convert("RGB")
        background = Image.new("RGB", image.size, image.getpixel((2, image.height - 3)))
        left, top, right, bottom = ImageChops.difference(image, background).getbbox()
        assert bottom < image.height - 5, f"{name}: the cell is taller than the window"
        image.crop((0, max(top - 15, 0), image.width, bottom + 15)).save(OUT / f"{name}.png", optimize=True)
    return name, image.width, bottom - top


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for result in pool.map(shoot, SHOTS.items()):
            print(*result)
