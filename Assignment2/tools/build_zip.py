"""Builds DLC_A2_<TeamName>.zip for Moodle: no datasets, models under 50 MB.

The team name is taken from the name of the report: report/DLC_A2_<TeamName>_report.pdf.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# the PDF with the real team name wins over the draft called TeamName
reports = [f for f in (ROOT / "report").glob("DLC_A2_*_report.pdf") if "TeamName" not in f.name] or list((ROOT / "report").glob("DLC_A2_TeamName_report.pdf"))
assert len(reports) == 1, f"expected one report PDF, found {[f.name for f in reports]}"
name = reports[0].name.removeprefix("DLC_A2_").removesuffix("_report.pdf")
PARTS = ["predict.py", "requirements.txt", "README.md", "redteam_urls.csv", f"report/DLC_A2_{name}_report.pdf",
         "notebooks/*.ipynb", "src/*.py", "models/*.pt", "models/*.joblib",
         "results/tables/*.csv", "results/figures/*.png", "results/predictions/*.csv"]

# collect the files; every pattern must match something
files = []
for pattern in PARTS:
    found = sorted(ROOT.glob(pattern))
    assert found, f"nothing matches {pattern}"
    files += found
models_mb = sum(f.stat().st_size for f in files if f.parent.name == "models") / 1e6
assert models_mb < 50, "the models must stay under 50 MB"

# write the archive
target = ROOT / f"DLC_A2_{name}.zip"
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        # the report goes to the top level, everything else keeps its folder
        z.write(f, f.name if f.suffix == ".pdf" else f.relative_to(ROOT).as_posix())
    z.writestr("data/raw/PUT_DATASETS_HERE.txt", "See README.md, section Datasets.\n")
print(f"{target.name}: {len(files) + 1} files, {target.stat().st_size / 1e6:.1f} MB, models {models_mb:.1f} MB")
