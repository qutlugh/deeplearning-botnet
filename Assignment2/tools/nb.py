"""Tiny helper to build notebooks from (kind, source) pairs."""
import nbformat as nbf


def build(cells, path):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "dlc-a1", "display_name": "Python 3.12 (dlc-a1)", "language": "python"}
    for kind, src in cells:
        src = src.strip("\n")
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    nbf.write(nb, path)
