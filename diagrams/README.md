# Workshop diagrams

The talk uses 16 original TikZ illustrations. Each drawing is keyed to its position in the 118-slide editor version. Pages 7, 16, 17 and 31 replace the native block arrows. Pages 32–63 illustrate objectives with the same blue star. Page 93 is a skipped teaching reference.

Run from this directory with Python 3, TeX Live (TikZ, standalone, amsmath, Latin Modern) and Poppler installed.

```bash
python draw.py
```

Edit the matching `add(page, width, height, ...)` block in [draw.py](draw.py). The common preamble defines the motif, palette, lettering and connectors. The build directory contains standalone LaTeX sources, vector PDFs and 260 dpi PNGs for Slides. The individual diagrams are schematic explanations, including the example token IDs, vectors and feature matrices. No plotted benchmark values come from these drawings.
