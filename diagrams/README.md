# Workshop diagrams

The talk uses 42 original TikZ illustrations. Each drawing is keyed to its position in the original 118-slide editor version. Pages 7, 16, 17 and 31 replace the native block arrows. Pages 32–63 illustrate objectives with the same blue star. Page 93 is a skipped teaching reference.

Run from this directory with Python 3, TeX Live (TikZ, standalone, amsmath, Latin Modern) and Poppler installed.

```bash
python draw.py
python concepts.py
```

Edit the matching `add(page, width, height, ...)` block in [draw.py](draw.py). The common preamble defines the motif, palette, lettering and connectors. The build directory contains standalone LaTeX sources, vector PDFs and 260 dpi PNGs for Slides. The individual diagrams are schematic explanations, including the example token IDs, vectors and feature matrices. No plotted benchmark values come from these drawings.

The second command adds 26 explanations in [concepts.py](concepts.py). For example, c23 shows data parallelism and c23b shows how to split training state or computation. The letter b marks a follow-up slide. The expanded talk contains 94 presented slides and 30 hidden references. The six new slides follow the original pages 6, 8, 23, 68, 72 and 82. The physical star and the camera and gripper concept images are separate from the diagrams.
