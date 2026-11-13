#!/usr/bin/env sh
# Build the R1 manuscript (IEEEtran, supplementary material as appendix).
# Run from paper/idea1.
set -e
python ../../paper/idea1/scripts/tables_r1.py
rm -f main.aux main.bbl
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
grep -E "^!|undefined|Overfull" main.log || echo "[build] clean"
grep -h "Output written" main.log
