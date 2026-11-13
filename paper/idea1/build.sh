#!/usr/bin/env sh
# Build the R1 manuscript and Supplementary Information (run from paper/idea1).
set -e
python ../../paper/idea1/scripts/tables_r1.py
pdflatex -interaction=nonstopmode supplementary.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode supplementary.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null
grep -E "^!|undefined|Overfull" main.log supplementary.log || echo "[build] clean"
grep -h "Output written" main.log supplementary.log
