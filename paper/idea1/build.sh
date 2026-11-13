#!/usr/bin/env sh
# Build the R1 manuscript (Springer Nature template) and the Supplementary
# Information. Run from paper/idea1.
set -e
python ../../paper/idea1/scripts/tables_r1.py
python ../../paper/idea1/scripts/make_supplementary.py
rm -f main.aux main.bbl supplementary.aux
pdflatex -interaction=nonstopmode supplementary.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
bibtex main >/dev/null
pdflatex -interaction=nonstopmode supplementary.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
pdflatex -interaction=nonstopmode main.tex >/dev/null || true
grep -E "^!|undefined|Overfull" main.log supplementary.log || echo "[build] clean"
grep -h "Output written" main.log supplementary.log
