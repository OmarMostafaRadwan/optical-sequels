"""IEEE two-column (IEEEtran) version of the current manuscript.

The Springer Nature main.tex stays the source of truth: this script converts
it mechanically (preamble, author block, figure widths, back matter, citation
style) so that the two versions always carry identical text and numbers.

Writes paper/idea1/main_ieee.tex, compiles it, and packages an Overleaf zip
paper/idea1_ieee_r1.zip (main.tex = the IEEE version) with comments stripped.

Run from the repo root after build.sh:  python paper/idea1/scripts/make_ieee.py
"""
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from make_overleaf import clean, deps

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "paper" / "idea1"
OUT = SRC / "main_ieee.tex"
DST = ROOT / "paper" / "idea1_ieee"
ZIP = ROOT / "paper" / "idea1_ieee.zip"

PREAMBLE = r"""\documentclass[journal]{IEEEtran}

\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{xcolor}
\usepackage{adjustbox}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}

\graphicspath{{figs/}}
\newcommand{\linelabel}[1]{}
\newcommand{\citenum}[1]{\cite{#1}}
\providecommand{\doi}[1]{\url{https://doi.org/#1}}

\begin{document}

\title{TITLE}

\author{Ola~Mohammed~Ali\textsuperscript{1},
Omar~Mostafa~A.~Radwan\textsuperscript{1},
Ali~Mostafa~A.~Radwan\textsuperscript{1},
and M.~M.~Elsherbini\textsuperscript{2,3,*}

\vspace{0.3cm}

\textsuperscript{1}Department of Electrical Engineering,
Egyptian Academy for Engineering and Advanced Technology (EAEAT), Cairo, Egypt\\
\textsuperscript{2}Department of Electrical Engineering,
Shoubra Faculty of Engineering, Benha University, Egypt\\
\textsuperscript{3}Communication systems Engineering Program,
Benha National University, Egypt\\
ola.m@eaeat.edu.eg, omar12mos12radwan@gmail.com, alimosamin@gmail.com\\
\textsuperscript{*}Corresponding author: motaz.ali@feng.bu.edu.eg,
moataz.elsherbiny@eng.bnu.edu.eg}

\maketitle

\begin{abstract}
ABSTRACT
\end{abstract}

\begin{IEEEkeywords}
optical transport networks, soft-failure prediction, conformal prediction,
conformal risk control, censored regression, data leakage, infrastructure as
code.
\end{IEEEkeywords}
"""


def convert(tex: str) -> str:
    title = re.search(r"\\title\[[^\]]*\]\{(.*?)\}\n", tex).group(1)
    abstract = re.search(r"\\abstract\{(.*?)\}\n\n\\maketitle", tex, re.S).group(1)
    body = tex[tex.index("\\linenumbers") + len("\\linenumbers"):]
    out = PREAMBLE.replace("TITLE", title).replace("ABSTRACT", abstract.strip()) + body
    # "ref.~\citenum{x}" reads as "[4]" in IEEE style.
    out = re.sub(r"ref\.~\\citenum\{([^}]+)\}", r"\\cite{\1}", out)
    # Figures: full-width figures span both columns; narrow ones fit one column.
    out = re.sub(r"\\begin\{figure\}(\[[^\]]*\])\n\\centering\n\\includegraphics\[width=\\textwidth\]"
                 r"(\{[^}]+\})(.*?)\\end\{figure\}",
                 r"\\begin{figure*}\1\n\\centering\n\\includegraphics[width=\\textwidth]\2\3\\end{figure*}",
                 out, flags=re.S)
    out = re.sub(r"\\includegraphics\[width=0\.\d+\\textwidth\]", r"\\includegraphics[width=\\columnwidth]", out)
    out = out.replace("\\backmatter\n", "")
    out = re.sub(r"\\bmhead\{([^}]+)\}", r"\\section*{\1}", out)
    out = out.replace("\\bibliography{refs}", "\\bibliographystyle{IEEEtran}\n\\bibliography{refs}")
    out = re.sub(r"(?m)^%.*\n", "", out)
    leftovers = re.findall(r"\\(bmhead|fnm|sur|affil|orgdiv|linenumbers|backmatter)\b", out)
    if leftovers:
        raise SystemExit(f"[ieee] unconverted Springer commands: {sorted(set(leftovers))}")
    return out


def compile_(cwd, name):
    for cmd in (["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], ["bibtex", name],
                ["pdflatex", "-interaction=nonstopmode", f"{name}.tex"],
                ["pdflatex", "-interaction=nonstopmode", f"{name}.tex"]):
        subprocess.run(cmd, cwd=cwd, capture_output=True)
    log = Path(cwd, f"{name}.log").read_text(encoding="utf-8", errors="replace")
    errs = re.findall(r"^! .*$", log, re.M)
    undef = sorted(set(re.findall(r"(?:Reference|Citation) `([^']+)' on page \d+ undefined", log)))
    pages = re.search(rf"Output written on {name}\.pdf \((\d+) pages", log)
    print(f"[ieee] {cwd.name}/{name}.tex: {len(errs)} error(s) {errs[:3]}, undefined {undef}, "
          f"{pages.group(1) if pages else '?'} pages")


def main():
    OUT.write_text(convert((SRC / "main.tex").read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    compile_(SRC, "main_ieee")
    files = ["refs.bib"] + deps("main.tex")
    files = list(dict.fromkeys(files))
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    shutil.copy2(OUT, DST / "main.tex")
    for f in files:
        (DST / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / f, DST / f)
        clean(DST / f)
    ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(["main.tex"] + files):
            z.write(DST / f, f)
    with tempfile.TemporaryDirectory() as td:
        zipfile.ZipFile(ZIP).extractall(td)
        compile_(Path(td), "main")
    print(f"[ieee] {len(files) + 1} files -> {ZIP.name}")


if __name__ == "__main__":
    main()
