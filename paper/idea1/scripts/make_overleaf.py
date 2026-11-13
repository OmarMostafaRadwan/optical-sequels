"""Package the manuscript as an Overleaf project (Springer Nature template):
main.tex, supplementary.tex, refs.bib, sn-jnl.cls, sn-nature.bst, figs/,
tables/, plus a pre-built supplementary.aux so that Overleaf, which compiles
only main.tex, resolves the Supplementary item numbers (xr).

Writes paper/idea1_overleaf_r1/ and paper/idea1_overleaf_r1.zip, then
compiles a fresh copy of the zip exactly as Overleaf would (main.tex only:
pdflatex, bibtex, pdflatex x2) to prove it is self-contained.

Run from the repo root after build.sh:  python paper/idea1/scripts/make_overleaf.py
"""
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "paper" / "idea1"
DST = ROOT / "paper" / "idea1_overleaf_r1"
ZIP = ROOT / "paper" / "idea1_overleaf_r1.zip"


def deps(texfile):
    body = re.sub(r"(?<!\\)%.*", "", (SRC / texfile).read_text(encoding="utf-8"))
    tables = re.findall(r"\\input\{(tables/[^}]+)\}", body)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
    return ([t if t.endswith(".tex") else t + ".tex" for t in tables]
            + [f"figs/{f}" if f.endswith(".pdf") else f"figs/{f}.pdf" for f in figs])


def main():
    files = ["main.tex", "supplementary.tex", "supplementary.aux", "refs.bib",
             "sn-jnl.cls", "sn-nature.bst"]
    files += deps("main.tex") + deps("supplementary.tex")
    files = list(dict.fromkeys(files))
    if DST.exists():
        shutil.rmtree(DST)
    for f in files:
        (DST / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / f, DST / f)
    ZIP.unlink(missing_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            z.write(DST / f, f)
    print(f"[overleaf] {len(files)} files -> {DST.name}/ and {ZIP.name}")
    with tempfile.TemporaryDirectory() as td:
        zipfile.ZipFile(ZIP).extractall(td)
        for cmd in (["pdflatex", "-interaction=nonstopmode", "main.tex"],
                    ["bibtex", "main"],
                    ["pdflatex", "-interaction=nonstopmode", "main.tex"],
                    ["pdflatex", "-interaction=nonstopmode", "main.tex"]):
            subprocess.run(cmd, cwd=td, capture_output=True)
        log = Path(td, "main.log").read_text(encoding="utf-8", errors="replace")
        errs = re.findall(r"^! .*$", log, re.M)
        missing = re.findall(r"File `([^']+)' not found", log)
        undef = re.findall(r"(?:Reference|Citation) `([^']+)' on page \d+ undefined", log)
        pages = re.search(r"Output written on main\.pdf \((\d+) pages", log)
        print(f"[overleaf] fresh compile of main.tex: {len(errs)} error(s), "
              f"missing files {missing}, undefined refs {sorted(set(undef))}, "
              f"{pages.group(1) if pages else '?'} pages")


if __name__ == "__main__":
    main()
