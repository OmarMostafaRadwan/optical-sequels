"""Package the manuscript as an Overleaf project, same layout as the earlier
paper/idea1_overleaf.zip: main.tex, refs.bib, figs/, tables/.

Copies exactly the files main.tex uses (\\input tables, \\includegraphics
figures, the .bib), writes paper/idea1_overleaf_r1/ and
paper/idea1_overleaf_r1.zip, then compiles a fresh copy of the zip
(pdflatex, bibtex, pdflatex x2) to prove it is self-contained.

Run from the repo root:  python paper/idea1/scripts/make_overleaf.py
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


def main():
    tex = (SRC / "main.tex").read_text(encoding="utf-8")
    body = re.sub(r"(?<!\\)%.*", "", tex)
    tables = re.findall(r"\\input\{(tables/[^}]+)\}", body)
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
    files = ["main.tex", "refs.bib"]
    files += [t if t.endswith(".tex") else t + ".tex" for t in tables]
    files += [f"figs/{f}" if f.endswith(".pdf") else f"figs/{f}.pdf" for f in figs]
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
    # self-containment test on a fresh extraction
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
        undef = "undefined" in log and re.search(r"Reference .* undefined|Citation .* undefined", log)
        pages = re.search(r"Output written on main\.pdf \((\d+) pages", log)
        print(f"[overleaf] fresh compile: {len(errs)} error(s), missing files {missing}, "
              f"undefined refs {'yes' if undef else 'no'}, "
              f"{pages.group(1) if pages else '?'} pages")


if __name__ == "__main__":
    main()
