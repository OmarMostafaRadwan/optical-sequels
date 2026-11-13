"""Build main_diff.tex/pdf: latexdiff of the submitted flat manuscript
(paper/idea1/diff/main_submitted_flat.tex, = idea1_flat_submission.zip) against
the revised main.tex, with mechanical post-fixes that only affect markup:

  1. the author block is taken verbatim from main.tex (its only change is line
     breaks; latexdiff's markup of those breaks does not compile in \\author);
  2. PDF bookmark strings ignore \\DIFadd/\\DIFdel;
  3. deleted displayed equations are dropped from the markup (the submitted
     Eq. 1 is quoted in REVISION_LOG.md).

Run from paper/idea1:  python scripts/make_diff.py
"""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OLD = HERE / "diff" / "main_submitted_flat.tex"
NEW = HERE / "main.tex"
OUT = HERE / "main_diff.tex"


def run(cmd):
    return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def main():
    # The author list is unchanged; only its template markup changed (IEEE
    # \author{...} -> Springer Nature \author/\affil). Remove the old block
    # from the comparison copy so the authors are not shown as deleted.
    old = OLD.read_text(encoding="utf-8")
    a = old.index("\\author{")
    b = old.index("\\maketitle", a)
    old = old[:a] + old[b:]
    # same structure as the template: \abstract{...} before \maketitle
    i = old.index("\\begin{abstract}")
    j = old.index("\\end{abstract}") + len("\\end{abstract}")
    abs_txt = old[i + len("\\begin{abstract}"):j - len("\\end{abstract}")].strip()
    old = old[:i] + old[j:]
    m = old.index("\\maketitle")
    old = old[:m] + "\\abstract{" + abs_txt + "}\n\n" + old[m:]
    cmp_old = HERE / "diff" / "main_submitted_cmp.tex"
    cmp_old.write_text(old, encoding="utf-8", newline="\n")
    r = run(["latexdiff-so", "--flatten", "--math-markup=0", "--type=CFONT",
             "--append-textcmd=abstract",
             "--config=PICTUREENV=(?:picture|DIFnomarkup|table|tabular|figure|IEEEkeywords)[\\w\\d*@]*",
             str(cmp_old.relative_to(HERE)), "main.tex"])
    d = r.stdout
    new = NEW.read_text(encoding="utf-8")
    if "\\date{}" in new:      # only needed when the author block was re-broken
        author = new[new.index("\\author{"):new.index("\\date{}")].rstrip()
        i = d.index("\\author{")
        end = "moataz.elsherbiny@eng.bnu.edu.eg}"
        j = d.index(end, i) + len(end)
        d = d[:i] + author + d[j:]
    # 4. bibliography: the revised list verbatim (style changed IEEE -> Nature;
    #    reference changes are listed in REVISION_LOG.md)
    bbl = (HERE / "main.bbl").read_text(encoding="utf-8")
    a = d.find("\\begin{thebibliography}")
    if a < 0:
        a = d.find("\\DIFdelbegin \\begin{thebibliography}")
    b = d.rfind("\\end{thebibliography}")
    if a >= 0 and b > a:
        # widen to the enclosing DIF markers on either side, if any
        d = d[:a] + bbl + d[b + len("\\end{thebibliography}"):]
    d = d.replace("\\begin{document}",
                  "\\pdfstringdefDisableCommands{\\def\\DIFadd#1{#1}\\def\\DIFdel#1{#1}"
                  "\\def\\DIFaddbegin{}\\def\\DIFaddend{}\\def\\DIFdelbegin{}\\def\\DIFdelend{}}\n"
                  "\\begin{document}", 1)
    OUT.write_text(d, encoding="utf-8", newline="\n")
    for f in ("main_diff.aux", "main_diff.bbl"):
        (HERE / f).unlink(missing_ok=True)
    for cmd in (["pdflatex", "-interaction=nonstopmode", "main_diff.tex"],
                ["bibtex", "main_diff"],
                ["pdflatex", "-interaction=nonstopmode", "main_diff.tex"],
                ["pdflatex", "-interaction=nonstopmode", "main_diff.tex"]):
        run(cmd)
    log = (HERE / "main_diff.log").read_text(encoding="utf-8", errors="replace")
    errs = re.findall(r"^! .*$", log, re.M)
    lines = re.findall(r"^l\.(\d+)", log, re.M)
    print(f"[diff] {len(errs)} error(s); lines {sorted(set(lines), key=int)[:20]}")
    for e in sorted(set(errs)):
        print("  ", e)


if __name__ == "__main__":
    main()
