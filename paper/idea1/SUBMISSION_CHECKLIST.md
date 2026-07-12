# SUBMISSION_CHECKLIST.md — Idea 1 paper (conformal TTF), submission week

Status at `paper-draft-v3`: full draft compiles clean; all numbers frozen
(`results-freeze-v1`/`v2`); the only TODO marker printed in the PDF is the
author-block placeholder. Everything below is deferred to submission week
by design — none of it changes a result.

## (a) Reference [1] — confirm against acceptance records

- [ ] Confirm the author **ordering** of the predecessor entry
      (`predecessor` in `refs.bib`, currently O. M. Ali, A. M. A. Radwan,
      O. M. A. Radwan, M. M. Elsherbini) against the acceptance records.
      O.M.A.R. is an author and will verify.
- [ ] Fill **volume and article number** from the acceptance email
      (article s41598-026-52186-3) into the printed entry.
- [ ] While in `refs.bib`: resolve the two remaining end-page TODOs noted in
      the audit comments (`musumeci2025tutorial`, `cohen2022wireless`).

## (b) Author block in main.tex

- [ ] Author list and ordering (follow the family's decision — plan §8.8;
      never assume).
- [ ] Affiliations.
- [ ] ORCIDs.
- [ ] Corresponding author + email.
- [ ] Acknowledgments (section is currently commented out at the end of
      `main.tex` — restore and fill).

## (c) Port to the JOCN/Optica template

- [ ] Check JOCN's **current** author instructions and template at
      https://opg.optica.org/jocn/ (draft uses IEEEtran two-column, plan
      §8.4 drafting convention only).
- [ ] Port `main.tex` (title block, abstract, section styles, biblio style),
      re-flow figures/tables, re-verify all `\ref`/`\cite` wiring.
- [ ] Re-check figure sizing (column widths differ from IEEEtran) and
      re-run the compile + proofread pass (f) after the port.

## (d) Re-run the literature sweep

- [ ] Search "conformal prediction optical network" on arXiv **and** Google
      Scholar, restricted to anything published after July 2026 (the
      intersection was empty as of 2026-07; conformal methods spread fast —
      plan §8.3).
- [ ] Add any new hit to Related Work (Sec. II) and, if it overlaps a
      contribution claim, adjust the "to our knowledge, first" phrasing
      accordingly.

## (e) Public reproducibility repo

- [ ] Create the public GitHub remote
      (https://github.com/OmarMostafaRadwan/optical-sequels — URL currently
      inferred in main.tex's Data & Code Availability; correct it if the
      remote is named differently).
- [ ] Push with tags `results-freeze-v1` and `results-freeze-v2`.
- [ ] Verify the Data & Code Availability URL **resolves** and the frozen
      splits JSON + one-command figure/table regeneration work from a fresh
      clone (plan §8.5; budget 2–3 days).

## (f) Final compile + proofread

- [ ] Recompile twice (pdflatex → bibtex → pdflatex ×2); zero warnings that
      matter, zero TODO markers in the printed PDF.
- [ ] Full proofread pass (spelling, ref/citation integrity, figure/table
      captions against FROZEN_NUMBERS.md).
- [ ] Final page count and journal length limits check.
