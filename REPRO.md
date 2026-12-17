# REPRO — reproducing the manuscript

Paper: *Conformal prediction and risk-controlled alarm thresholds for optical
soft-failure warnings: lightpath recurrence and sample-size limits on a
simulator benchmark*. Release tag `paper-resubmission-1`. (The earlier
version, *Conformal uncertainty quantification, entity recurrence and the data
cost of certified actuation in optical soft-failure prediction*, is tag
`paper-revision-r1`.)

**Primary protocol:** the lightpath-grouped split
(`splits/split_grouped_seed42.json`, 492/113/151 lightpaths =
1,968/452/604 trajectories). The trajectory-level split
(`splits/split_seed42.json`, flag `--oldsplit`) is used only for the bridge
comparison in Table 1.

## Environment used

| Item | Version |
|---|---|
| OS | Windows 11 Pro |
| Python | 3.12.10 |
| numpy / pandas / scipy | 2.4.6 / 3.0.3 / 1.18.0 |
| scikit-learn | 1.9.0 |
| xgboost | 3.3.0 (`device="cuda"`, `tree_method="hist"`) |
| matplotlib | 3.11.0 |
| GPU | NVIDIA GeForce RTX 4060 (driver 616.92) |
| LaTeX | MiKTeX 25.12 (pdflatex, bibtex, latexdiff-so) |

XGBoost quantile heads run on CUDA. On a CPU-only machine, set `device="cpu"`
in `idea1_conformal/conformal.py`, `_stageb.py` and `_r1_cache.py`. GPU and CPU
histograms can differ in the last digits, so the seed-42 reproduction
assertions below may then fail.

## Data

Put `Lightpath_756_label_4_QoT_dataset_train_900.txt` from Mendeley Data
(DOI 10.17632/y3pspy7j83.1, version 1) in `data/mendeley/`. Then check the
layout with `python -m common.data_loader --check`.

## Commands

Run from the repo root.

```sh
# 1. frozen experiments (results-freeze-v5 content; grouped split)
for e in e1.1 e1.2 e1.3 e1.4 e1.5 e1.6 e1.7 e1.8 e1.8b e1.9 e1.10 e1.11 \
         e1.12 e1.13 e1.14 e1.15 e1.17 width_by_ttf; do
  python -m idea1_conformal.experiments $e
done
python -m idea1_conformal.experiments e1.1 --oldsplit       # Table 1 bridge row

# 2. R1: one fit per resplit, cached (about 3 h on the hardware above).
#    Each refit raises unless it reproduces results/e1.15 for that resplit.
python -m idea1_conformal._r1_cache --splits 42-66 --model-seeds 0 --class-clf
python -m idea1_conformal._r1_cache --splits 42 --model-seeds 1-4 --no-arrays

# 3. R1 analyses (no refitting; seed-42 reproduction asserted)
python -m idea1_conformal._r1_analyses ea eb ec ed ee ef eg ei ed_paired lpb_mondrian
python -m idea1_conformal._r1_recurrence
python -m idea1_conformal._r1_baselines ["<predecessor project dir>"]
python -m idea1_conformal._r1_leakage    # 25 trajectory-level RF fits (about 2.2 h)
python -m idea1_conformal._r1_extra      # RF-score CRC mean; split-42 position
python -m idea1_conformal._r2_extra      # no refit: baseline matching, denominators,
                                         # warnings over all failures, MAE before failure
python -m idea1_conformal._r2_refits     # one RF fit + E1.9 CQR fits (reproduction asserted):
                                         # RF MAE before failure (trajectory-level), shift before failure

# 4. tables, figures, PDFs
python paper/idea1/scripts/tables_r1.py
python paper/idea1/figs/make_figs.py
cd paper/idea1 && sh build.sh && cd ../..
python paper/idea1/scripts/make_supplementary.py --check   # SI numbers cited in main.tex
python paper/idea1/scripts/make_overleaf.py   # Springer Nature zip, compile-tested without .aux
PYTHONPATH=paper/idea1/scripts python paper/idea1/scripts/make_ieee.py   # IEEEtran version

# 5. numerical-consistency check (prose vs JSON)
python paper/idea1/scripts/check_numbers_r1.py paper/idea1/main.tex
```

`_r1_baselines` step (a) has an optional argument: the directory holding the
predecessor's `03_train_and_evaluate_real.py` and its saved test arrays. These
are not part of this repository. Without it, the script uses the verbatim copy
of the three baseline functions in `_r1_baselines.py` for the old-split and
grouped-split rows, and keeps the recorded step-(a) results.

## Manuscript item → result file → command

| Item | Result JSON(s) | Producer |
|---|---|---|
| Table 1 | `e1.1`, `e1.1_oldsplit`, `r1_ei_baselines`, `r2_extra`, `r2_refits` | experiments e1.1 [--oldsplit]; `_r1_baselines`; `_r2_extra`; `_r2_refits` |
| Table 2 | `r1_ea`, `r1_eg` | `_r1_analyses ea eg` |
| Table 3 | `r1_ed`, `r1_ed_paired` | `_r1_analyses ed ed_paired` |
| Table 4 | `r1_ec` | `_r1_analyses ec` |
| Figure 1 | (layout only) | `make_figs.f0` |
| Figure 2 | raw data (fingerprint); `r1_recurrence` (annotations) | `make_figs.f9` |
| Figure 3 | `width_by_ttf` | `make_figs.f3` |
| Figure 4 | `r1_ed` | `make_figs.f2` |
| Recurrence numbers (368×, 94.0%, 302, …) | `r1_recurrence` | `_r1_recurrence` |
| Leakage cost (12.6% over 625 pairs) | `r1_leakage` | `_r1_leakage` |
| RF-score CRC mean; split-42 position | `r1_extra` | `_r1_extra` |
| Baseline matching (70 of 568), FMR denominators, warnings over all failures, MAE before failure | `r2_extra` | `_r2_extra` |
| RF MAE before failure (trajectory-level split); shift coverage before failure | `r2_refits` | `_r2_refits` |
| Supp. Fig. S1 | `e1.12` | `make_figs.f1` |
| Supp. Table S1 | `r1_ea` | `_r1_analyses ea` |
| Supp. Table S2 | `r1_eb` | `_r1_analyses eb` |
| Supp. Tables S3–S4 | `r1_eg` | `_r1_analyses eg` |
| Supp. Table S5 | `r1_lpb_mondrian` | `_r1_analyses lpb_mondrian` |
| Supp. Table S6, Fig. S2 | `e1.10`, `e1.15`, `e1.13` | experiments e1.10, e1.15, e1.13 |
| Supp. Table S7 | `e1.14`, `e1.7`, `r1_ed`, `r1_ee` | experiments; `_r1_analyses ed ee` |
| Supp. Table S8, Fig. S3 | `r1_ef`, `r2_extra` | `_r1_analyses ef`; `_r2_extra` |
| Supp. Table S9 | `e1.9`, `r2_refits` | experiments e1.9; `_r2_refits` |
| Supp. Table S10 | `e1.17` | experiments e1.17 |
| Supp. Table S11 | `e1.11`, `e1.4` | experiments e1.11, e1.4 |
| Supp. Table S12 | `r1_ee` | `_r1_analyses ee` |

Every R1 and R2 JSON records `split`, `split_seeds`, `model_seed`, `protocol` and
`git_commit`.

## Two kinds of checks

**Numerical-consistency checks** confirm that what is written matches what is
stored. They do not test whether a procedure is scientifically appropriate.
- `scripts/check_numbers_r1.py`: every number in the manuscript prose
  appears in a result JSON at the precision written. Protocol constants and
  JSON-derived quantities are listed in the script.
- Tables are generated from JSON by `tables_r1.py`, never typed.

**Procedure checks** assert properties of the computation itself:
- `_stageb.py` (E1.15) raises if the seed-42 member of the 25 resplits does
  not reproduce the frozen E1.7/E1.10/E1.14 rows.
- `_r1_cache.py` raises unless each of the 25 refits reproduces its
  `results/e1.15` per-resplit rows. At seed 42 it also raises unless the
  cached Treatment-A heads rebuild `TwoStageCQR.predict_interval`.
- `_r1_analyses.py` raises unless its re-derived seed-42 quantities equal the
  frozen JSONs: E1.4, E1.5, E1.6, E1.12, E1.15 rows, E1.8b/E1.14 cells, and the
  Bonferroni bound.
- `_r1_baselines.py` raises unless the predecessor's baseline functions are
  textually identical to the vendored copy and reproduce its published MAEs.

## Prespecified analysis choices

The horizons c0 of the lower prediction bound (60, 120, 300 s; primary
120 s), the selection rule of the selection-aware deployment, the tuned
uncertified threshold and the dependence-aware interval method are stated in
the docstring of `idea1_conformal/_r1_analyses.py` (section "PRESPECIFIED
CHOICES") and, for c0, as `LPB_C0S` in `idea1_conformal/_r1_cache.py`. Both
files first entered the repository in commit
`6078f95a23ef851e8f1bc2653809dfdba7a2dd4b` (2026-11-13 13:25:21 +02:00).
Every R1 result JSON records in `git_commit` the commit it was produced from;
the interval, selection, gate and alarm-time results (`r1_ea`, `r1_ec`,
`r1_ed`, `r1_ef`) record this commit.
