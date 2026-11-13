# REPRO — reproducing the revised manuscript (R1)

Paper: *Conformal Uncertainty Quantification for Optical Soft-Failure
Prediction: Entity Recurrence in a Public Benchmark and the Data Cost of
Certified Actuation* (revision R1). Release tag `paper-revision-r1`; results
tag `results-freeze-v7`.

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
python -m idea1_conformal._r1_analyses ea eb ec ed ee ef eg ei ed_paired
python -m idea1_conformal._r1_recurrence
python -m idea1_conformal._r1_baselines ["<predecessor project dir>"]

# 4. tables, figures, PDFs
python paper/idea1/scripts/tables_r1.py
python paper/idea1/figs/make_figs.py
cd paper/idea1 && sh build.sh && python scripts/make_diff.py && cd ../..
python paper/idea1/scripts/make_overleaf.py   # Overleaf zip (IEEEtran), compile-tested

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
| Table 1 | `e1.1`, `e1.1_oldsplit`, `r1_ei_baselines` | experiments e1.1 [--oldsplit]; `_r1_baselines` |
| Table 2 | `r1_ea`, `r1_eg` | `_r1_analyses ea eg` |
| Table 3 | `r1_ed`, `r1_ed_paired` | `_r1_analyses ed ed_paired` |
| Table 4 | `r1_ec` | `_r1_analyses ec` |
| Figure 1 | (layout only) | `make_figs.f0` |
| Figure 2 | `e1.12` | `make_figs.f1` |
| Figure 3 | `width_by_ttf` | `make_figs.f3` |
| Figure 4 | `r1_ed`; raw data (fingerprint) | `make_figs.f2` |
| Recurrence numbers (368×, 94.0%, 302, …) | `r1_recurrence` | `_r1_recurrence` |
| Supp. Table S1 | `e1.17` | experiments e1.17 |
| Supp. Table S2 | `e1.11`, `e1.4` | experiments e1.11, e1.4 |
| Supp. Table S3 | `r1_eb` | `_r1_analyses eb` |
| Supp. Tables S4–S5, Fig. S1 | `r1_eg`; `e1.6` | `_r1_analyses eg`; experiments e1.6 |
| Supp. Table S6 | `r1_ea` | `_r1_analyses ea` |
| Supp. Table S7, Fig. S2 | `e1.10`, `e1.15`, `e1.13` | experiments e1.10, e1.15, e1.13 |
| Supp. Table S8 | `e1.14`, `e1.7`, `r1_ed`, `r1_ee` | experiments; `_r1_analyses ed ee` |
| Supp. Table S9, Fig. S3 | `r1_ef`; `e1.8`, `e1.8b` | `_r1_analyses ef`; experiments |
| Supp. Table S10 | `r1_ee` | `_r1_analyses ee` |
| Supp. Table S11, Fig. S4 | `e1.9` | experiments e1.9 |

Every R1 JSON records `split`, `split_seeds`, `model_seed`, `protocol` and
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

Prespecified analysis choices (horizons c0, the selection rule, the tuned
threshold, the interval method) are recorded in the docstring of
`_r1_analyses.py`. They were written before the R1 results were computed.
