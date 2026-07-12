# Concern-3 Remediation — Full Report and Readings

**Date:** 2026-07-12 · **Freeze:** `results-freeze-v3` (commit `dec0913`, branch `master`)
**Scope:** lightpath-recurrence leakage in the Ghosh–Adhya benchmark; full
re-run of Idea 1 (E1.1–E1.13 + E1.8b + width_by_ttf) on a leakage-free split.
**Status:** experiments complete and frozen; paper prose (`main.tex`)
intentionally UNTOUCHED pending the rescope decision (§8).

Every number here is copied from a committed `results/<exp>/result.json`
(grouped results carry `"split": "split_grouped_seed42.json"`; the E1.1
bridge carries `"split": "split_seed42.json"`). Companion files:
`FROZEN_NUMBERS_v3.md` (canonical numbers), `SESSION_v3_TRAINING_OUTPUTS.md`
(live capture), `HANDOFF_STATE.md` (unfreeze + diagnostic).

---

## 1. The diagnostic (verdict: RECURRENCE)

The raw `train_900.txt` interleaves classes with **period 4**:
`class(trajectory_id) = trajectory_id mod 4`, cycling
(no_failure, ecl, edfa, nli). The consecutive quadruple
**4k, 4k+1, 4k+2, 4k+3 is ONE physical lightpath instantiated once per class.**

Evidence:
- `lp_length_km` is the only per-trajectory constant. All **756/756** quadruples
  share identical length across the four classes (max |diff| = 0); per-class
  sorted length multisets are elementwise identical; 4-way multiset
  intersection 756/756. Lengths: integer, 218–5051 km, only 360 unique values.
- **Leakage channel under OSNR-only features:** length ↔ baseline OSNR
  (mean over t<10) Spearman **−0.9989**, Pearson r² **0.888**. Baseline OSNR is
  a near-noiseless plant fingerprint: within-trajectory early noise 0.0072 dB
  vs between-trajectory spread 2.64 dB (**368×**); co-length trajectories agree
  to 0.0045 dB. So length (not a feature) leaks through the features anyway.
- **Exposure under the OLD split (`split_seed42.json`):** 96.7% of test
  lightpaths also in train; **94.0% of test trajectories have a same-lightpath
  sibling in train** (28.6% have all three); 100% of test lengths appear in train.

Conclusion: v1/v2 results measured generalization to *seen* plant. The
"trajectories are i.i.d." premise behind trajectory-level calibration, LTT
false-migration counting, and the bootstrap was wrong; the i.i.d. unit is the
lightpath quadruple.

## 2. Protocol changes (the fix)

- **Grouped split** `splits/split_grouped_seed42.json` (frozen): sampling unit
  = lightpath quadruple. **492/113/151 lightpaths = 1968/452/604 trajectories;
  verified ZERO lightpath leakage across partitions; perfectly class-balanced.**
- **Conformal calibration** draws ONE trajectory per calibration lightpath
  (primary; i.i.d. scores across lightpaths); all-trajectory reported as
  robustness. Mondrian needs no draw (each class already holds one trajectory
  per lightpath).
- **LTT** counts one false-migration Bernoulli per validation lightpath (alarm
  on any stable sibling); n_stable = # val lightpaths.
- **E1.8b** V1/V2 split at lightpath level; one alarm-moment score per failing
  lightpath (seeded pick when both siblings alarm).
- **Bootstrap** resamples lightpaths, not trajectories.
- Every JSON stamps `split` provenance (freshness guard).
- Old `split_seed42.json` retained ONLY as the E1.1 comparability bridge
  (`--oldsplit`).

Infra fix: background runs hung at 0% CPU from a detached `*>`+`&&` PowerShell
pattern breaking joblib workers; corrected the invocation (a threading-backend
detour was reverted as 10× slower). Pipeline fidelity confirmed: the old-split
E1.1 bridge reproduced frozen v1 exactly, so every delta below is caused by the
split alone.

---

## 3. Readings — old (leaky) vs grouped (honest)

### E1.1 — RF point baseline
| quantity | old-split bridge | grouped |
|---|---|---|
| MAE mean (10 seeds) | 78.0439 s | **84.9455 s** |
| 95% seed CI | [77.9924, 78.0953] | [84.8697, 85.0213] |
| RMSE / R² (last seed) | 148.11 / 0.8376 | 174.52 / 0.7861 |
| approaching-only MAE | 110.08 s | 90.26 s |
| censored fraction (test) | 0.6589 | 0.6689 |
| n test samples | 537,560 | 537,560 |

Bridge gate 78.04 ∈ [65.9, 80.6] → **PASS** (identical to frozen v1). Leakage
cost **+6.90 s (+8.9%)** — modest; predictor generalizes to unseen plant.

### E1.2 / E1.3 — exchangeability motivation & repair
| method | coverage (0.90) | mean width | lightpath-clustered 95% CI |
|---|---|---|---|
| E1.2 sample-level (naive) | **0.8972** — under-covers | 526.8 s | [0.8770, 0.9156] (overlaps 0.90) |
| E1.3 trajectory, one-per-lightpath | **0.9850** — valid | 1404.5 s | [0.9715, 0.9952] |
| E1.3 all-trajectory (robustness) | 0.9857 — valid | 1468.5 s | — |

n calibration lightpaths (E1.3) = 113.

### E1.4 — CQR (main method) + E1.11 (raw heads)
| quantity | value |
|---|---|
| coverage (raw = clipped), 10 seeds | **0.9875** [0.9870, 0.9881] |
| mean clipped width (paper number) | **522.3 s** [519.6, 525.0] |
| all-trajectory robustness | 0.9839 / 505.8 s |
| lightpath-clustered CI | [0.9813, 0.9932] |
| quantile crossing (heads / final) | 2.0e-6 / 0.0 |
| by-class clipped coverage nf/ecl/edfa/nli | 1.000 / 1.000 / 0.9748 / 0.9780 |
| by-class clipped width nf/ecl/edfa/nli | 393.1 / 393.0 / 580.0 / 734.4 s |
| E1.11 raw quantile heads (no conformal) | 0.9705 / 470.6 s |

### E1.5 — censoring treatments
| treatment | coverage | mean clipped width | median | note |
|---|---|---|---|---|
| A: two-stage cap-aware | 0.9818 | 325.6 s | 88.1 s | stage-1 err 0.1167 |
| B: interval-censored | 0.9878 | 524.4 s | 600.2 s | |

Robustness all-trajectory: A 0.9818, B 0.9838.

### E1.6 — Mondrian per-class
| class | coverage | clipped width |
|---|---|---|
| no_failure | 1.000 | 326.7 s |
| ecl | 1.000 | 326.6 s |
| edfa | 0.9781 | 590.3 s |
| nli | 0.9844 | 744.2 s (median 900) |
| overall | 0.9906 | 497.0 s |

Quantile crossing 0. All per-class ≥ 0.90.

### E1.7 — certified actuation (α_risk=0.05, q50 gate)
| quantity | old split | grouped |
|---|---|---|
| LTT unit | 302 stable trajectories | 113 lightpaths |
| certified λ | 40 | **10** |
| fmr_val / fmr_ucb | 0.0265 / 0.0473 | 0.00885 / 0.0413 (certified) |
| certified miss rate | 0.131 | **0.720** |
| certified n_caught | 179 | 56 |
| certified FMR (traj / lightpath) | 0.0352 / — | 0.00495 / 0.00662 |
| fixed-60s miss / lead / FMR(lp) | 0.107 / 54.4 / — | 0.135 / 60.46 / 0.1126 |

### E1.8 / E1.8b — guaranteed lead time
E1.8 symmetric bound: **vacuous** (guaranteed lead 0.0 everywhere), as intended.

E1.8b alarm-moment one-sided bound; V1 gate = 56 lightpaths
(min achievable bound 1 − 0.05^(1/56) = 0.0521):

| cell (q, α_risk) | certifiable | λ | LB coverage | frac caught > 6.7 s |
|---|---|---|---|---|
| 0.50, 0.05 | **NO** (0.052 > 0.05) | — | — | — |
| 0.25, 0.10 (old *recommended*) | **NO** (q=0.25 too aggressive) | — | — | — |
| 0.50, 0.10 | yes | 10 | 1.000 | **0.000** |
| 0.75, 0.10 | yes | 25 | 0.991 | **0.000** |

Old split recommended cell: 90.8% of caught > budget. Grouped: **0.0%** at
every certifiable cell. Diagnostic: raw q_lo at alarm moments median 0.0,
mean −0.95 (collapsed).

### E1.9 — cross-domain shift
| direction | raw | clipped | approaching-only |
|---|---|---|---|
| benchmark in-domain | 0.9878 | 0.9878 | 0.9632 |
| benchmark → synth | 0.2686 | 0.7846 | 0.5246 |
| synth in-domain | 0.9953 | 0.9953 | 0.9895 |
| synth → benchmark | 0.2830 | 0.2830 | 0.8547 |

Collapse narrative unchanged from v1/v2.

### E1.10 — certified frontier (q × α_risk)
n_val_lightpaths = 113; min certifiable bound at zero FMR = **0.0262**
(so α_risk=0.01 never certifiable). Fixed 60-s rule: **miss 0.135, lead 60.46 s**.

| q | α_risk | cert? | λ | miss | lead (s) | FMR(lp) |
|---|---|---|---|---|---|---|
| 0.25 | 0.01 | NO | — | — | — | — |
| 0.25 | 0.05 | NO | — | — | — | — |
| 0.25 | 0.10 | yes | 15 | **0.305** | 29.0 | 0.033 |
| 0.50 | 0.01 | NO | — | — | — | — |
| 0.50 | 0.05 | yes | 10 | 0.720 | 21.0 | 0.007 |
| 0.50 | 0.10 | yes | 25 | 0.355 | 27.6 | 0.033 |
| 0.75 | 0.01 | NO | — | — | — | — |
| 0.75 | 0.05 | yes | 25 | 0.645 | 24.3 | 0.013 |
| 0.75 | 0.10 | yes | 40 | 0.380 | 29.5 | 0.026 |

`cells_matching_fixed_missrate = []`. **No certified cell beats the fixed rule.**
Bonferroni (δ=0.05/9) best-cell bound **0.1061 > 0.10**
[results/e1.10/bonferroni_addendum.json].

### E1.12 / E1.13 / width_by_ttf — diagnostics
- E1.12 lightpath-clustered bootstrap (B=2000, 151 test lightpaths): CIs above;
  E1.8b LB bootstrap skipped (recommended cell non-certifiable — documented).
- E1.13 fixed-rule sweep: `consistency_lambda60_matches_e1_7 = True`; fixed-rule
  miss floor ≈ 0.135.
- width_by_ttf: quantile crossing 0; marginal width edfa 577.4 / nli 733.9;
  counterfactual reweighting flips the sign (edfa@nli-mix 735.5, nli@edfa-mix
  577.5) → composition effect confirmed; conditionally EDFA is the harder class.

---

## 4. Verdict

| contribution | v1/v2 (leaky) | v3 (leakage-free) | verdict |
|---|---|---|---|
| **#1 Conformal UQ / valid intervals** | valid | E1.2 0.897 (under) → E1.3 0.985, E1.4 0.988, E1.5 0.982/0.988, E1.6 ≥0.978 | **SURVIVES** |
| **#2 Certified actuation beats fixed rule** | α=0.10 cells beat fixed | no certified cell beats fixed (best miss 0.305 vs 0.135) | **FAILS** |
| **#3 Guaranteed lead > 6.7 s budget** | 90.8% of caught | 0.0% at every certifiable cell | **FAILS** |

Also surviving: cross-domain shift (E1.9), width composition (width_by_ttf),
raw-vs-conformal contrast (E1.11 vs E1.4).

## 5. Mechanism (single root cause)

Honest per-lightpath calibration yields **113 validation lightpaths (56 at
E1.8b V1)** vs the **302 "stable trajectories"** the leaky split counted as
independent Bernoullis — the surplus was recurrence inflation. Consequences:
- Minimum Clopper–Pearson bound at zero false migrations rises to 0.0262 →
  α_risk=0.01 impossible (needs ≥ 298 lightpaths).
- Certified λ collapses to 10–40. Such tight gates fire only right at failure,
  where the informative lower quantile has already collapsed to ≤ 0 → few
  catches (high miss, #2) and a zero lead-time bound (#3).
- This is the paper's own **gate–bound coupling**, a corner case on the leaky
  split, now DOMINANT.

The LTT sample-size *arithmetic* narrative strengthens; the actuation
*performance* headline does not. **Review concern #3 is fully vindicated.**

## 6. What is frozen / committed (`results-freeze-v3`, `dec0913`)

- All 15 grouped result JSONs + `results/e1.1_oldsplit/` bridge +
  recomputed `results/e1.10/bonferroni_addendum.json`.
- `splits/split_grouped_seed42.json` (frozen).
- Code: `common/splits.py` (grouped splitter), `conformal.py`
  (`one_per_lightpath_mask`), `censored.py` (`fm_counts`, lightpath LTT),
  `experiments.py` (grouped default + `--oldsplit`, clustered protocols,
  provenance stamping).
- Docs: `FROZEN_NUMBERS_v3.md`, `SESSION_v3_TRAINING_OUTPUTS.md`, this report,
  `HANDOFF_STATE.md` unfreeze, `CLAUDE.md` amendment.
- Tables regenerated (all 6); figures F1/F3–F7 regenerated; **F2 skipped**
  (fan-plot premise vacuous — logged as superseded).

## 7. Reproduce

```
# grouped suite (leakage-free) — default
python -m idea1_conformal.experiments all
# old-split E1.1 comparability bridge
python -m idea1_conformal.experiments e1.1 --oldsplit
# regenerate tables + figures
python paper/idea1/scripts/tables.py
python paper/idea1/figs/make_figs.py
```
RF experiments (E1.1/E1.2/E1.3) are sklearn RandomForest (CPU, ~1 h each at 10
seeds; kept identical to the predecessor for comparability). CQR/gate quantiles
are XGBoost-CUDA.

## 7b. E1.14 — CRC recovery experiment (v4 addendum, `results-freeze-v4`)

**Verdict: CRC PARTIALLY RESCUES — the certified gate, not the lead-time
guarantee.** [results/e1.14/result.json, grouped split, additive to v3]

Setup: identical to E1.10 (same gates, same 3×3 grid, same lightpath
Bernoullis); only the calibration inequality changes from LTT's
Clopper–Pearson UCB (P(FMR ≤ α) ≥ 0.95) to CRC's (k+1)/(n+1) ≤ α
(**E[FMR] ≤ α in expectation over calibration+test draws** — Angelopoulos
et al., Conformal Risk Control; derivation in `censored.crc_lambda`).
Tolerated k at n=113: 10/4/0 for α=0.10/0.05/0.01 vs LTT's ~5/~1/never.

Readings (CRC vs v3-LTT in parentheses; fixed rule: miss 0.135, lead 60.5 s):
- α=0.10: λ=55/75/110 (vs 15/25/40) → **miss 0.135 at all three quantiles —
  exactly the fixed rule, same 173 catches — with lead 73.5–79.4 s, BETTER
  than the fixed rule's 60.5 s**; frac lead > 6.7 s = 0.994.
- α=0.05: λ=15/25/40 → miss 0.305/0.355/0.380 (better than LTT's
  —/0.720/0.645 but far from the fixed rule).
- α=0.01: feasible for the first time (q=0.75, λ=10, k=0; needs n > 99,
  we have 113) but operationally useless (miss 0.94).
- **Honest caveats that must travel with the headline:** the guarantee is
  expectation-level, and the realized test lightpath-FMR at the α=0.10
  cells is **0.139 > 0.10** in this single draw (n=151 test lightpaths,
  95% sampling CI ≈ [0.08, 0.20]) — consistent with E[FMR] ≤ 0.10, and a
  live demonstration of what expectation certification does not promise
  per-deployment.

E1.8b protocol rerun at the best CRC cell (q=0.25, α=0.10): the V1/V2
lightpath split leaves 56 lightpaths for the gate → CRC certifies only λ=15
there → miss reverts to 0.305 and the one-sided alarm-moment LB stays
essentially vacuous: LB median 0.0, **frac caught > 6.7 s = 3.6%** (leaky
v2: 90.8%; v3 LTT: 0.0%), LB coverage 0.966 (valid). **Sharp negative
finding: at n=113 lightpaths you can afford a usable expectation-certified
gate OR the V1/V2 split an alarm-moment bound needs — not both.**

Updated verdict table:

| contribution | v3 (LTT, honest split) | v4 (CRC, honest split) |
|---|---|---|
| #2 certified gate vs fixed rule | fails (best miss 0.305) | **matches miss 0.135, beats lead — expectation semantics, realized FMR 0.139 in this draw** |
| #3 guaranteed lead > budget | fails (0.0%) | **still fails (3.6%)** |

Literature anchors added to refs.bib (verified online 2026-07-12, audit
comments in place): kapoor2023leakage (Patterns 4(9):100804),
tampu2022leakage (Sci Data 9:580 — OCT per-subject inflation, arXiv
2202.12267), joeres2025datasail (Nat Commun 16:3337 — DataSAIL).

## 8. Open decision (authorship — prose NOT touched)

The draft cannot keep novelties #2 and #3 as stated. Honest options:
1. **Rescope** — lead with the surviving UQ framework (#1); convert the
   actuation section into a cautionary negative result (certifying autonomous
   actuation needs more independent calibration data than a single benchmark
   provides; recurrence-inflated sample sizes give false certifiability, with
   the exact arithmetic).
2. **Attempt recovery** — relax certification (higher δ / different risk
   metric), pool more calibration data, or hierarchical/lightpath-aware LTT.
3. **Pause for co-authors** — the author team decides direction before rewrite.

Awaiting direction; no prose or figure-reference changes made in the meantime.
