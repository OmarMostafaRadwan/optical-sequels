# FROZEN_NUMBERS v3 — Idea 1, concern-3 remediation (leakage-free grouped split)

## v4 addendum (tag `results-freeze-v4`, 2026-07-12) — E1.14 CRC recovery, additive only

**Verdict: CRC PARTIALLY RESCUES** — the certified gate, not the lead-time
guarantee. Source: results/e1.14/result.json (grouped split; every v3 number
below is unchanged).

CRC condition (k+1)/(n+1) ≤ α_risk (bounded monotone loss, B=1;
`censored.crc_lambda`). Guarantee: **E[FMR] ≤ α_risk in expectation over
calibration+test draws — NOT high-probability** (contrast LTT's
P(FMR ≤ α) ≥ 0.95). Tolerated val false migrations at n=113: k ≤ 10/4/0 at
α = 0.10/0.05/0.01 (LTT: ~5/~1/never).

| q | α_risk | CRC λ (LTT λ) | miss (LTT miss) | lead s (LTT) | test FMR-lp |
|---|---|---|---|---|---|
| 0.25 | 0.01 | NO (NO) | — | — | — |
| 0.25 | 0.05 | 15 (NO) | 0.305 (—) | 29.0 | 0.033 |
| 0.25 | 0.10 | **55** (15) | **0.135** (0.305) | **79.4** (29.0) | **0.139** |
| 0.50 | 0.01 | NO (NO) | — | — | — |
| 0.50 | 0.05 | 25 (10) | 0.355 (0.720) | 27.6 (21.0) | 0.033 |
| 0.50 | 0.10 | **75** (25) | **0.135** (0.355) | **73.5** (27.6) | **0.139** |
| 0.75 | 0.01 | **10** (NO) | 0.940 (—) | 13.8 | 0.007 |
| 0.75 | 0.05 | 40 (25) | 0.380 (0.645) | 29.5 (24.3) | 0.026 |
| 0.75 | 0.10 | **110** (40) | **0.135** (0.380) | **73.6** (29.5) | **0.139** |

Fixed rule: miss 0.135, lead 60.5 s. **All three CRC α=0.10 cells MATCH the
fixed rule's miss exactly (0.135, same 173 catches) and BEAT its lead
(73.5–79.4 vs 60.5 s), frac lead > 6.7 s = 0.994.** Honest caveats, print
them together: (1) semantics — expectation-level only; (2) the realized test
lightpath-FMR at those cells is 0.139 > 0.10 in this draw (n=151, 95%
sampling CI ≈ [0.08, 0.20]) — consistent with E[FMR] ≤ 0.10 and a live
illustration of what expectation certification does not promise
per-deployment. α=0.01 becomes feasible (q=0.75, λ=10, k=0; needs n ≥ 99,
since ⌊0.01·(99+1)⌋ − 1 = 0)
but useless (miss 0.94).

**E1.8b-CRC rerun at (q=0.25, α=0.10) — lead-time guarantee NOT rescued:**
V1 = 56 lightpaths → CRC λ=15 (k ≤ 4) → gate reverts to miss 0.305; LB
median 0.0, **frac caught > 6.7 s = 3.6%** (leaky v2: 90.8%; v3 LTT: 0.0%);
LB coverage 0.966 ≥ 0.90 (valid, vacuous). At n=113 lightpaths one can
afford a usable expectation-certified gate OR the V1/V2 split an
alarm-moment bound needs — not both.

---

**Freeze tag:** `results-freeze-v3` (2026-07-12). Supersedes v1/v2, whose
numbers were computed on the trajectory-level split `split_seed42.json` and
are invalidated by the lightpath-recurrence finding (see HANDOFF_STATE.md
unfreeze). Every number below is copied from a `results/<exp>/result.json`
carrying `"split": "split_grouped_seed42.json"` (verified), except the E1.1
comparability bridge, which carries `"split": "split_seed42.json"`.

**Protocol change (why v3 exists).** The benchmark instantiates the same 756
lightpaths once per class (quadruple 4k..4k+3 = one lightpath, class =
trajectory_id mod 4). v1/v2 split at the trajectory level, so the same
physical lightpath appeared on both sides of the train/test wall (94% of test
trajectories had a training sibling). v3:
- splits at the lightpath-quadruple level (`split_grouped_seed42.json`,
  492/113/151 lightpaths = 1968/452/604 trajectories, zero lightpath leakage);
- draws ONE trajectory per calibration lightpath for conformal calibration
  (primary; all-trajectory reported as robustness);
- counts LTT false migrations per lightpath (one Bernoulli per val lightpath);
- splits E1.8b V1/V2 by lightpath, one alarm score per failing lightpath;
- bootstraps lightpaths, not trajectories.
τ=900, α=0.10, 10 tree seeds, XGBoost-CUDA CQR. Conventions otherwise frozen.

---

## Headline: what survives, what does not

| contribution | v1/v2 (leaky) | v3 (leakage-free) | verdict |
|---|---|---|---|
| Novelty #1 — conformal UQ / valid intervals | valid | **valid** | **SURVIVES** |
| Novelty #2 — certified actuation beats fixed rule | α=0.10 cells beat fixed on miss & lead | **no certified cell beats fixed rule** | **FAILS** |
| Novelty #3 — guaranteed lead > 6.7 s budget | 90.8% of caught | **0.0% at every certifiable cell** | **FAILS** |

Root cause: honest per-lightpath calibration provides 113 validation
lightpaths (56 at E1.8b V1) vs the 302 "stable trajectories" the leaky split
counted as independent Bernoullis. The overcount was recurrence inflation.
With honest counts, LTT certification forces the gate λ down to 10–40, which
fires too late → high miss (#2) and a collapsed lower quantile → vacuous lead
bound (#3). The sample-size arithmetic narrative strengthens; the actuation
performance headline does not.

---

## §R1 — E1.1 point baseline [results/e1.1, e1.1_oldsplit]

| quantity | old-split bridge | grouped (leakage-free) |
|---|---|---|
| MAE mean (10 seeds) | 78.0439 s | **84.9455 s** |
| 95% seed CI | [77.9924, 78.0953] | [84.8697, 85.0213] |
| RMSE / R² (last seed) | 148.11 / 0.8376 | 174.52 / 0.7861 |
| approaching-only MAE | 110.08 s | 90.26 s |
| censored fraction (test) | 0.6589 | 0.6689 |
| n test samples | 537,560 | 537,560 |

Bridge gate: 78.04 ∈ 73.23 ± 10% = [65.9, 80.6] → PASS (identical to frozen
v1; the predecessor comparability anchor holds). Leakage cost: **+6.90 s
(+8.9%)** MAE on unseen lightpaths — modest, so the predictor generalizes
rather than memorizes plant. The grouped MAE sits above the predecessor gate
by design (harder, leakage-free protocol); the bridge is the comparability
anchor.

## §R2 — Exchangeability motivation & repair [results/e1.2, e1.3, e1.12]

| method | coverage (target 0.90) | mean width | lightpath-clustered 95% CI |
|---|---|---|---|
| E1.2 sample-level (naive) | **0.8972** — under-covers | 526.8 s | [0.8770, 0.9156] (overlaps 0.90) |
| E1.3 trajectory, one-per-lightpath | **0.9850** — valid | 1404.5 s | [0.9715, 0.9952] |
| E1.3 all-trajectory (robustness) | 0.9857 — valid | 1468.5 s | — |

n calibration lightpaths (E1.3 primary) = 113. Motivation survives (naive
under-covers at point estimate; CI overlaps nominal — same honest nuance as
v2); repair valid.

## §R3 — CQR main method [results/e1.4, e1.11, e1.12]

| quantity | value |
|---|---|
| coverage (raw = clipped), 10 seeds | **0.9875** [0.9870, 0.9881] |
| mean clipped width (PAPER NUMBER) | **522.3 s** [519.6, 525.0] |
| all-trajectory robustness | 0.9839 / 505.8 s |
| lightpath-clustered CI | [0.9813, 0.9932] |
| quantile crossing (heads / final) | 2.0e-6 / 0.0 |
| raw quantile heads (E1.11, no conformal) | 0.9705 / 470.6 s |

By-class clipped (last seed): no_failure 1.000 / 393.1 · ecl 1.000 / 393.0 ·
edfa 0.9748 / 580.0 · nli 0.9780 / 734.4 (median 900 cap). Valid + adaptive.

## §R4 — Censoring treatments & Mondrian [results/e1.5, e1.6]

| E1.5 treatment | coverage | mean clipped width | median |
|---|---|---|---|
| A: two-stage cap-aware | 0.9818 | 325.6 s | 88.1 s |
| B: interval-censored | 0.9878 | 524.4 s | 600.2 s |

Stage-1 routing error 0.1167 (three-route design absorbs it). Both valid;
robustness all-trajectory A 0.9818 / B 0.9838.

E1.6 Mondrian per-class: no_failure 1.000 / 326.7 · ecl 1.000 / 326.6 · edfa
0.9781 / 590.3 · nli 0.9844 / 744.2 · overall 0.9906 / 497.0. All ≥ 0.90;
crossing 0.

## §R5 — Certified actuation (NOVELTY #2 — FAILS) [results/e1.7, e1.10, e1.13]

LTT unit = one Bernoulli per val lightpath; n = 113;
min certifiable bound at zero false migrations = 1 − 0.05^(1/113) = **0.0262**
(so α_risk = 0.01 is never certifiable — would need n ≥ 299 lightpaths;
1 − 0.05^(1/298) = 0.010002 > 0.01, 1 − 0.05^(1/299) = 0.009969).

E1.10 frontier (q × α_risk); operating chars are test-set; FMR is
lightpath-level; fixed 60-s rule: **miss 0.135, lead 60.46 s**:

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

`cells_matching_fixed_missrate = []`. **No certified cell beats the fixed
rule.** Best certified (q=0.25, α=0.10): miss 0.305 vs 0.135 (~2.3× worse),
lead 29.0 vs 60.5. (v1/v2: α=0.10 cells beat the fixed rule on both axes,
miss 0.087 / lead 82–87 s.)

Bonferroni over the 9-cell grid [results/e1.10/bonferroni_addendum.json]:
best cell marginal bound 0.0792 → Bonferroni (δ=0.05/9) **0.1061 > 0.10**.

E1.13 fixed-rule sweep: `consistency_lambda60_matches_e1_7 = True`; fixed-rule
miss floor ≈ 0.135.

## §R6 — Guaranteed lead time (NOVELTY #3 — FAILS) [results/e1.8, e1.8b]

E1.8 symmetric bound: vacuous (guaranteed lead 0.0 everywhere), as intended.

E1.8b alarm-moment one-sided bound; V1 gate uses 56 lightpaths
(min bound 1 − 0.05^(1/56) = 0.0521):

| cell (q, α_risk) | certifiable | λ | LB coverage | frac caught > 6.7 s |
|---|---|---|---|---|
| 0.50, 0.05 | **NO** (min bound 0.052 > 0.05) | — | — | — |
| 0.25, 0.10 | **NO** (q=0.25 too aggressive at 56 lps) | — | — | — |
| 0.50, 0.10 | yes | 10 | 1.000 | **0.000** |
| 0.75, 0.10 | yes | 25 | 0.991 | **0.000** |

The old recommended cell (q=0.25, α=0.10) is no longer certifiable. Every
certifiable cell: **0.0% of caught failures clear the 6.7 s budget** (v1/v2:
90.8%). Bound valid but vacuous — the gate–bound coupling the paper named as a
corner case is now dominant (raw q_lo at alarm moments: median 0.0, mean
−0.95).

## §R7 — Shift stress test [results/e1.9]

| direction | raw | clipped | approaching-only |
|---|---|---|---|
| benchmark in-domain | 0.9878 | 0.9878 | 0.9632 |
| benchmark → synth | 0.2686 | 0.7846 | 0.5246 |
| synth in-domain | 0.9953 | 0.9953 | 0.9895 |
| synth → benchmark | 0.2830 | 0.2830 | 0.8547 |

Cross-domain collapse narrative holds (unchanged from v1/v2).

## §R8 — Interval geometry / composition [results/width_by_ttf]

Quantile crossing 0. Marginal width edfa 577.4 / nli 733.9; counterfactual
reweighting flips the sign (edfa@nli-mix 735.5, nli@edfa-mix 577.5) →
composition effect confirmed; conditionally EDFA is the harder/wider class.

## Provenance / reproducibility

- Dataset: Ghosh & Adhya, Mendeley DOI 10.17632/y3pspy7j83.1 (CC BY 4.0),
  `..._train_900.txt` only. Grouped split persisted at
  `splits/split_grouped_seed42.json` (frozen). Old split
  `splits/split_seed42.json` retained solely as the E1.1 bridge.
- Every value here is machine-generated; the paper's tables regenerate from
  these JSONs via `paper/idea1/scripts/tables.py`, figures via
  `paper/idea1/figs/make_figs.py`.
- Compute note: RF experiments (E1.1/E1.2/E1.3) are sklearn RandomForest
  (CPU, ~1 h each at 10 seeds) — kept identical to the predecessor for
  comparability; CQR/gate quantiles are XGBoost-CUDA.
