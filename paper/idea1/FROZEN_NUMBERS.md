# FROZEN_NUMBERS — Idea 1 (conformal TTF + risk-controlled orchestration)

## v2 addendum (tag `results-freeze-v2`, 2026-07-12) — additive only

Review-response experiments; every v1 number above/below is unchanged.

| quantity | value | source |
|---|---|---|
| raw quantile-head coverage (10 seeds) | **0.9680** [0.9679, 0.9680] | results/e1.11/result.json |
| raw quantile-head mean clipped width | 462.8 [462.7, 462.9] (CQR costs +29.6 s) | results/e1.11/result.json |
| E1.2 coverage, clustered bootstrap CI | 0.8924 **[0.878, 0.906]** — overlaps 0.90 | results/e1.12/result.json |
| E1.3 coverage, clustered bootstrap CI | 0.9979 [0.997, 0.999] | results/e1.12/result.json |
| E1.4 coverage, clustered bootstrap CI | 0.9839 [0.977, 0.990] | results/e1.12/result.json |
| E1.8b LB coverage (rec. cell), clustered bootstrap CI | 0.9610 [0.932, 0.985] | results/e1.12/result.json |
| fixed-rule sweep at emp. FMR 0.0754 | miss 0.0874, lead 82.1–92.5 s (λ=95–105); certified q=0.50 cell ≡ swept λ=95 | results/e1.13/result.json |
| Bonferroni (δ=0.05/9) bound, rec. cell | 0.0948 → **0.1113 (exceeds 0.10 budget)** | results/e1.10/bonferroni_addendum.json |

Branch decisions taken in the paper text (review-outcome-determining):
M2 → "nominally adequate, no assurance" branch (0.968 ≥ 0.90); M3 →
"dependence-aware CI overlaps nominal, reported transparently" branch;
M4 → certified cells lie ON the swept curve (not above); M6 → Bonferroni
bound EXCEEDS the budget — "does not change any conclusion" NOT claimed;
marginal-vs-simultaneous distinction stated instead.

**Freeze tag:** `results-freeze-v1` (2026-07-12). Every number the paper cites,
traceable to its `results/` JSON. Values shown rounded; the JSON holds full
precision. Convention: coverage/fractions to 3–4 decimals, seconds to 1
decimal. All results: REAL data, frozen split `splits/split_seed42.json`
(1968/452/604 trajectories, seed 42), τ = 900 s, α = 0.10 unless noted.
CQR engine: XGBoost `reg:quantileerror`, CUDA. Widths cited are CLIPPED to
[0, τ] (coverage is provably and empirically unchanged by clipping).

## Provenance

- Dataset: Ghosh & Adhya, Mendeley DOI 10.17632/y3pspy7j83.1 (CC BY 4.0).
  `Lightpath_756_label_4_QoT_dataset_train_900.txt` SHA256 `5f1730d0c0bd8d53…`;
  `..._test_300.txt` SHA256 `f4f96f16e9ea1245…` (first 16 hex; recompute via
  `python -m common.data_loader --check`). Only the train_900 file is used;
  the τ=300 file is an untouched holdout (`load_holdout_300`).
- 3024 trajectories = 756 × 4 classes × 900 samples (2,721,600 rows).
  Post-warm-up (10-lag) rows: 890/trajectory. n_train = 1,747,960;
  n_val = 402,280; n_test = 537,560 samples.
- Predecessor reference numbers (Sci Rep s41598-026-52186-3, via
  `common/config.py::PREDECESSOR`): RF MAE 73.23 s, XGB 72.75 s, censored
  test fraction ≈ 0.64, IaC budget 6.7 s, fixed alarm rule TTF < 60 s with
  persistence 3.

## §Results-1 — Baseline reproduction (sanity gate) [results/e1.1/result.json]

| quantity | value |
|---|---|
| RF MAE, 10 seeds | **78.04 s** (95% CI [77.99, 78.10]) |
| gate | within 73.23 ± 10% = [65.9, 80.6] → **PASS** |
| censored test fraction | **0.6589** (predecessor ≈ 0.64) |
| approaching-only MAE (seed 0) | 110.1 s |
| last-seed RMSE / R² / n | 148.1 s / 0.838 / 537,560 |

## §Results-2 — Exchangeability motivation [results/e1.2, e1.3/result.json]

| method | coverage (target 0.90) | mean width (raw) |
|---|---|---|
| sample-level split conformal (E1.2) | **0.8927** [0.8919, 0.8936] — UNDER-covers | 464.4 [464.0, 464.7] |
| trajectory-level, max-score (E1.3) | **0.9979** [0.9979, 0.9980] — valid, conservative | 1460.5 [1457.3, 1463.7] |

(E1.2/E1.3 widths are symmetric-interval raw values; the clipping convention
was introduced with CQR — do not mix.)

## §Results-3 — CQR main method [results/e1.4/result.json]

| quantity | value |
|---|---|
| coverage, 10 seeds (raw = clipped, bit-identical) | **0.9837** [0.9835, 0.9840] |
| mean width, clipped (PAPER NUMBER) | **492.5** [491.7, 493.2] (raw: 536.1) |
| quantile crossing (heads; final intervals) | **0.0; 0.0** across all 10 seeds |
| by-class clipped width (last seed) | no_failure **350.9**, ecl **361.4**, edfa **564.8**, nli **690.2** |
| by-class coverage (last seed) | no_failure 1.000, ecl 1.000, edfa 0.9779, nli 0.9557 |

Mondrian per-class calibration [results/e1.6/result.json]:

| class | coverage | clipped width |
|---|---|---|
| no_failure | 1.000 | 316.2 |
| ecl | 1.000 | 326.9 |
| edfa | 0.9878 | 590.3 |
| nli | 0.9826 | 719.2 (median 900.0 = cap-wide) |
| overall | 0.9926 | 488.1 |

**Composition decomposition** (why NLI's marginal width exceeds EDFA's)
[results/width_by_ttf/result.json → marginal_decomposition]:

| quantity | value |
|---|---|
| EDFA observed marginal width | 566.7 |
| NLI observed marginal width | 690.9 |
| EDFA @ NLI's sample mix (counterfactual) | **705.2** (sign flips) |
| NLI @ EDFA's sample mix (counterfactual) | **544.3** (sign flips) |
| pre-failure-only: EDFA obs / NLI obs | 697.7 / 697.3 (near-identical) |
| pre-failure-only: EDFA @ NLI TTF mix / NLI @ EDFA TTF mix | 736.5 / 649.0 |
| stratum shares — post-failure: NLI / EDFA | 43.0% / 16.3% (cond. width 900.0 both) |
| stratum shares — stable-trajectory: NLI / EDFA | 23.8% / 42.4% (cond. width ≈ 305–311) |

Clipped width-vs-TTF curves (failing test trajectories, pre-failure)
[results/width_by_ttf/result.json → curves]:

| TTF bin (s) | 0–15 | 15–30 | 30–60 | 60–120 | 120–240 | 240–480 | 480–900 |
|---|---|---|---|---|---|---|---|
| edfa width | 899.7 | 899.6 | 898.1 | 882.1 | 822.7 | 700.4 | 505.3 |
| nli width | 899.8 | 898.3 | 892.5 | 868.0 | 805.5 | 660.3 | 404.5 |
| edfa mean LB | 0.3 | 0.4 | 1.9 | 17.9 | 77.3 | 199.6 | 394.7 |
| nli mean LB | 0.2 | 1.7 | 7.5 | 32.0 | 94.5 | 239.7 | 495.5 |
| mean upper bound | 900.0 in every bin, both classes (cap-pinned) | | | | | | |

## §Results-4 — Censoring treatments [results/e1.5/result.json]

| treatment | coverage | mean width (clipped) | median width | note |
|---|---|---|---|---|
| A: two-stage cap-aware | **0.9891** | 332.2 | 83.6 | stage-1 val error **0.1047** (not near-zero; 3-route design absorbs it) |
| B: interval-censored | **0.9839** | **492.9** (raw 536.8) | 542.8 | |

## §Results-5 — Risk-controlled actuation

Certified vs fixed rule at α_risk = 0.05, q50 gate [results/e1.7/result.json]:

| quantity | certified (λ=40) | fixed 60-s rule |
|---|---|---|
| empirical FMR (test) | **0.0352** | 0.0553 |
| certified FMR bound (val, CP 95%) | **0.0473** ≤ 0.05 | none |
| miss rate | 0.1311 | 0.1068 |
| n_caught | 179 | 184 |
| mean / p5 lead | 34.0 / 4.0 s | 54.4 / 12.0 s |
| frac lead > 6.7 s | 0.9162 | 0.9783 |

Conservatism frontier, 3×3 (gate-q × α_risk), λ from full validation
[results/e1.10/result.json]. n_stable_val = 302; LTT = Clopper–Pearson 95%,
stop-at-first-violation, grid step 5:

| q | α_risk | certifiable | λ | cert. bound | emp. FMR | miss | n_caught | lead_mean | frac>6.7s |
|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.01 | **NO** | — | — | — | — | — | — | — |
| 0.25 | 0.05 | yes | 20 | 0.0473 | 0.0327 | 0.1456 | 176 | 32.4 | 0.909 |
| 0.25 | 0.10 | yes | 70 | 0.0948 | 0.0754 | **0.0874** | 188 | **87.0** | 0.989 |
| 0.50 | 0.01 | **NO** | — | — | — | — | — | — | — |
| 0.50 | 0.05 | yes | 40 | 0.0473 | 0.0352 | 0.1311 | 179 | 34.0 | 0.916 |
| 0.50 | 0.10 | yes | 95 | 0.0910 | 0.0754 | 0.0874 | 188 | 82.1 | 0.995 |
| 0.75 | 0.01 | yes | 20 | 0.0099 | 0.0050 | 0.7184 | 58 | 17.9 | 0.672 |
| 0.75 | 0.05 | yes | 75 | 0.0473 | 0.0352 | 0.1262 | 180 | 38.4 | 0.933 |
| 0.75 | 0.10 | yes | 140 | 0.0985 | 0.0754 | 0.0874 | 188 | 84.4 | 0.995 |

Named finding — **LTT sample-size arithmetic**: with n stable calibration
trajectories and zero observed false migrations, the CP bound is 1−δ^(1/n);
α_risk=0.05 at δ=0.05 needs n ≥ 59; α_risk=0.01 needs n ≥ 298. n = 302 →
the α_risk=0.01 bound is 0.00987, certifiable only where val FMR is exactly
zero (q=0.75 achieves it; q=0.25/0.50 never do — even λ=5 alarms on ≥1
stable val trajectory).

## §Results-6 — Guaranteed lead time

Naive symmetric-interval bound (motivating baseline)
[results/e1.8/result.json]: at every one of 179 caught-failure alarm moments
the clipped lower bound is 0 s → **frac guaranteed > 6.7 s = 0.000**
(empirical leads: mean 34.0, median 27.0, frac > 6.7 s = 0.9162).

Alarm-moment one-sided conformal lower bound, V1/V2 protocol
[results/e1.8b/result.json] — V1 = 152 stable val trajectories (LTT), V2 =
78 failing-alarm scores per cell (bound), test = report only; bound level
α = 0.10:

| cell (q, α_risk) | λ(V1) | LB coverage (≥0.90) | LB median | frac LB>6.7 s (all) | frac LB>6.7 s (caught) | miss | emp. lead median (caught) |
|---|---|---|---|---|---|---|---|
| 0.50, 0.05 | 25 | 0.971 | 0.0 | 0.000 | 0.000 | 28.6% | 19.0 |
| **0.25, 0.10** | 50 | 0.961 | 19.3 | 0.820 | **0.908** | 10.2% | 52.0 |
| 0.50, 0.10 | 70 | 0.976 | 17.8 | 0.776 | 0.859 | 10.2% | 50.0 |
| 0.75, 0.10 | 105 | 0.971 | 19.1 | 0.782 | 0.870 | 10.2% | 53.0 |

Named findings, all traceable to results/e1.8b/result.json:
- **q̂_side = 0.0 in every cell** — the raw lower-quantile head is already ≤ y
  at ≥ 90% of V2 alarm moments; calibration required zero correction.
- **Gate-bound coupling** — the (0.50, 0.05) vacuity is a property of WHERE
  the tight λ=25 gate alarms (raw q_lo median 0.0 there;
  `diagnostic_raw_qlo.test_alarm_moments`), not of the model globally: at
  the α_risk=0.10 gates, raw q_lo at alarms is 15–20 s (means 14.7–16.5).
- **V1/V2 λ cost** — halving LTT data tightens λ (25 vs 40 at α_risk=0.05;
  50/70/105 vs 70/95/140 at 0.10) and costs miss rate: 28.6% vs 13.1% at
  0.05 (large), 10.2% vs 8.7% at 0.10 (small). Guaranteed-lead numbers must
  use the V1/V2 protocol consistently, never E1.10's full-val λ.
- **One-sided geometry** (with §Results-3 curves) — upper bound cap-pinned
  in every TTF bin → intervals effectively [LB, τ); all interval information
  lives in the lower bound, making the alarm-moment LB the centerpiece
  construction, not a patch.
- **Simpson/composition decomposition** (§Results-3) — the marginal
  NLI-vs-EDFA width gap reverses sign under counterfactual sample-mix
  reweighting; conditionally EDFA is wider, consistent with the
  predecessor's difficulty ranking.

## §Results-7 — Shift stress test [results/e1.9/result.json]

Coverage at nominal 0.90, CQR seed 0; τ mismatch handled by evaluating
against the target domain's native targets:

| direction | raw | clipped to τ_eval | approaching-only (raw) |
|---|---|---|---|
| real in-domain | 0.9839 | 0.9839 | 0.9527 |
| real → synth | **0.2542** | 0.7717 | 0.4962 |
| synth in-domain | 0.9953 | 0.9953 | 0.9895 |
| synth → real | **0.2744** | 0.2744 | 0.8045 |

Raw cross-domain collapse is dominated by the τ-cap mismatch (real censored
y=900 is unreachable by a τ=300-trained model — hard ceiling ≈ 0.34 on
synth→real raw); the approaching-only column removes the cap artifact and
still shows genuine exchangeability failure (0.953→0.496; 0.990→0.805).

## Reproducibility notes (cited in Methods/repro section)

- CQR engine: sklearn GradientBoostingRegressor → XGBoost-CUDA swap;
  measured 2036 s → 6.5 s (≈313×) at 50 estimators/full train, 344.7 s →
  3.6 s (≈96×) at 200 estimators/10% train (source: HANDOFF_STATE.md
  engine-swap section — measurement log, not a results/ JSON). Conformal
  validity is engine-agnostic; the learner affects only width.
- Frozen conventions: seed 42 split; 10 tree seeds; thresholds 15/18 dB;
  τ=900; persistence 3; α ∈ {0.05, 0.10, 0.20} available, 0.10 default.
- E1.1 gate rule: reproduce predecessor RF within ±10% before any conformal
  work (CLAUDE.md rule 4) — passed at 78.04 s.
