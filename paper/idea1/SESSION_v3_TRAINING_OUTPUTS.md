# Session training outputs — concern-3 remediation (grouped split), 2026-07-12

Live capture of the `results-freeze-v3` run (task bsn8smbqq). Every number
below is copied verbatim from the experiment's `results/<exp>/result.json`;
none is hand-computed. Freshness is verified by the `split` provenance field
each JSON now carries:
- grouped (leakage-free): `split_grouped_seed42.json`
- old-split comparability bridge: `split_seed42.json` (E1.1 only, `_oldsplit`)

**Run status: IN PROGRESS.** Completed: E1.1 (both splits), E1.2, E1.3.
Pending (still showing the earlier synthetic smoke-test placeholder):
E1.4–E1.13, E1.8b, width_by_ttf. This file is appended to as each lands;
it becomes the raw material for FROZEN_NUMBERS_v3.md once the suite finishes.

Protocol (see HANDOFF_STATE.md unfreeze + CLAUDE.md rule 2 amendment):
lightpath-grouped split (quadruple 4k..4k+3 = one lightpath); conformal
calibration draws one trajectory per calibration lightpath (primary),
all-trajectory reported as robustness; LTT counts false migrations per
lightpath; E1.8b V1/V2 split and scores are lightpath-level; bootstrap
resamples lightpaths. τ=900, α=0.10, 10 tree seeds, XGBoost-CUDA CQR.

---

## E1.1 — RF point baseline (sanity gate + leakage-cost headline)

Old-split bridge [results/e1.1_oldsplit/result.json, `split_seed42.json`]:

| quantity | value |
|---|---|
| MAE mean (10 seeds) | **78.0439 s** |
| 95% seed CI | [77.9924, 78.0953] |
| last-seed RMSE / R² / n | 148.11 s / 0.8376 / 537,560 |
| approaching-only MAE | 110.08 s |
| censored fraction (test) | 0.6589 |

Gate: 78.04 ∈ 73.23 ± 10% = [65.9, 80.6] → **PASS**. Byte-for-byte
consistent with frozen v1 old-split — the predecessor comparability anchor
holds under the new code.

Grouped split (leakage-free) [results/e1.1/result.json, `split_grouped_seed42.json`]:

| quantity | value |
|---|---|
| MAE mean (10 seeds) | **84.9455 s** |
| 95% seed CI | [84.8697, 85.0213] |
| last-seed RMSE / R² / n | 174.52 s / 0.7861 / 537,560 |
| approaching-only MAE | 90.26 s |
| censored fraction (test) | 0.6689 |

**Leakage cost: MAE 78.04 → 84.95 s (+6.90 s, +8.9%)** — the honest cost of
evaluating on unseen lightpaths. Modest, not a collapse: the predictor
generalizes to unseen plant rather than memorizing it. The grouped number
sits above the predecessor gate band by design (a deliberately harder,
leakage-free protocol; the old-split bridge is what anchors comparability).

---

## E1.2 — naive sample-level split conformal (motivation) [results/e1.2, `split_grouped_seed42.json`]

| quantity | value | old split |
|---|---|---|
| coverage (target 0.90) | **0.8972** [0.8970, 0.8974] — under-covers | 0.8927 |
| mean width | 526.79 s [525.54, 528.04] | 464.4 |
| calibration | all_samples_naive (452 val trajectories) | — |

The exchangeability-motivation result **survives**: naive sample-level
calibration still under-covers the nominal 0.90 at the point estimate.

## E1.3 — trajectory-level split conformal (validity repair) [results/e1.3, `split_grouped_seed42.json`]

| quantity | value | old split |
|---|---|---|
| coverage (target 0.90), one-per-lightpath | **0.9850** [0.98499, 0.98503] — VALID | 0.9979 |
| mean width | 1404.55 s [1403.02, 1406.08] | 1460.5 |
| coverage, all-trajectory robustness | 0.9857 [0.98560, 0.98573] — VALID | — |
| mean width, all-trajectory robustness | 1468.47 s [1461.84, 1475.10] | — |
| n calibration lightpaths (one traj each) | 113 | (452 traj, old) |

**The central validity claim survives.** Dependence-aware calibration —
drawing one trajectory per i.i.d. lightpath — restores distribution-free
validity (0.985 ≥ 0.90) under the leakage-free split, using only 113
calibration scores. The all-trajectory robustness variant is also valid
(0.986). Narrative intact: naive 0.897 (under) → dependence-aware 0.985 (valid).

---

## E1.4 — CQR, main method (validity + adaptive width) [results/e1.4, `split_grouped_seed42.json`]

| quantity | value | old split |
|---|---|---|
| coverage (raw = clipped), 10 seeds | **0.9875** [0.9870, 0.9881] — VALID | 0.9837 |
| mean clipped width (PAPER NUMBER) | **522.3 s** [519.6, 525.0] | 492.5 |
| all-trajectory robustness: coverage / width | 0.9839 / 505.8 s | — |
| quantile crossing (heads / final) | 2.0e-6 / 0.0 | 0.0 / 0.0 |

By-class clipped (last seed): no_failure 1.000 / 393.1 s · ecl 1.000 / 393.0 s
· edfa 0.9748 / 580.0 s · nli 0.9780 / 734.4 s (median 900 = cap).

**Main method survives:** valid (0.9875 ≥ 0.90) AND adaptive — narrow on
stable classes (~393 s), wide on EDFA/NLI (580/734 s), per-class coverage
all ≥ 0.90. Same NLI-marginally-widest ordering as old split (composition
effect to be confirmed from width_by_ttf).

**Scorecard so far — all three interval-validity claims survive the
leakage-free split:** naive sample-level under-covers (0.897), trajectory
repair valid (0.985), CQR valid+adaptive (0.9875).

## E1.5 — censoring treatments [results/e1.5, `split_grouped_seed42.json`]

| treatment | coverage | mean width (clipped) | median | old-split cov |
|---|---|---|---|---|
| A: two-stage cap-aware | **0.9818** | 325.6 s | 88.1 s | 0.9891 |
| B: interval-censored | **0.9878** | 524.4 s | 600.2 s | 0.9839 |

Stage-1 routing error 0.1167 (validation) — same ~11%, not near-zero, as old
split; three-route design keeps coverage valid. Robustness all-trajectory:
A 0.9818, B 0.9838 — both valid. Both treatments **survive** (≥0.90).

## E1.6 — Mondrian per-class calibration [results/e1.6, `split_grouped_seed42.json`]

| class | coverage (≥0.90) | clipped width | old-split cov |
|---|---|---|---|
| no_failure | 1.000 | 326.7 s | 1.000 |
| ecl | 1.000 | 326.6 s | 1.000 |
| edfa | **0.9781** | 590.3 s | 0.9878 |
| nli | **0.9844** | 744.2 s (median 900) | 0.9826 |
| overall | 0.9906 | 497.0 s | 0.9926 |

Per-class guarantee **holds** — every class ≥ 0.90; adaptive widths preserved;
quantile crossing 0.0. Calibration is one-per-lightpath by construction (each
class holds exactly one trajectory per lightpath).

## E1.7 — certified actuation, α_risk=0.05, q50 gate [results/e1.7, `split_grouped_seed42.json`]

**FIRST REAL DEGRADATION — the tightened LTT arithmetic bites here.**

| quantity | old split | grouped |
|---|---|---|
| LTT calibration unit | 302 stable trajectories | 113 lightpaths |
| certified λ | 40 | **10** |
| fmr_val / fmr_ucb | 0.0265 / 0.0473 | 0.00885 / 0.0413 (≤0.05, certified) |
| certified miss rate | 0.131 | **0.72** |
| certified n_caught | 179 | 56 |
| certified FMR (traj / lightpath) | 0.0352 / — | 0.00495 / 0.00662 |
| fixed-60s miss / lead / FMR(lp) | 0.107 / 54.4 / — | 0.135 / 60.46 / 0.1126 |

Mechanism: with only 113 lightpath Bernoullis the Clopper–Pearson bound is
loose — one false migration already gives ucb 0.041, and the next λ step
exceeds 0.05 — so the largest certifiable λ collapses to 10, which fires
rarely (72% miss). Certified but operationally poor **at this cell**. The
paper's actuation headline was the α_risk=0.10 cells (E1.10), not this one —
see E1.10/E1.8b below for whether a usable certified operating point survives.

## E1.8 — symmetric-bound lead time (motivating baseline) [results/e1.8, `split_grouped_seed42.json`]

Vacuous as expected (guaranteed lead 0.0 everywhere), inheriting E1.7's
λ=10 / 0.72 miss. Empirical lead: mean 20.96, median 16.5, frac>6.7s 0.839.

## E1.8b — alarm-moment lead-time guarantee (novelty #3 HEADLINE) [results/e1.8b, `split_grouped_seed42.json`]

**HEADLINE COLLAPSE — novelty #3 does NOT survive in a useful form.**
V1 gate calibration uses only 56 lightpaths.

| cell (q, α_risk) | old split | grouped |
|---|---|---|
| (0.25, 0.10) — the OLD recommended | certifiable, 90.8% caught > budget | **NOT certifiable** (q=0.25 too aggressive at 56 lps) |
| (0.50, 0.05) | certifiable (vacuous) | **NOT certifiable** (min bound 0.052 > 0.05) |
| (0.50, 0.10) | — | certifiable, λ=10, **frac caught > 6.7s = 0.0%**, LB median 0.0 |
| (0.75, 0.10) | — | certifiable, λ=25, **frac caught > 6.7s = 0.0%**, LB median 0.0, LB cov 0.991 |

Every certifiable cell now has **0.0% of caught failures clearing the 6.7 s
budget** (old split recommended: 90.8%). The bound remains VALID (LB coverage
1.0 / 0.99 ≥ 0.90) but VACUOUS. Mechanism: with 56 V1 lightpaths, LTT
certification forces λ down to 10–25; at such tight gates the alarm fires
right at failure, where the raw lower quantile q_lo has already collapsed to
≤ 0 (diagnostic_raw_qlo median 0.0, mean −0.95). This is the paper's own
"gate–bound coupling" — now DOMINANT rather than a corner case, because the
honest per-lightpath calibration volume is far below the inflated effective
sample size that lightpath recurrence had been providing.

**Interpretation (honesty protocol):** the leakage fix confirms review
concern #3 deeply — the actuation lead-time headline's strength was partly an
artifact of recurrence-inflated calibration data. Novelty #3 as stated
("90.8% of caught failures carry guaranteed lead > 6.7 s") must be retracted
/ reframed. The interval-validity contributions (E1.2–E1.6) are unaffected.

## E1.9 — cross-domain shift stress test [results/e1.9, `split_grouped_seed42.json`]

| direction | raw | clipped | approaching-only | old-split raw |
|---|---|---|---|---|
| benchmark in-domain | 0.9878 | 0.9878 | 0.9632 | 0.9839 |
| benchmark → synth | 0.2686 | 0.7846 | 0.5246 | 0.2542 |
| synth in-domain | 0.9953 | 0.9953 | 0.9895 | 0.9953 |
| synth → benchmark | 0.2830 | 0.2830 | 0.8547 | 0.2744 |

**Survives, essentially unchanged** — the cross-domain collapse narrative
holds identically (this contribution isn't sensitive to the within-domain
split change).

## E1.10 — certified frontier (novelty #2 HEADLINE) [results/e1.10, `split_grouped_seed42.json`]

**ACTUATION HEADLINE COLLAPSE — no certified cell beats the fixed rule.**
n_val_lightpaths = 113; min certifiable bound at zero FMR = 0.0262 (so
α_risk=0.01 is NEVER certifiable).

| q | α_risk | cert? | λ | miss | lead_mean | FMR(lp) | (old-split miss/lead) |
|---|---|---|---|---|---|---|---|
| 0.25 | 0.01 | NO | — | — | — | — | (NO) |
| 0.25 | 0.05 | NO | — | — | — | — | (0.146 / 32.4) |
| 0.25 | 0.10 | yes | 15 | **0.305** | 29.0 | 0.033 | (0.087 / 87.0) |
| 0.50 | 0.01 | NO | — | — | — | — | (NO) |
| 0.50 | 0.05 | yes | 10 | 0.720 | 21.0 | 0.007 | (0.131 / 34.0) |
| 0.50 | 0.10 | yes | 25 | 0.355 | 27.6 | 0.033 | (0.087 / 82.1) |
| 0.75 | 0.01 | NO | — | — | — | — | (0.718 / 17.9) |
| 0.75 | 0.05 | yes | 25 | 0.645 | 24.3 | 0.013 | (0.126 / 38.4) |
| 0.75 | 0.10 | yes | 40 | 0.380 | 29.5 | 0.026 | (0.087 / 84.4) |

Fixed 60-s rule (grouped): **miss 0.135, lead 60.46**.
`cells_matching_fixed_missrate = []` — EMPTY.

Old split: the α_risk=0.10 cells BEAT the fixed rule on both miss (0.087 vs
0.107) and lead (82–87 s vs 54 s). Grouped: the BEST certified cell (q=0.25,
α=0.10) is miss 0.305 / lead 29.0 — **~2.3× worse miss and worse lead than
the uncertified fixed rule**. Every certified cell is dominated by the fixed
rule.

**Root cause (single, honest):** 113 val lightpaths is not enough calibration
data to certify a useful gate. The old split's 302 "stable trajectories"
overcounted independent Bernoullis (recurrence inflation); honest per-lightpath
counting forces the certified λ down to 10–40, which fires too late → high
miss + vacuous lead bound (E1.8b). The LTT sample-size arithmetic narrative
STRENGTHENS, but the actuation PERFORMANCE headline (novelties #2 and #3) does
not survive.

## VERDICT (interim, pending E1.11–E1.13 + width_by_ttf diagnostics)

- **Novelty #1 (conformal UQ framework): SURVIVES.** E1.2 under-covers
  (0.897) → E1.3 (0.985), E1.4 (0.988), E1.5 (A 0.982 / B 0.988), E1.6
  (per-class ≥ 0.978) all valid; adaptive widths; shift (E1.9) holds.
- **Novelty #2 (certified actuation beats fixed rule): DOES NOT SURVIVE.**
  No certified cell beats the fixed rule; best certified miss 0.305 vs 0.135.
- **Novelty #3 (guaranteed lead time > budget): DOES NOT SURVIVE.** 0.0% of
  caught failures clear 6.7 s at every certifiable cell (was 90.8%).
- Review concern #3 is fully vindicated: the actuation headline was
  substantially an artifact of lightpath-recurrence-inflated calibration.

## E1.11 — raw quantile heads (no conformal) [results/e1.11, `split_grouped_seed42.json`]

Coverage 0.9705 [0.9704, 0.9706], mean clipped width 470.6 s (old: 0.9680 /
462.8). Empirically adequate but no finite-sample guarantee; CQR (E1.4,
0.9878) adds the guarantee at a width cost. Narrative holds.

## E1.12 — lightpath-clustered bootstrap CIs [results/e1.12, `split_grouped_seed42.json`]

Resamples 151 test lightpaths (members enter together), B=2000, percentile CI:

| exp | point | 95% lightpath-clustered CI | old-split CI |
|---|---|---|---|
| E1.2 | 0.8972 | **[0.8770, 0.9156]** — overlaps 0.90 | [0.878, 0.906] |
| E1.3 | 0.9850 | [0.9715, 0.9952] | [0.997, 0.999] |
| E1.4 | 0.9878 | [0.9813, 0.9932] | [0.977, 0.990] |

E1.8b LB bootstrap **skipped** (recommended cell non-certifiable — documented
note in JSON; the guard I added handled it, no crash). The E1.2 CI overlaps
nominal — the same honest nuance as v2 survives (point-estimate under-coverage,
dependence-aware CI overlaps 0.90).

## E1.13 — fixed-rule threshold sweep [results/e1.13, `split_grouped_seed42.json`]

179-point sweep, persistence 3; `consistency_lambda60_matches_e1_7 = True`
(λ=60 reproduces E1.7's fixed rule: miss 0.135, FMR 0.062, lead 60.5). The
fixed rule's miss floor is ~0.135 — every certified E1.10 cell (best 0.305)
sits well above it.

## width_by_ttf — interval geometry + composition [results/width_by_ttf, `split_grouped_seed42.json`]

Quantile crossing 0 (sort-fixed count 0). Marginal width edfa 577.4 / nli
733.9; counterfactual reweighting flips the sign (edfa@nli-mix 735.5,
nli@edfa-mix 577.5). **Composition-effect finding survives** — conditionally
EDFA is the wider/harder class; NLI's marginal excess is sample composition.

---

# FINAL VERDICT (all 15 grouped experiments complete + old-split bridge, exit 0)

**Novelty #1 — conformal UQ framework: SURVIVES INTACT.**
- E1.2 naive sample-level under-covers (0.897, CI [0.877, 0.916] overlaps 0.90).
- E1.3 trajectory (one-per-lightpath) valid 0.985; E1.4 CQR valid 0.988 +
  adaptive; E1.5 both treatments valid; E1.6 Mondrian per-class all ≥ 0.978.
- Cross-domain shift (E1.9) and width composition (width_by_ttf) hold.
- MAE: leakage cost 78.04 → 84.95 s (+8.9%), modest — generalizes to unseen plant.

**Novelty #2 — certified actuation beats fixed rule: DOES NOT SURVIVE.**
No certified E1.10 cell beats the fixed rule; best certified miss 0.305 vs
fixed 0.135 (~2.3× worse), and worse on lead (29 vs 60 s). α_risk=0.01 never
certifiable.

**Novelty #3 — guaranteed lead time > budget: DOES NOT SURVIVE.**
Every certifiable E1.8b cell: 0.0% of caught failures clear the 6.7 s budget
(old recommended cell: 90.8%); the old recommended cell (q=0.25, α=0.10) is
no longer certifiable at all. Bound valid but vacuous.

**Single root cause — review concern #3 fully vindicated.** Honest per-lightpath
calibration provides only 113 validation lightpaths (56 at E1.8b V1), versus
the 302 "stable trajectories" the old split counted as independent Bernoullis.
The overcount was recurrence inflation. With honest counts the LTT certificate
forces λ down to 10–40, firing too late → high miss (novelty #2) and collapsed
lower-quantile → vacuous lead bound (novelty #3). The sample-size *arithmetic*
narrative strengthens; the actuation *performance* headline does not.

**Paper implication (authorship decision — prose NOT yet touched):** the draft
cannot keep novelties #2 and #3 as stated. Defensible rescope: lead with the
surviving UQ framework (novelty #1) and convert the actuation section into an
honest negative/cautionary result ("certifying autonomous actuation needs more
independent calibration data than a single realistic benchmark provides;
recurrence-inflated sample sizes give a false sense of certifiability — here is
the exact arithmetic"). Surfaced to Omar for decision.
