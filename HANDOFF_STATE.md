# HANDOFF_STATE — session log (Fable 5, 2026-07-10)

## ❄ UNFREEZE-ADDENDUM (2026-07-12, E1.14 CRC recovery → tag `results-freeze-v4`)

**Additive only: `results/e1.14/result.json` (+ its embedded E1.8b-CRC
rerun). Every v3 JSON is untouched.** Question answered: does
EXPECTATION-level certification (Conformal Risk Control, ref
angelopoulos2022crc) recover a usable certified gate at n=113 validation
lightpaths, where high-probability LTT (v3) could not?

**VERDICT: CRC PARTIALLY RESCUES.**
- **Gate/frontier — rescued, with weaker semantics.** CRC condition
  (k+1)/(n+1) ≤ α tolerates k ≤ 10/4/0 at α = 0.10/0.05/0.01 (vs LTT's
  ~5/~1/never). At α_risk=0.10 all three gate quantiles certify λ = 55/75/110
  and reach **miss 0.135 = the fixed rule exactly, with mean lead 73.5–79.4 s
  BETTER than the fixed rule's 60.5 s** (frac lead > 6.7 s: 0.994).
  Honest caveat printed with it: the guarantee is E[FMR] ≤ α over
  calibration+test draws, NOT high-probability; the realized test
  lightpath-FMR at these cells is **0.139 > 0.10** in this single draw
  (n=151 test lightpaths, 95% sampling CI ≈ [0.08, 0.20] — consistent with
  the expectation guarantee, and exactly what expectation-level
  certification does not promise per-deployment). α_risk=0.01 becomes
  FEASIBLE under CRC (q=0.75, λ=10, k=0 — needs n > 99, we have 113) but is
  operationally useless (miss 0.94).
- **Alarm-moment lead-time guarantee — NOT rescued.** E1.8b protocol rerun
  at the best CRC cell (q=0.25, α=0.10): the V1/V2 lightpath split leaves
  V1 = 56 lightpaths → CRC certifies only λ=15 there (k ≤ 4) → the gate
  reverts to miss 0.305, and the one-sided LB stays essentially vacuous:
  LB median 0.0, **frac caught > 6.7 s = 3.6%** (leaky v2: 90.8%; v3 LTT:
  0.0%), LB coverage 0.966 (valid). Sharp finding for the paper: at n=113
  lightpaths you can afford a usable expectation-certified gate OR the
  V1/V2 split an alarm-moment bound needs — not both.
- New calibrator: `censored.crc_lambda` — CRC inequality, derivation, and
  the expectation-vs-high-probability semantics documented in the
  docstring. E1.14 registered in the experiment CLI.
- refs.bib: entity-leakage anchors added and verified online 2026-07-12
  (kapoor2023leakage — Patterns 4(9):100804; tampu2022leakage — Sci Data
  9:580, the OCT per-subject inflation study, arXiv 2202.12267;
  joeres2025datasail — Nat Commun 16:3337, published title differs from the
  bioRxiv preprint, addendum at 17:1597 (2026); all audit-trailed in
  comments). No main.tex changes.

## 🔥 UNFREEZE (2026-07-12, concern-3 remediation → tag `results-freeze-v3`)

**Reason: lightpath recurrence, verdict (b) — see the diagnostic section
below.** The same 756 lightpaths are instantiated once per class (quadruple
4k..4k+3 = one lightpath); the frozen trajectory-level split therefore put
the same physical lightpath on both sides of the train/test wall (94.0% of
test trajectories have a sibling in train), and the "trajectories are
i.i.d." premise behind trajectory-level conformal calibration, LTT
false-migration counting, alarm-moment score exchangeability, and the
clustered bootstrap was wrong as stated — the i.i.d. unit is the lightpath
quadruple.

**EVERY result number from `results-freeze-v1`/`v2` is superseded** by the
grouped-split rerun (tag `results-freeze-v3` when done). The old JSONs
remain retrievable at the old tags. `splits/split_seed42.json` remains in
the repo untouched — it is the comparability bridge to the predecessor
(E1.1 is rerun on it once, saved as `results/e1.1_oldsplit/`), never again a
calibration/evaluation split. The v1/v2 freeze entries below stand as
history; their "FROZEN" claims are void as of this entry.

Protocol changes (all deliberate, all documented in code):
1. **Grouped split** (`splits/split_grouped_seed42.json`, frozen once
   generated): sampling unit = lightpath quadruple, seed 42, 65/15/20.
2. **Conformal calibration under clustering**: primary protocol draws ONE
   trajectory per calibration quadruple (seeded); all-trajectory
   calibration reported as robustness variant. Mondrian is the exception
   needing no draw: per-class calibration already uses exactly one
   trajectory per lightpath by the dataset's own structure.
3. **LTT at lightpath level**: one Bernoulli per validation lightpath
   (alarm on ANY of its stable siblings); n_stable = # val lightpaths.
4. **E1.8b**: V1/V2 split at lightpath level; one alarm-moment score per
   failing lightpath (seeded pick when EDFA and NLI siblings both alarm).
5. **Bootstrap CIs** (e1.12): resample lightpaths, not trajectories.
Predecessor comparability note (for the paper's terminology sentence, no
editorializing): the published predecessor used the identical ungrouped
protocol on the identical file, so its published MAE also reflects
seen-plant evaluation.

## 🚨 URGENT DIAGNOSTIC — review concern 3: lightpath recurrence (2026-07-12)

**VERDICT: (b) RECURRENCE — decisive.** The same 756 lightpaths are
instantiated exactly once per failure class. Report-only pass: NOTHING was
re-split or rerun; all frozen results and the split JSON are untouched.

**Layout correction first (matters for reading the evidence):** the review's
hypothesized correspondence `i ↔ i+756 ↔ i+1512 ↔ i+2268` is the WRONG SHAPE
— classes are not stored in four blocks of 756. The raw train_900 file
interleaves classes with period 4: `class(trajectory_id) = trajectory_id
mod 4`, cycling (no_failure, ecl, edfa, nli), verified for all 3024
trajectories. The block-positional test therefore scores 0/756 — but the
QUADRUPLE test settles it:

- **Static covariates:** `lp_length_km` is the ONLY per-record column
  constant within every trajectory (all others vary at 900 unique values
  per trajectory). So "per-lightpath constants" = length.
- **Recurrence test 1 (positional, corrected):** all 756/756 consecutive
  quadruples (4k, 4k+1, 4k+2, 4k+3) have IDENTICAL integer length
  (max |diff| = 0 across all class pairs). Lightpath k ↔ trajectories
  4k..4k+3, one per class.
- **Recurrence test 2 (sorted multisets):** per-class sorted length arrays
  are elementwise identical, 756/756, all four classes; 4-way multiset
  intersection 756/756.
- Length structure: integers, 218–5051 km, only **360 unique values** among
  the 756 lightpaths (up to 4 distinct lightpaths share one length).

**Leakage channel under OSNR-only features — CONFIRMED, quantified.**
Length is not a feature, but baseline OSNR (mean over t<10) encodes it
almost deterministically, so recurrence leaks through the 15-dim feature
vector anyway:
- length ↔ baseline OSNR: Spearman −0.9989 within class (NLI −0.9857),
  Pearson r² ≈ 0.888.
- Baseline is a near-noiseless plant fingerprint: within-trajectory early
  noise 0.0072 dB; between-trajectory baseline std 2.64 dB (**368×**);
  within-same-length baseline spread 0.0045 dB vs between-length 2.56 dB —
  i.e., features pin down the lightpath's length-equivalence class (360
  groups) essentially exactly; co-length lightpaths are NOT separable.
- Slot-paired baselines across sibling instances: no_failure↔ecl mean
  |Δ| = 0.0012 dB (r = 1.00000 — AGC-compensated, indistinguishable);
  ↔edfa 0.041 dB; ↔nli shifted −1.56 dB on average (NLI depresses OSNR
  from t=0).
- Identity recovery demo: nearest-neighbour on baseline alone finds a
  no_failure trajectory's ECL sibling's LENGTH group at 91.5% top-1
  (EDFA 23.4%; NLI 0.3% raw — the class shift breaks naive NN, de-shifted
  matching not tested).

**Exposure under the FROZEN split (splits/split_seed42.json, read-only):**
trajectory-level stratified splitting scatters each quadruple independently,
so the same physical lightpath sits on both sides of the train/test wall:
- 96.7% of test lightpath slots (435/450) also appear in train; 99.3% in
  train∪val. 94.0% of test trajectories have ≥1 of their 3 siblings in
  train (28.6% have all 3; only 6.0% have none).
- **100.0%** of test trajectories' exact length value appears in train.

**What this DOES and DOES NOT mean (for the response; framing only, no
action taken):**
1. It is NOT label leakage: each lightpath appears exactly once per class,
   so plant identity carries zero class information, and failure
   onset/dynamics are per-instance realizations. What recurs is the static
   plant (length → OSNR operating point).
2. It IS a scope restriction: test lightpaths are almost all seen plant, so
   all point/interval numbers measure generalization to new telemetry on
   KNOWN lightpaths, not to unseen plant. The predecessor's published
   baseline shares the identical protocol on the identical file, so
   comparability (E1.1 gate) is unaffected — this is a dataset-design
   property, not a pipeline bug.
3. Claims touched: the paper's "trajectories are i.i.d. under the benchmark
   design" premise (§IV-A trajectory-level repair; §V-C alarm-moment
   exchangeability argument) is wrong AS STATED — trajectories are
   dependent within quadruples through shared plant; the natural i.i.d.
   unit is the lightpath quadruple. Likely defense to draft LATER: split
   conformal only needs calibration/test score exchangeability, which
   uniform-random assignment from the fixed 3024-trajectory pool still
   provides (finite-population randomization argument) — the guarantee then
   holds marginally over THIS plant population, and the unseen-plant caveat
   folds into the existing §VI scope/shift discussion. Whether to also add
   a lightpath-grouped (quadruple-level) split as a robustness experiment
   is an OPEN DECISION for Omar — deliberately not started (per the
   diagnostic instruction: report first).

Method note: three one-off read-only scripts (session scratchpad,
`diag_recurrence.py`/`diag_recurrence2.py`/`diag_split_overlap.py`) over
`load_real()` + the frozen split JSON; recreate trivially if needed —
every number above is stated with its construction.

## ❄ UNFREEZE-ADDENDUM (2026-07-12, harsh-review revision round → tag `results-freeze-v2`)

**Additive experiments e1.11–e1.13 + a Bonferroni recomputation for the
review response; NO existing number changed.** Every frozen JSON from
`results-freeze-v1` is byte-identical; the additions are new files only:
- `results/e1.11/result.json` — raw (unconformalized) CQR quantile-head
  coverage/width baseline, same 10-seed protocol as E1.4 (review item M2).
- `results/e1.12/result.json` — trajectory-clustered bootstrap (B=2000,
  seeded) CIs for E1.2/E1.3/E1.4 coverage and the E1.8b LB coverage at the
  recommended cell (review item M3). Replicates the frozen E1.8b cell
  exactly before bootstrapping (asserted in code).
- `results/e1.13/result.json` — fixed-rule threshold sweep over the LTT grid
  on the point predictor, persistence 3; the uncertified operating curve
  (review item M4). Reproduces the frozen E1.7 fixed-rule numbers at λ=60
  (asserted in code).
- `results/e1.10/bonferroni_addendum.json` — Clopper–Pearson bound for the
  recommended cell recomputed at δ=0.05/9 (review item M6); `result.json`
  untouched.
Tagged `results-freeze-v2` after the additions.

## ❄ RESULTS FREEZE (2026-07-12, tag `results-freeze-v1`)

**`results/` is FROZEN as of 2026-07-12.** All experiments E1.1–E1.10, E1.8b,
and both correction passes are complete on real data with the frozen split
(`splits/split_seed42.json`). **No result JSON may change from here.** Any
future change requires an explicit UNFREEZE entry in this file stating what
changed, why, and which paper numbers it invalidates — then a new tag
(`results-freeze-v2`, ...). The consolidated citable numbers live in
`paper/idea1/FROZEN_NUMBERS.md`, each traceable to its `results/` JSON.
Figures in `paper/idea1/figs/` are generated from the frozen JSONs (the F2
fan plot additionally uses deterministically regenerated per-trajectory
illustration data stored under `paper/idea1/figs/data/`, seed 0, frozen
split — it contributes no cited numbers).

Status: **Weeks 1–5 of the plan §3.8 are scaffolded and smoke-tested** on a
structure-identical synthetic stand-in. Real data has landed and is
parsed/verified (`data/mendeley/*.txt`). **E1.1 sanity-gate on real data:
GATE PASSED** (78.04 s vs 73.23 s ± 10%, after fixing `censoring.py`'s
post-failure sample handling and `splits.py`'s rounding order — see below).
**The split JSON is now FROZEN for the rest of the paper.** **E1.2–E1.10,
the width_by_ttf diagnostic + correction pass, and E1.8b are DONE** on real
data, XGBoost-CUDA for CQR — see per-experiment results below and the
consolidated table. All majors resolved: the NLI/EDFA width puzzle was a
composition effect (proven by counterfactual reweighting), and E1.8's
vacuous symmetric bound is superseded by **E1.8b's alarm-moment one-sided
lower bound (novelty #3 restored: 90.8% of caught failures with guaranteed
lead > 6.7 s at the recommended cell)**. Next: figures (plan §3.5), paper
drafting (§3.6), harsh-review pass (§8.2).

## What exists and runs

- `common/`: config (frozen §2.2 constants), data_loader (Mendeley + synthetic
  fallback), features (15-dim spec), splits (trajectory-level, persisted JSON),
  censoring (Eq. 1 targets + flags), metrics (point/conformal/actuation).
- `idea1_conformal/`: conformal.py (SplitConformal sample/trajectory, CQR,
  Mondrian), censored.py (Treatments A & B + LTT λ-calibration + persistence-
  filter alarm simulation), experiments.py (CLI runner, E1.1–E1.7).
- Smoke-test invocation: `python -m idea1_conformal.experiments all --synthetic --fast`
- Real-data invocation (dataset now parsed, no manual column mapping needed):
  `python -m idea1_conformal.experiments all`

## Real-data parsing (this session, 2026-07-11)

- Real files are **whitespace-delimited `.txt`**, not CSV (`common/data_loader.py`
  rewritten accordingly): a `failure_description` comment line + a quoted
  header line, then rows of `Time stamp, LP length (km), Laser current (mA),
  LP power (dBm), OSNR (dB), BER (dB), Failure type`. No `trajectory_id`
  column — trajectories are fixed-length row blocks (`trajectory_id = row // T`),
  confirmed by the `Time stamp` column cycling 1..T at every block boundary.
  `BER (dB)` is log-domain; canonical `ber = 10**(ber_db/10)`.
- **Two files, two roles, per CLAUDE.md rule 2 (τ=900 frozen):**
  `load_real()` reads **only** `..._train_900.txt` (τ=900, 3024 trajectories —
  this is what E1.1 must reproduce). `..._test_300.txt` (τ=300) is exposed via
  `load_holdout_300()` and is **not** wired into anything — kept aside per the
  task that requested this parsing.
- **Verified counts:** 3024 trajectories = 756 × 4 classes, exactly 900
  samples/trajectory in the train file (2,721,600 rows) and 300 in the holdout
  (907,200 rows). Every trajectory has a single constant class label (0
  trajectories with >1 distinct label) — see the ECL note below for why this
  matters.
- **Class mapping confirmed two ways:** (1) the file's own
  `failure_description` comment states `0/1/2/3 = no_failure/ecl/edfa/nli`
  directly; (2) `python -m common.data_loader --check` reproduces predecessor
  Table I to within noise using that mapping:

  | class | mean ΔOSNR (ours / predecessor) | 15 dB-crossing rate (ours / predecessor) |
  |---|---|---|
  | no_failure | −0.00 / 0 dB | 0.5% / 0.5% |
  | ecl | −0.00 / 0 dB | 0.5% / 0.5% |
  | edfa | −4.12 / −3.98 dB | 52.2% / 52.2% |
  | nli | −5.22 / −5.09 dB | 81.6% / 81.6% |

  Close enough (small residual likely a train/test split difference between
  this session's numbers and the predecessor's full-dataset Table I) to treat
  `CLASS_MAP = {0: no_failure, 1: ecl, 2: edfa, 3: nli}` as settled.
- **ECL ground truth is label-only, not onset-time-tagged — flag for Idea 4.**
  The raw file gives ECL trajectories one constant `Failure type=1` for the
  whole trajectory; there is no column marking *when* the fault started. Our
  TTF target (`common/censoring.py`, Eq. 1) derives `t_fail` purely from OSNR
  crossing 15 dB — and ECL OSNR crosses 15 dB at the same ~0.5% rate as
  no_failure (AGC-compensated, confirmed above), so under the current target
  definition **ECL trajectories are almost always censored at τ, identical to
  no_failure** — the OSNR-based ground truth cannot see the ECL fault at all.
  The fault only shows up in `laser_current` (mean total drift +22.1 mA over
  the trajectory, std 18.9, range +13.4 to +375 mA — much larger and far more
  variable than the predecessor's quoted "+2.0 mA", almost certainly a
  different measurement window/definition; unreconciled, do not force-fit).
  **Why: Idea 4's entire premise is that OSNR-only detection is blind to ECL;
  this confirms it at the ground-truth level, not just the model level. How to
  apply: Idea 4 will need to invent its own ECL failure-onset criterion (e.g. a
  laser-current drift-rate threshold) since the dataset provides none — this is
  an open design question for that paper, not something to resolve in Idea 1.**

## Smoke-test results (SYNTHETIC — never paper numbers)

- E1.1: RF baseline runs; censored test fraction 0.665 (real benchmark: 0.64 —
  the generator reproduces the regime).
- E1.2 vs E1.3 (the motivating result, already visible): sample-level conformal
  UNDER-covers (0.884 at 0.90 nominal — exchangeability violation), trajectory-
  level (max-score) restores validity (0.995, conservative/wide).
- E1.4 CQR: valid (0.993) with adaptive width — EDFA widest (351 s), as plan
  §3.3 predicted for the hardest class.
- E1.5: Treatment A 0.990 / Treatment B 0.993 coverage after the fixes below.
- E1.7: certified gate FMR 0.029 vs fixed-60s rule FMR 0.086, both 0% miss.

## Design decisions made this session (Opus: keep these, they were earned)

1. **Treatment A is three-route, not two-route.** Confident-censored → [τ,τ];
   confident-approaching → CQR interval clipped to [0,τ]; ambiguous →
   [cqr_lo, τ] (upper inflated to the cap so censored truths stay covered).
   A naive two-route design under-covered badly (0.46–0.78) whenever stage-1
   misrouted. Thresholds HI=0.90 / LO=0.10 in `censored.py`; ablate on real data.
2. **The certified gate scores on the MEDIAN quantile, not the conformal upper
   bound.** LTT certifies the FMR bound for ANY score function; gating on
   q_{0.95} is intrinsically over-conservative (its floor was ~90 s even 30 s
   pre-failure, because conditional TTF dispersion is genuinely large → 100%
   miss rate). The quantile level of the gate score is a conservatism dial —
   sweep it as part of E1.10 and present the (miss-rate, lead-time, certified-
   FMR) frontier. This decoupling of coverage (conformal) from actuation risk
   (LTT) is a *finding*; write it into Methods and Discussion.
3. **LTT sample-size requirement.** With n stable calibration trajectories and
   zero observed false migrations, the Clopper–Pearson upper bound is
   1 − δ^(1/n); certifying α_risk = 0.05 at δ = 0.05 needs n ≥ 59. Real
   benchmark has ~226 stable val trajectories → feasible. State this in the
   paper (it doubles as practical deployment guidance). The smoke test uses
   α_risk = 0.15 for this reason (auto-selected when data is synthetic).
4. **Trajectory-level calibration uses the max score per trajectory**
   (conservative). Alternative within-trajectory quantile scores are a
   robustness study for real data (plan §3.3), not the default.
5. λ grid spans (5, τ) step 5; FMR is monotone in λ so LTT walks it ascending
   and stops at first certified-bound violation.
6. **Predecessor repo dropped as a code-diff source (this session).** It is not
   usable for a code diff. `common/features.py` / `common/splits.py` now cite
   the **published paper's Methods section** (§III-C features, §III-D splits,
   §III-E targets) as the authoritative spec instead — CLAUDE.md rule 4 updated
   accordingly. With no source to diff against, the **E1.1 sanity gate** (RF/XGB
   point baseline on real data landing at MAE ≈ 73.2 s ± 10%, `config.PREDECESSOR`)
   becomes the *sole* comparability safeguard: it's the only empirical check that
   the re-implementation matches the predecessor's actual behavior, not just its
   prose description. If E1.1 misses tolerance, treat it as a hard stop — debug
   features/splits against §III-C/D/E before touching any conformal work (see
   action 2 below, superseding the old "drop predecessor repo files" action).

## E1.1 sanity gate — GATE FAILED (2026-07-11, real data, 10 seeds, no --fast)

```
mae_mean: 88.18 s  (95% CI [88.11, 88.26])   predecessor: 73.23 s  ±10% tol = [65.9, 80.6]
approaching_mae: 197.3 s
censored_frac_test: 0.7908                   predecessor: ≈0.64
```

**88.18 s is +20.4% over the predecessor's 73.23 s — outside the ±10% tolerance.
censored_frac_test (0.79) also misses the ≈0.64 target by a wide margin.** Per
CLAUDE.md rule 4 / this file's own prior gate rule: STOPPED here, did NOT run
E1.2 onward.

**Diagnosis — per-class approaching MAE shows a systematic bias, not just noise:**

| class | our approaching MAE | predecessor | mean(y) | mean(pred) |
|---|---|---|---|---|
| edfa | 181.8 s | 127.1 s | 343.0 | 511.0 |
| nli | 216.6 s | 91.1 s | 282.9 | 494.1 |

Both classes are systematically **over-predicted by ~170–210 s**, not just noisy
— a bias, not variance. That pointed at target construction rather than model
tuning.

**Leading root cause, empirically confirmed to explain most of it:**
`common/censoring.py::add_targets` **drops** post-failure rows (`raw < 0`,
i.e. `t > t_fail`) entirely rather than keeping them with `y` clipped to 0.
Recomputing targets with those rows **kept and clipped to 0 instead of
dropped** drops `censored_frac_test` from **0.7908 → 0.6895** — closing
roughly two-thirds of the gap to the predecessor's 0.64. Mechanism: dropping
those rows removes a batch of "easy" near-zero-TTF samples from the
approaching population, which (a) shrinks the non-censored row count per
failing trajectory relative to the always-censored classes (inflating
`censored_frac_test`), and (b) inflates the measured approaching MAE by
excluding the easiest samples from it. **The `y_t = min(t_fail-t, τ)` formula
(Eq. 1, plan §3.3) never says to drop post-failure rows — that drop was our
own reading of "post-failure telemetry is not a prediction problem," not a
verified requirement.**

**Residual, unresolved (~5 points, 0.6895 vs 0.64):** at least one more
difference is unaccounted for. Top suspects, none independently verifiable:
RF hyperparameters (`n_estimators=150, max_depth=12, min_samples_leaf=4` in
`experiments.py::fit_rf`) and feature-window sizes (`N_LAGS=10, ROLL_WIN=5`)
— these were this repo's own assumptions, never confirmed against the actual
published spec.

**On verifying against the published paper directly:** attempted — the
article (nature.com/articles/s41598-026-52186-3) is paywalled; WebFetch
redirected through an idp.nature.com login gate and the "extracted Methods
text" that came back afterward was **not trustworthy on its own** — its RF
hyperparameters were suspiciously *identical* to the values already
hardcoded in this repo's own `experiments.py`, which reads as the fetch
model filling in a paywall page with plausible-sounding content rather than
real extracted text. This was **not** used to justify the diagnosis above.
It has since been corroborated a different way — see "GATE PASSED" below —
via independent recomputation, not by trusting the fetch.

## E1.1 sanity gate — GATE PASSED after fix (2026-07-11, real data, 10 seeds, no --fast)

**Fix applied to `common/censoring.py::add_targets`:** post-failure rows
(`t > t_fail`) are now KEPT with `y = clip(min(t_fail-t, τ), 0, τ)` instead of
being dropped. `splits/split_seed42.json` was deleted and regenerated so the
stratified split is drawn from the now-complete (no-longer-vanishing)
trajectory set.

```
mae_mean: 78.11 s  (95% CI [78.05, 78.17])   predecessor: 73.23 s  ±10% tol = [65.9, 80.6]  -> PASS
approaching_mae: 110.5 s                      (was 197.3 s pre-fix)
censored_frac_test: 0.6579                    predecessor: ≈0.64  (band 0.64-0.69)          -> PASS
n_test rows: 541,120                          predecessor: ≈538k (1.75M train / 604x890)    -> PASS (~0.7% over)
r2 (last seed): 0.838                         (was 0.642 pre-fix)
```

**All three acceptance criteria met. GATE PASSED. E1.2 onward is unblocked.**

**Independent corroboration of the split/sample-count numbers (real evidence,
not the paywall fetch):** post-fix, `n_train_rows=1,747,960` (predecessor
"1.75M", 0.12% off) and `n_test_rows=541,120` (predecessor "538k", 0.66%
over) — both close enough to be the same construction. Per-class test
trajectory counts are now perfectly balanced at **152/152/152/152**
(no_failure/ecl/edfa/nli) — the ~18 vanished early-failure NLI trajectories
flagged pre-fix have reappeared, confirmed. **This corroboration comes from
our own independent rerun matching predicted invariants, which is real
verification — the earlier paywall-fetch content is still not something to
trust on its own, but it's now moot for the split/sample-count question.**

**Split-rounding fix applied and split JSON FROZEN (2026-07-11).**
`splits.py::make_split` now computes `n_va=round(0.15*n)`,
`n_te=round(0.20*n)` directly and gives `train` the remainder (was:
`n_tr=round(0.65*n)`, remainder to `test`) — this lands exactly on
492/113/151 per class = **1968/452/604**, matching the predecessor exactly
(previously 1964/452/608, off by 4). `splits/split_seed42.json` was deleted
and regenerated under the fix. **E1.1 rerun on this final split:**

```
mae_mean: 78.04 s  (95% CI [77.99, 78.10])   predecessor: 73.23 s ± 10% = [65.9, 80.6]  -> PASS
n_test: 537,560                               predecessor: ≈538k                         -> essentially exact
censored_frac_test: 0.6589                    predecessor: ≈0.64                          -> PASS
approaching_mae: 110.1 s,  r2: 0.838
```

**This is the LAST permitted change to `splits.py`/the split JSON. From here
to the end of the paper, `splits/split_seed42.json` is FROZEN** — every
subsequent experiment (E1.2 onward, and any later re-run of E1.1) must load
this exact persisted assignment, never regenerate it.

**On RF hyperparameters (`n_estimators=150, max_depth=12, min_samples_leaf=4`)
and feature windows (`N_LAGS=10, ROLL_WIN=5`):** these were already in
`config.py`/`experiments.py` before this investigation (Omar, as a
predecessor-paper co-author, set them at scaffolding time). They are now
considered **validated** — not because of the paywall fetch, but because the
E1.1 gate is *itself* the designated comparability check per CLAUDE.md rule 4,
and it now passes cleanly with these exact values. `N_LAGS=10` specifically is
also independently confirmed by the row-count match above (890 = 900 − 10).

## CQR engine swap: sklearn GradientBoostingRegressor → XGBoost-CUDA (2026-07-11)

**Theory point (why this is safe to swap):** conformal prediction's coverage
guarantee comes from the *calibration* step (the conformal quantile of
calibration-set residuals/scores), not from the underlying quantile learner.
Any learner — sklearn GBR, XGBoost, a linear model — yields valid marginal
coverage after calibration; a better/worse learner only changes interval
*width* (efficiency), never validity. This is why the CQR engine can be
swapped without touching `calibrate()`/`predict_interval()` or any downstream
metric — only `CQR.__init__`'s three learners changed (`common/conformal.py`).

**Why swap:** RF-based experiments (E1.1–E1.3, `n_jobs=-1`) are CPU-fast. CQR
(E1.4–E1.7) fits 3 gradient-boosted quantile learners × 10 seeds on ~1.75M
rows — sklearn's GBR is single-threaded/sequential-boosting with no `n_jobs`,
making this the actual bottleneck. XGBoost's `reg:quantileerror` objective
with `tree_method='hist', device='cuda'` puts the RTX 4060 to work with the
same objective semantics.

**Speed measurement:** at 50 estimators / full 1.75M training rows / 1 seed,
sklearn GBR (3 models) took **2036 s**; XGBoost-CUDA took **6.5 s** — a
**~313x** speedup. At the true setting (200 estimators) on a 10%
trajectory-level train subsample (196/1968 trajectories, 174,440 rows),
sklearn took **344.7 s**; XGBoost-CUDA took **3.6 s** — **~96x**. Full-scale
(200 est., full 1.75M rows) sklearn would run an estimated 1–2+ hours per
seed; XGBoost-CUDA completes the same in seconds. This is the number worth a
sentence in the paper's reproducibility notes.

**Coverage/width comparison — honest result, not a clean confirmation.**
Two checks were run:

| setting | engine | coverage | mean width | median width | widest class |
|---|---|---|---|---|---|
| 50 est., full 1.75M rows | sklearn GBR | 0.99996 | 772.3 | **900.0** (cap) | ecl (894.5) |
| 50 est., full 1.75M rows | XGBoost-CUDA | 0.9872 | 574.0 | 592.5 | nli (749.3) |
| 200 est., 10% rows (174k) | sklearn GBR | 0.9834 | 744.9 | **900.0** (cap) | ecl (876.2) |
| 200 est., 10% rows (174k) | XGBoost-CUDA | 0.9907 | 636.6 | 705.7 | nli (848.2) |

Going from 50→200 estimators narrowed the mean-width gap (35%→17%) but did
**not** fix sklearn's core pathology: median width still pins at exactly the
900 s cap, and the per-class width ranking stays **inverted** — sklearn puts
the always-censored classes (ecl, no_failure) as widest, XGBoost puts the
genuinely-failing classes (nli, edfa) as widest, which is what's physically
expected (failing classes have real intrinsic TTF uncertainty; censored
classes should be easy/narrow). **The original hypothesis — "just needs more
convergence" — is therefore not confirmed.** The full matched-scale check
(200 est., full 1.75M rows for sklearn, ~1-2h) was not run; Omar's call was to
adopt XGBoost on the evidence in hand rather than spend that time reconciling.

**Decision: adopt XGBoost-CUDA for all CQR-based experiments (E1.4–E1.7,
later E1.10), report this one engine consistently in the paper.** Rationale:
(1) conformal validity holds regardless, per the theory point above — both
engines' coverage is ≥ nominal; (2) XGBoost's intervals are not just
narrower but *qualitatively correct* (physically sensible per-class
ordering) where sklearn's are not, at every setting tested; (3) the speed
difference is 2–3 orders of magnitude. sklearn GBR remains available in git
history if a reviewer ever asks for a same-engine-as-predecessor ablation,
but is not used for any reported number going forward. RF experiments
(E1.1–E1.3, TwoStageCQR's stage-1 classifier) are unaffected — still
sklearn/CPU.

## E1.2–E1.7 on real data, frozen split, full seeds, no --fast (2026-07-11)

### E1.2 — naive sample-level split conformal

```
alpha: 0.10   level: sample
coverage: 0.8927  (95% CI [0.8919, 0.8936])
mean_width: 464.4  (95% CI [464.0, 464.7])
```

**Prediction (a) confirmed: coverage < 0.90.** Sample-level calibration
under-covers at 89.27%, missing the 90% nominal target. This is the
exchangeability violation plan §3.3 anticipated: timesteps within one
trajectory are temporally dependent, not i.i.d., so a single residual-based
quantile calibrated across all samples doesn't hold marginal validity at the
sample level. Motivates E1.3 (trajectory-level calibration) below.

### E1.3 — trajectory-level split conformal

```
alpha: 0.10   level: trajectory
coverage: 0.9979  (95% CI [0.9979, 0.9980])
mean_width: 1460.5  (95% CI [1457.3, 1463.7])
```

**Prediction (a) confirmed, second half: coverage ≥ 0.90.** Trajectory-level
(max-score) calibration restores validity — comfortably, at 99.79%, i.e.
conservative/over-covering rather than tight. Cost: mean width more than
triples vs E1.2 (1460.5 vs 464.4). This is the expected E1.2-vs-E1.3
motivating contrast for the paper (naive recipe under-covers →
trajectory-level fix over-corrects) and matches the qualitative pattern
already seen on synthetic data (0.995, conservative/wide). CQR (E1.4) is the
main method precisely because it should recover *both* validity and
tighter, class-adaptive width — this pair of numbers is the baseline it
needs to beat.

### E1.4 — CQR (main method), XGBoost-CUDA, 10 seeds

```
alpha: 0.10
coverage: 0.9837  (95% CI [0.9835, 0.9840])
mean_width: 536.1  (95% CI [534.2, 538.1])

by-class (last seed):
  ecl:        coverage 1.000  mean_width 398.3  median 389.5
  edfa:       coverage 0.978  mean_width 609.3  median 681.0
  nli:        coverage 0.956  mean_width 742.6  median 918.9
  no_failure: coverage 1.000  mean_width 387.7  median 360.8
```

**CQR beats the E1.3 baseline on both axes** — valid (0.984 ≥ 0.90) *and*
much tighter (536.1 vs 1460.5 mean width) — confirming CQR recovers both
validity and efficiency, the headline claim for the main method.

**Prediction (b) — NOT confirmed as stated (marginally).** The prediction
was "widths widest for EDFA"; the measured widest class *marginally* is
**NLI** (742.6), not EDFA (609.3). This is not a one-off: the same
NLI-widest ordering already appeared in *both* sklearn-vs-XGBoost
engine-validation checks above, so it's reproducible under XGBoost-CUDA,
not noise. ~~Two candidate explanations, neither confirmed: (1) the
predecessor's published point-MAE has EDFA harder than NLI (127.1 s vs
91.1 s), but conformal width is driven by the *tail*/max of the
nonconformity-score distribution under trajectory-level (max-score)
calibration, which can rank differently than mean point-error; (2) this
session's own raw-data inspection found NLI's OSNR decline often looks like
an abrupt **step** rather than EDFA's smooth exponential decay — a
sudden-onset failure is plausibly harder for lag/rolling-window features to
anticipate in advance, inflating calibration scores even if average point
error is lower.~~ **CORRECTED (width correction pass, 2026-07-12): both
hypotheses were wrong — NLI is NOT intrinsically harder. The marginal gap
is 100% a composition (mixture) effect, quantitatively proven by
counterfactual reweighting: swapping only the two classes' sample mixes
reverses the gap's sign. Conditionally (at matched stratum), EDFA is the
wider/harder class, consistent with the predecessor after all. See the
"Width-analysis correction pass" section below.**

### E1.5 — censoring treatments A (two-stage) vs B (interval-censored)

```
Treatment A (two-stage):        coverage 0.9891  mean_width 332.2  median_width 83.6   stage1_val_err 0.1047
Treatment B (interval-censored): coverage 0.9839  mean_width 536.8  median_width 579.5
[2026-07-12 clip update: A unchanged under [0,τ] clipping (already in-domain
by construction); B clipped mean_width 492.9 / median 542.8, coverage
bit-identical — clipped B width is the paper number.]
```

**Prediction (c), first half confirmed: both treatments ≥ 0.90.** A=0.989,
B=0.984, both valid. Treatment A is also markedly more *efficient*
(mean_width 332.2 vs 536.8; median 83.6 vs 579.5) — the low median for A
reflects its degenerate-interval design: confidently-censored/approaching
samples get narrow or zero-width intervals, only the ambiguous band pays the
full width, pulling the mean up without dragging the median with it.

**Prediction (c), second half NOT confirmed: stage-1 error is 10.47%, not
near-zero.** The plan's expectation (predecessor Table III: ECL/no-failure
point-MAE ≈ 0) doesn't transfer cleanly to the binary censored-vs-approaching
classifier's error rate — MAE≈0 on a point regression task and near-zero
misclassification on a binary routing task are related but distinct claims.
**This doesn't break Treatment A's validity, though** — coverage is still
98.9% despite ~1-in-10 samples being misrouted, which is exactly the
robustness the three-route design (not a naive two-route split) was built
for: see "Design decisions" above — an ambiguous middle band (ordinary CQR
interval, upper inflated to τ) absorbs stage-1 mistakes instead of
propagating them into miscoverage. Worth reporting both numbers honestly in
the paper: routing isn't as clean as hoped, but the method is robust to it
by construction.

### E1.6 — Mondrian per-class calibration

```
overall:    coverage 0.9926  mean_width 544.5  median_width 548.2
ecl:        coverage 1.000   mean_width 326.9   median 325.8
edfa:       coverage 0.988   mean_width 675.1   median 751.0
nli:        coverage 0.983   mean_width 859.8   median 1032.7
no_failure: coverage 1.000   mean_width 316.2   median 287.2
```

All four per-class coverages are ≥ 0.90 (class-conditional guarantee holds).
**Third independent confirmation that NLI is *marginally* wider than EDFA**
under XGBoost-CUDA (859.8 vs 675.1) — same ordering as E1.4 and both engine-
validation checks above. Given it now shows up in four separate runs across
two different calibration schemes (plain CQR and Mondrian), this is not
sampling noise; ~~it's a stable property of this pipeline's NLI/EDFA
relative difficulty~~ **CORRECTED (2026-07-12): it's a stable property of
the two classes' sample COMPOSITION, not of relative conditional
difficulty — see the "Width-analysis correction pass" section below.**

### E1.7 — CRC/LTT actuation vs fixed-60s rule (α_risk = 0.05)

**Stable-validation-trajectory check, prediction (d) confirmed:** 302 of 452
val trajectories are stable (never cross 15 dB) — well above the ≥59 needed
to certify α_risk=0.05 at δ=0.05 (Clopper–Pearson), and higher than the ~226
rough estimate in "Design decisions" above. By class: no_failure 113/113,
ecl 112/113, edfa 53/113, nli 24/113 — all close to the Table-I-derived
expectations.

```
LTT calibration: lambda=40.0   fmr_val=0.0265   fmr_ucb=0.0473  (<= 0.05, CERTIFIED)

                    certified rule    fixed-60s rule
false_migration_rate   0.0352            0.0553
miss_rate              0.1311            0.1068
n_caught               179               184
lead_mean (s)          33.98             54.38
lead_p5 (s)            4.0               12.0
frac_lead_gt_budget    0.9162            0.9783
```

**Prediction (d) confirmed: certified beats fixed on FMR, with a genuine,
honestly-reported trade-off elsewhere.** The certified rule achieves a
**lower** empirical FMR than the predecessor's ad-hoc fixed-60s rule (3.52%
vs 5.53%) *and* comes with a formal certificate (UCB 4.73% ≤ the 5% target);
the fixed rule's FMR would itself have breached a 5% budget were one
claimed, with no guarantee either way. This is the paper's core actuation
claim (novelty #2, plan §3.2) — directly confirmed on real data.

**The honest cost:** the certified rule has a **higher** miss rate (13.1%
vs 10.7%) and **shorter** lead times (mean 34.0 s vs 54.4 s; p5 4.0 s vs
12.0 s) — it fires later/more conservatively to keep the false-migration
rate down and certified. `frac_lead_gt_budget` is still high for both
(91.6% vs 97.8% of *caught* failures clear the 6.7 s IaC budget), so the
operational claim survives, but report this as a real trade-off, not a
clean win-on-everything — matches the plan's own honest-scoping style
(§3.7) and gives the Discussion section a concrete, non-hand-wavy trade-off
to state plainly.

### E1.8 — guaranteed lead-time vs 6.7 s IaC budget (2026-07-12)

```
certified rule (q50 gate, alpha_risk=0.05, lambda=40 — identical alarms to E1.7, consistency check passed)
n_caught: 179
empirical lead:   mean 33.98  median 27.0  p5 4.0   frac > 6.7 s: 0.9162
GUARANTEED lead:  mean 0.0    median 0.0   p5 0.0   frac > 6.7 s: 0.0000
guaranteed_leq_true_frac: 1.0 (trivially — the bound is 0 everywhere)
```

**MAJOR NEGATIVE FINDING, reported honestly: the SYMMETRIC-interval conformal
lower bound at alarm moments is vacuous.** For all 179 caught failures, the
CQR lower bound at the alarm moment is exactly 0 s. Mechanism: with
trajectory-level max-score calibration, q̂ is hundreds of seconds (E1.4 mean
width 536 s); the lower bound lo = q̂_lo(x) − q̂ goes deeply negative near
failure and clips to 0. ~~So plan §3.2 novelty #3 as literally stated ("the
lower interval bound exceeded the 6.7 s budget in X% of true failures")
currently yields X = 0% ... the "guaranteed lead time" metric needs a
dedicated, less-conservative lower-bound construction before it can carry
any weight in the paper. Do NOT drop the metric silently — either fix the
construction or reframe novelty #3 around the certified actuation gate.~~
**RESOLVED by E1.8b (2026-07-12, see its section below): an ALARM-MOMENT
one-sided conformal lower bound restores the headline — 90.8% of caught
failures carry a guaranteed lead > 6.7 s at the recommended (q=0.25,
α_risk=0.10) operating point. The E1.8 zero stays in the paper as the
motivating comparison: naive marginal intervals cannot certify lead time;
alarm-moment calibration can.**

### E1.8b — alarm-moment one-sided conformal lower bound (2026-07-12)

**Construction (results/e1.8b/result.json).** Validation trajectories split
50/50, seeded (SPLIT_SEED=42), class-stratified: **V1** (152 stable) is used
ONLY for LTT λ-calibration of the gate; **V2** (78 failing-trajectory alarm
scores per cell) ONLY for lower-bound calibration; test ONLY for reporting.
On V2, at each alarm on a failing trajectory, one score s = q_lo(x_alarm) −
y_alarm (q_lo = the RAW train-fit lower-quantile head, never conformalized);
q̂_side = conformal (1−α)-quantile of these scores; at any alarm,
LB = max(q_lo(x) − q̂_side, 0).

**Validity argument (record for Methods):** once λ is fixed on V1
(independent data), the alarm rule is a fixed deterministic function of a
trajectory's feature sequence; trajectories are i.i.d. under the benchmark
design; hence the alarm-moment scores on V2's failing trajectories are
exchangeable with those on test failing trajectories, giving
P(y_alarm ≥ LB) ≥ 1−α **conditional on: the trajectory fails AND the gate
alarms on it**. False alarms have no failure time to bound — say this
plainly; the FMR side of false alarms is covered by the LTT certificate,
not by this bound.

**Results (α=0.10 for the bound; n_scores_V2 = 78 per cell — far above the
≥10 floor, so no α=0.20 sensitivity needed):**

```
cell (q, α_risk)  λ(V1)  LB cover  LB med   frac LB>6.7s   frac LB>6.7s   miss   emp.lead
                          (≥0.90)   (s)     (all f-alarms)  (caught only)         (caught, med)
0.50, 0.05        25     0.971     0.0      0.000          0.000          28.6%  19.0
0.25, 0.10        50     0.961     19.3     0.820          0.908          10.2%  52.0
0.50, 0.10        70     0.976     17.8     0.776          0.859          10.2%  50.0
0.75, 0.10        105    0.971     19.1     0.782          0.870          10.2%  53.0
```

**The headline is RESTORED at the recommended operating points.** Paper
sentence: *"At the recommended certified operating point (gate q=0.25,
α_risk=0.10), with 90% confidence the guaranteed minimum remaining time at
the alarm moment exceeded the 6.7 s orchestration budget in 90.8% of caught
failures (82.0% of all failing-trajectory alarms), with empirical
alarm-moment bound coverage 0.96 against the 0.90 target."* Versus the E1.8
symmetric-interval baseline of 0% — the motivating contrast.

**Attribution diagnostic (open item 3's question — settled).** q̂_side =
**0.0 in every cell**: the raw q_lo head is already ≤ y at ≥90% of V2 alarm
moments, so calibration required zero correction — calibration was NEVER
the limitation. The α_risk=0.05 cell's vacuity is **gate-bound coupling,
not a global model limitation**: its tight gate (λ=25) fires so close to
failure that raw q_lo itself has collapsed (median 0.0 at its alarm
moments), and no calibration can raise a zero prediction. The looser
certified gates (α_risk=0.10, λ=50–105) fire earlier, where raw q_lo is
still 15–20 s → non-vacuous bounds. **The fixed-horizon reframe is
therefore NOT needed** — kept in the back pocket as fallback only; alarm
moments remain the operational decision points and the guarantee now works
there at the operating points the paper actually recommends.

**Honest protocol notes:** (1) λ from V1-only is tighter than E1.10's
full-validation λ (25 vs 40 at α_risk=0.05; 50/70/105 vs 70/95/140 at 0.10)
— halving the LTT data costs conservatism. At α_risk=0.10 the operational
cost is small (miss 10.2% vs E1.10's 8.7%); at α_risk=0.05 it is large
(miss 28.6% vs 13.1%) — another reason the α_risk=0.10 row is the
recommended one. Any cell reporting guaranteed lead time must use this
V1/V2 protocol consistently; do not mix E1.10's full-val λ with an E1.8b
bound. (2) LB coverage 0.96–0.98 vs 0.90 target: valid and somewhat
conservative, as expected from a 78-score calibration set.

**Narrative fact for the paper (item 8 of the correction pass):** the upper
bound is pinned at τ in every TTF bin (correction pass, panel 2), so on
failing classes the intervals are effectively **one-sided [LB, τ)** — all
interval information lives in the lower bound. This makes the alarm-moment
lower-bound construction the natural CENTERPIECE of the interval story, not
a patch: the paper's arc is (i) symmetric two-sided intervals are valid but
their lower edge is destroyed by trajectory-max conservatism exactly at
decision moments (E1.8 = 0%); (ii) the interval geometry says everything
lives in the lower bound anyway; (iii) so calibrate the lower bound
directly at the decision moments — one-sided, alarm-moment conformal —
and the guarantee becomes operational (E1.8b = 90.8% caught-only).

### E1.9 — cross-domain shift stress test (real ↔ synthetic)

```
                      coverage(raw)  cov(clipped to tau_eval)  cov(approaching-only)
real  in-domain          0.9839            0.9839                    0.9527
real  -> synth           0.2542            0.7717                    0.4962
synth in-domain          0.9953            0.9953                    0.9895
synth -> real            0.2744            0.2744                    0.8045
```

**Prediction confirmed: coverage breaks under shift — and now it's
quantified.** Raw cross-domain coverage collapses to ~25–27% in both
directions (vs ~98–99% in-domain). Decomposition: (1) the **τ-cap mismatch
dominates** — a τ=900-trained model predicts intervals far above synth's
y=300 cap (real→synth), and a τ=300-trained model can never reach real's
censored y=900 (synth→real; 64% of real samples are censored, putting a hard
~0.34 ceiling on raw coverage there). (2) Even after removing the cap
artifact (approaching-only), coverage still degrades badly: 0.953→0.496
(real→synth) and 0.990→0.805 (synth→real) — a genuine exchangeability
violation, not just bookkeeping. Clipping intervals onto [0, τ_eval] (i.e.
telling the model the target domain's cap) rescues real→synth to 0.77 but
does nothing for synth→real (the failure there is intervals sitting wholly
below y). Paper framing: state plainly that conformal guarantees are
in-distribution promises; quantify with this table; do not soften.

### E1.10 — the conservatism frontier (gate-q × α_risk sweep)

```
q     α_risk  certifiable  λ     cert.bound  emp.FMR  miss    n_caught  lead_mean  frac>6.7s
0.25  0.01    NO           —     —           —        —       —         —          —
0.25  0.05    yes          20    0.0473      0.0327   0.1456  176       32.4       0.909
0.25  0.10    yes          70    0.0948      0.0754   0.0874  188       87.0       0.989
0.50  0.01    NO           —     —           —        —       —         —          —
0.50  0.05    yes          40    0.0473      0.0352   0.1311  179       34.0       0.916
0.50  0.10    yes          95    0.0910      0.0754   0.0874  188       82.1       0.995
0.75  0.01    yes          20    0.0099      0.0050   0.7184  58        17.9       0.672
0.75  0.05    yes          75    0.0473      0.0352   0.1262  180       38.4       0.933
0.75  0.10    yes          140   0.0985      0.0754   0.0874  188       84.4       0.995
(fixed 60-s rule reference: emp.FMR 0.0553, miss 0.1068, lead_mean 54.4, frac>6.7s 0.978)
```

Reading the frontier honestly:
- **α_risk=0.10 cells beat the fixed rule on BOTH miss rate (8.7% vs 10.7%)
  and lead time (82–87 s vs 54.4 s)** — all three gate quantiles converge to
  the same test operating point — at the cost of higher empirical FMR
  (7.5% vs 5.5%), but *with* a certificate (bound ≤ 10%) the fixed rule
  lacks. This is the "matches/beats" answer: **yes, at α_risk=0.10.**
- At α_risk=0.05 (empirical FMR 3.3–3.5%, well below the fixed rule's
  5.5%), the certified cells trade away miss rate (12.6–14.6% vs 10.7%) and
  lead (32–38 s vs 54.4 s). No certified cell dominates the fixed rule on
  all three axes simultaneously — the fixed rule sits at an *uncertified*
  point interior to the certified frontier (an α_risk between 0.05 and 0.10
  would likely straddle it). That's the paper's core operational table:
  the operator buys a certificate and a dial, not a free lunch.
- **α_risk=0.01 is certifiable only at q=0.75** (λ=20, zero val false
  migrations, Clopper–Pearson bound 0.0099 ≤ 0.01 — n_stable_val=302 is
  *just* above the n≥298 needed, matching design decision #3's arithmetic)
  and is operationally near-useless: 71.8% miss. Lower gate quantiles never
  certify at 1% because even λ=5 already produces a val false migration.
  Report this cell — it shows exactly where certification runs out of data.
- λ/LTT calibrated on validation only; test used exclusively for reporting.
  Statistical hygiene rule honored throughout (also in E1.8/E1.9).

### width_by_ttf — NLI-vs-EDFA width, matched by time-until-failure (Discussion)

**NOTE (2026-07-12): the numbers in this block were computed with UNCLIPPED
intervals (widths up to 1000 s exceed the τ=900 domain) and are superseded
by the clipped table in the "Width-analysis correction pass" section below.
The qualitative conclusion (composition effect) survives and is now
quantitatively proven there.**

```
mean CQR width by TTF bin (failing test trajectories, pre-failure samples only)
[SUPERSEDED — unclipped]:
bin (s):      0-15    15-30   30-60   60-120  120-240  240-480  480-900
edfa:         1000.1  991.2   973.7   934.5   862.6    737.2    542.0
nli:           971.6  965.6   949.4   911.4   843.0    697.0    441.2
(figure: results/width_by_ttf/width_vs_ttf.pdf — regenerated with clipped
intervals + a second bounds panel in the correction pass)
```

**The E1.4/E1.6 "NLI widest" open item is RESOLVED — it's a composition
effect, and prediction (b) was right after all at matched difficulty.** At
every matched time-until-failure bin, EDFA is *wider* than NLI (by ~30–100 s)
— consistent with the predecessor's difficulty ranking (EDFA MAE 127.1 >
NLI 91.1). The class-*marginal* width ranking (NLI > EDFA in E1.4/E1.6)
comes from where each class's samples sit: NLI fails earlier (mean t_fail
439 vs 642) and crosses more often (81.6% vs 52.2%), so its sample mix
concentrates differently across the TTF/post-failure/stable spectrum — a
Simpson's-paradox-style inversion. The specific hypothesis tested ("NLI
width stays high until acceleration onset, EDFA shrinks earlier") is
**refuted** on both counts: EDFA ≥ NLI at every bin, and *neither* class's
width shrinks toward failure — both RISE monotonically as TTF → 0
~~(542→1000 and 441→972), i.e. conditional TTF dispersion grows near
failure~~ **CORRECTED (2026-07-12): with properly clipped intervals the
rise is 505→900 / 405→900, and the mechanism is now precisely
characterized — the upper bound is PINNED at the τ=900 cap in every TTF
bin, so all width signal is the LOWER bound collapsing toward 0 as failure
nears; see the correction pass below.** Paper
treatment: report the E1.4 marginal table AND this matched-TTF diagnostic
side by side; it converts an apparent contradiction with the predecessor
into a clean two-paragraph Discussion point about marginal vs conditional
width. Also explains why the certified gate's floor behavior (design
decision #2) was right: intervals are widest exactly where decisions happen.

### Width-analysis correction pass (2026-07-12)

Five-point correction pass on the CQR width reporting path; all numbers
below are real-data, frozen split, seed 0 unless noted.

**1. Quantile crossing: NONE, anywhere.** Across all 10 E1.4 seeds, the raw
quantile heads never cross (head_crossing_frac = 0.0, max gap 0.0 s) and no
final conformalized interval has lo > hi. Same for E1.6's shared learners
and the width-analysis fit (n_final_crossed = 0; the sort-fix code path
exists but was never exercised). XGBoost's `reg:quantileerror` heads are
well-ordered on this data — crossing is not a confound for any width number.

**2. Domain clipping to [0, τ]: coverage bit-identical, widths shrink ~8%.**
As theory requires (every true y ∈ [0, τ], so projecting intervals onto the
domain cannot lose a covered point), clipped coverage is *exactly* equal to
raw in both experiments (E1.4: 0.983713 both, all-seed CIs identical;
E1.6: 0.992604 both — asserted in code, not just eyeballed). No coverage
was gained either — no interval sat wholly outside the domain. **Clipped
widths are the paper numbers from now on:**

```
E1.4 (10 seeds):  mean width 492.5 [491.7, 493.2]   (raw was 536.1)
  by-class (last seed, clipped): no_failure 350.9 | ecl 361.4 | edfa 564.8 | nli 690.2
E1.6 (Mondrian):  overall 488.1                      (raw was 544.5)
  by-class (clipped): no_failure 316.2 | ecl 326.9 | edfa 590.3 | nli 719.2 (median = 900.0, cap-wide)
(E1.5-B widths are still reported raw — same clip could be applied when E1.5 is next rerun; minor.)
```

**3. Corrected width-vs-TTF curves (clipped, same binning):**

```
bin (s):      0-15    15-30   30-60   60-120  120-240  240-480  480-900
edfa width:   899.7   899.6   898.1   882.1   822.7    700.4    505.3
nli  width:   899.8   898.3   892.5   868.0   805.5    660.3    404.5
```

EDFA ≥ NLI in every bin beyond the two nearest-failure bins (where both
saturate at the 900 s cap and are indistinguishable). Same qualitative
conclusion as before, now on domain-valid numbers.

**4. Bounds geometry (new second panel in width_vs_ttf.pdf) — the intervals
are effectively ONE-SIDED.** The mean clipped UPPER bound is 900.0 — the
horizon cap — in *every* TTF bin for both failing classes; the mean LOWER
bound carries all the signal, rising from ≈0 near failure to 394.7 (EDFA) /
495.5 (NLI) in the 480–900 s bin. This is the paper's claim, now with a
figure: **the lower bound collapses near failure while the upper bound
honestly retains survival possibility (pinned at the cap); hence lead-time
guarantees that gate on the lower bound (E1.8) are vacuous precisely at
alarm moments — yet the same lower bound is informative (≈400–500 s) far
from failure.** ~~Implication for open item 3: a one-sided lower-bound
recalibration alone may not rescue E1.8 at alarm moments (the collapse is
near-failure-specific); reporting guaranteed lead at fixed pre-failure
horizons is a more promising reframe.~~ **CORRECTED by E1.8b: this concern
held only for the tight α_risk=0.05 gate (λ=25), whose alarms sit where
q_lo has collapsed. The recommended α_risk=0.10 gates alarm earlier, where
raw q_lo ≈ 15–20 s, and the one-sided alarm-moment recalibration works
(90.8% of caught failures with guaranteed lead > 6.7 s). Fixed-horizon
reporting demoted to fallback.**

**5. Composition decomposition — the marginal gap REVERSES under
counterfactual reweighting (this is the proof).** Strata = {7 pre-failure
TTF bins, post-failure, stable-trajectory}; each class's conditional
mean width reweighted by the other's stratum distribution:

```
                                mean clipped width (seed 0)
edfa observed marginal              566.7
nli  observed marginal              690.9    (gap: NLI +124.2 "wider")
edfa @ nli's sample mix             705.2    (> nli observed — sign flips)
nli  @ edfa's sample mix            544.3    (< edfa observed — sign flips)

pre-failure-only reweighting (literal TTF-mix swap):
edfa observed 697.7  vs  nli observed 697.3   (near-identical)
edfa @ nli TTF mix 736.5 ; nli @ edfa TTF mix 649.0
```

Swapping ONLY the sample mixes reverses the sign of the gap in both
directions → the E1.4/E1.6 marginal "NLI wider" ranking is **entirely
composition, zero conditional difficulty**. The dominant drivers, from the
per-stratum table (in results/width_by_ttf/result.json): NLI has 43.0% of
its samples post-failure (vs EDFA 16.3%) where intervals are the full
domain [0, 900] (vacuous-but-valid, width exactly 900.0), because NLI fails
earlier (mean t_fail 439 vs 642); EDFA has 42.4% stable-trajectory samples
(vs NLI 23.8%) at narrow ~305–311 s widths, because EDFA crosses less often
(52.2% vs 81.6%). Conditionally, EDFA is the wider/harder class —
prediction (b) and the predecessor's difficulty ranking were right at
matched strata all along.

### Consolidated E1.1–E1.10 results (real data, frozen split, 2026-07-11/12)

| exp | metric | value | prediction | verdict |
|---|---|---|---|---|
| E1.1 | MAE (mean, 10 seeds) | 78.04 s [77.99, 78.10] | within 73.23 ± 10% = [65.9, 80.6] | PASS |
| E1.1 | censored_frac_test | 0.6589 | ≈ 0.64 | PASS |
| E1.2 | sample-level coverage | 0.8927 | < 0.90 | PASS |
| E1.2 | mean width | 464.4 | — | — |
| E1.3 | trajectory-level coverage | 0.9979 | ≥ 0.90 | PASS |
| E1.3 | mean width | 1460.5 | — | — |
| E1.4 | CQR coverage (raw = clipped) | 0.9837 | ≥ 0.90 | PASS |
| E1.4 | CQR mean width (clipped = paper number) | 492.5 (raw 536.1) | tighter than E1.3 | PASS |
| E1.4 | widest class (marginal) | nli (clipped 690.2) | edfa | composition effect — resolved, see correction pass |
| E1.4/E1.6 | quantile crossing (heads + final) | 0.0 everywhere | — | clean |
| E1.5 | Treatment A coverage | 0.9891 | ≥ 0.90 | PASS (clip no-op: already in-domain) |
| E1.5 | Treatment B coverage (raw = clipped) | 0.9839 | ≥ 0.90 | PASS (clipped width 492.9, paper number) |
| E1.5 | stage-1 val error | 0.1047 | near-zero | **NOT CONFIRMED** |
| E1.6 | overall coverage (Mondrian) | 0.9926 | per-class ≥ 0.90 | PASS |
| E1.6 | widest class | nli (859.8) | — | consistent with E1.4 |
| E1.7 | stable val trajectories | 302 / 452 | ≥ 59 (expected ~226) | PASS (exceeds) |
| E1.7 | certified FMR (test) | 0.0352 | < fixed-rule FMR | PASS |
| E1.7 | fixed-60s FMR (test) | 0.0553 | — | — |
| E1.7 | certified vs fixed miss rate | 0.1311 vs 0.1068 | — | trade-off, reported honestly |
| E1.7 | certified vs fixed lead_mean | 34.0 s vs 54.4 s | — | trade-off, reported honestly |
| E1.8 | guaranteed lead > 6.7 s (frac), symmetric bound | **0.000** | headline claim | vacuous — superseded by E1.8b (kept as motivating baseline) |
| E1.8 | empirical lead > 6.7 s (frac) | 0.9162 | — | matches E1.7, consistency check |
| E1.8b | LB coverage at alarm moments (all 4 cells) | 0.961–0.976 | ≥ 0.90 | PASS |
| E1.8b | guaranteed lead > 6.7 s, caught, (q=0.25, α_risk=0.10) | **0.908** | headline claim | **RESTORED** (0.859–0.908 across the α_risk=0.10 row) |
| E1.8b | q̂_side (all cells) | 0.0 | — | calibration needed zero correction; E1.8 vacuity was gate-bound coupling |
| E1.9 | real→synth coverage (raw / appr-only) | 0.254 / 0.496 | breaks | CONFIRMED (quantified) |
| E1.9 | synth→real coverage (raw / appr-only) | 0.274 / 0.805 | breaks | CONFIRMED (quantified) |
| E1.10 | any certified cell ≥ fixed rule on miss+lead | α_risk=0.10: miss 8.7% vs 10.7%, lead 82–87 s vs 54.4 s | — | YES (at emp. FMR 7.5% vs 5.5%, certified ≤10%) |
| E1.10 | α_risk=0.01 certifiability | only q=0.75 (miss 71.8%) | — | data-limit edge, reported |
| width | EDFA vs NLI at matched TTF (clipped) | EDFA wider in every non-cap-saturated bin | edfa hardest | RESOLVED — counterfactual reweighting REVERSES the marginal gap (566.7→705.2 / 690.9→544.3) |
| width | upper bound vs TTF | pinned at 900 cap in every bin | — | intervals effectively one-sided [lo, τ]; explains E1.8 vacuity |

**Open-items ledger after E1.8–E1.10 + width correction pass (2026-07-12):**
(1) ~~NLI wider than EDFA~~ **RESOLVED and quantitatively PROVEN** by the
width correction pass — pure composition effect; counterfactual reweighting
reverses the gap's sign in both directions. Conditionally EDFA is wider,
consistent with the predecessor. Paper numbers now use clipped widths.
(2) Treatment A's stage-1 classifier has 10.5% routing error, not near-zero
— unchanged; state honestly in the paper (validity unaffected).
(3) ~~E1.8's guaranteed lead-time is vacuous — novelty #3 unsupported~~
**RESOLVED by E1.8b (2026-07-12): alarm-moment one-sided conformal lower
bound restores novelty #3 at the recommended operating points (90.8% of
caught failures with guaranteed lead > 6.7 s at q=0.25/α_risk=0.10; bound
coverage 0.96 vs 0.90 target). Attribution settled: q̂_side = 0 in every
cell — calibration was never the limitation; the α_risk=0.05 vacuity is
gate-bound coupling (tight gate alarms after q_lo collapses). Paper uses
the V1/V2 protocol for any guaranteed-lead number.**
(4) ~~Minor: E1.5-B widths still reported raw (unclipped)~~ **DONE
(2026-07-12): E1.5 rerun with clipping — Treatment A numbers identical
(already in-domain by construction, assert passed), Treatment B mean width
536.8 → 492.9 clipped, coverage bit-identical (0.9839).**

## Immediate next actions (in order)

1. ~~OMAR: download Mendeley 10.17632/y3pspy7j83.1 → `data/mendeley/`; run
   `python -m common.data_loader --check`; fill COLUMN_MAP / CLASS_MAP.~~ DONE
   this session — see "Real-data parsing" above.
2. ~~OPUS: sanity-gate — E1.1 on real data must land near the published 73.2 s
   MAE ± 10%.~~ **RUN, GATE FAILED, then FIXED and GATE PASSED** this session
   — see diagnosis + fix above.
3. ~~OPUS/OMAR: apply the censoring.py fix and rerun the gate.~~ DONE this
   session (78.11 s, within tolerance).
4. ~~OPUS: fix `splits.py::make_split`'s rounding order so partitions land on
   exactly 1968/452/604.~~ DONE this session — split JSON regenerated and
   NOW FROZEN for the rest of the paper. E1.1 rerun on the final split:
   78.04 s (within tolerance), n_test=537,560 (matches predecessor's "538k").
5. ~~OPUS: run E1.2–E1.7 on real data (full seeds, no --fast) on the frozen
   split, using the XGBoost-CUDA CQR engine swap.~~ DONE this session — see
   per-experiment results and interpretations above. Two predictions did not
   hold as stated (E1.4/E1.6 NLI-widest not EDFA-widest; E1.5 stage-1 error
   10.5% not near-zero) and are flagged as open items, not blockers.
6. ~~OPUS: implement and run E1.8, E1.9, E1.10.~~ DONE 2026-07-12, plus the
   `width_by_ttf` Discussion diagnostic — see sections above. Statistical
   hygiene held throughout: λ/LTT calibrated on val only, test used only
   for reporting. Results in `results/e1.8|e1.9|e1.10|width_by_ttf/`.
6b. ~~OPUS: width-analysis correction pass (crossing check, domain clipping,
   clipped re-plot, composition decomposition, strike-through corrections).~~
   DONE 2026-07-12 — zero crossing, coverage bit-identical under clipping,
   clipped widths adopted as paper numbers (E1.4 492.5, E1.6 488.1), the
   marginal NLI-vs-EDFA gap proven to be pure composition via counterfactual
   reweighting, and the one-sided [lo, τ] interval geometry documented
   (upper bound cap-pinned everywhere). E1.4/E1.6 result.json regenerated
   with raw+clipped+crossing fields; width_vs_ttf.pdf now two panels.
7. ~~OPUS (blocking for novelty #3): fix the guaranteed lead-time
   construction.~~ **DONE 2026-07-12 via E1.8b** (alarm-moment one-sided
   conformal lower bound, V1/V2 validation split): headline restored —
   90.8% of caught failures carry guaranteed lead > 6.7 s at the
   recommended (q=0.25, α_risk=0.10) cell, bound coverage 0.96 ≥ 0.90.
   E1.8's 0% stays as the motivating baseline. Closes open item 3.
8. OPUS: figures per plan §3.5 (matplotlib, vector PDF) — width_vs_ttf.pdf
   exists; the rest (architecture, fan plot, calibration diagonal, per-class
   bars, FMR comparison, frontier) still to make. Then paper drafting per
   §3.6 and the harsh-review pass per §8.2.

## Environment notes

- Container had sklearn 1.8 / numpy 2.4 / pandas 3.0; **no xgboost, no shap,
  no network** — hence hand-rolled conformal (which plan §3.8 preferred anyway)
  and sklearn GradientBoostingRegressor quantile learners. Optionally swap
  quantile learners to XGBoost `reg:quantileerror` as a speed upgrade (API
  kept isolated in conformal.py constructors).
- **Omar's machine (`.venv`), this session:** `pip install -r requirements.txt`
  run — numpy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, xgboost 3.3.0,
  shap 0.52.0, matplotlib 3.11.0, mapie 1.4.1 all installed. xgboost/shap ARE
  available here (unlike the container above) — no longer a hard blocker for
  the speed upgrade or SHAP figures.
- `--fast` shrinks GBRs for smoke tests only. Never use it for paper numbers.

---

## 2026-11-12 — R1 UNFREEZE (journal round 1, 3 × major revision)

Plan: `REVISION_PLAN_R1.md`. Inventory: `paper/idea1/REVIEW_MATRIX.md`.
Submitted baseline = `d4b1ab2` (`paper/idea1_flat_submission.zip`).

- No frozen JSON under `results/e1.*` is modified. All R1 outputs are NEW
  directories `results/r1_*` (to be frozen as `results-freeze-v7`); every
  JSON stamps split, protocol, seed(s), git_commit.
- Code change to a frozen experiment: `_stageb.run_e1_15` seed-42
  reproduction check now RAISES instead of warning (R1.3c). Behaviour on a
  passing run is unchanged.
- No per-sample predictions were saved by the frozen runs, so
  `idea1_conformal/_r1_cache.py` refits each of the 25 E1.15 splits ONCE on
  the identical code path (model seed 0) and raises unless the refit
  reproduces `results/e1.15` per_seed rows exactly. Split 42 passed
  (2026-11-12); timing ~8 min/split (RF point regressor 356 s dominates).
  Caches in `results/r1_cache/` (gitignored, regenerable).
- Deviation from plan E-G: [1] has no failure-type classifier; a new RF
  classifier with [1]'s RF hyper-parameters (150 trees, depth 12, leaf 4)
  is trained on the training partition.
- Stale manuscript counts traced: 1,747,960 rows / 152 per class come from
  the first allocation 1964/452/608 (see :406-421 above); true counts under
  both protocols are 1,751,520 train rows and 151 per class.

## 2026-11-13 — R1 Phases 2–4 complete; stopped at Checkpoint 2

- All 25 resplit refits reproduced `results/e1.15` (cache build ~3 h).
  Analyses `results/r1_{ea,eb,ec,ed,ed_paired,ee,ef,eg,ei,ei_baselines,
  recurrence}` written; every seed-42 reproduction assertion passed.
- Checkpoint 1 decisions (user, 2026-11-13): claim changes approved; LPB
  (c0 = 60/120/300 s, 120 primary, prespecified in `_r1_analyses.py`) is the
  headline interval result; LTT(α=0.10) ≡ tuned FMR≤0.05 stated; predecessor
  bib uses the Crossref author order; venue Scientific Reports; §IV-B
  sentence replaced by the user's wording.
- [1]'s heuristic baselines: the original implementation (predecessor
  project, `03_train_and_evaluate_real.py`) reproduces 441.70/438.11/436.84
  exactly; the gap is a 300 s fallback against a 900 s label cap
  (`results/r1_ei_baselines`; authors-only note `paper/idea1/
  BASELINE_DISCREPANCY.md`, gitignored).
- Recurrence diagnostics now have a JSON (`results/r1_recurrence`); pooled
  r² is 0.826, not the 0.888 quoted earlier (dropped from the paper).
- Manuscript rewritten in Scientific Reports structure (`main.tex`,
  `supplementary.tex`; tables `scripts/tables_r1.py`; build `build.sh`;
  diff `scripts/make_diff.py`; checker `scripts/check_numbers_r1.py`).
  Review-process documents are gitignored (confidential).
- NOT done: push of branch/tags to the public remote (needs user approval).
