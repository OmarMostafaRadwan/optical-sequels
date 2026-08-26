# CLAUDE.md — standing instructions for Claude Code in this repo

1. Read `Q1_SEQUEL_MASTER_PLAN.md` before any task (local-only; deliberately
   not published in this repository). This repo executes **Idea 1**
   (conformal time-to-failure prediction, plan §3).
2. Follow the frozen conventions in plan §2.2 (seed=42 splits, thresholds
   15/18 dB, τ=900, persistence=3, multi-seed CIs). Never change them.
   AMENDMENT (2026-07-12, concern-3 remediation — see HANDOFF_STATE.md
   unfreeze): the benchmark instantiates the same 756 lightpaths once per
   class (quadruple 4k..4k+3 = one lightpath), so the canonical split is now
   the lightpath-grouped `splits/split_grouped_seed42.json`; conformal
   calibration draws one trajectory per lightpath (primary protocol), LTT
   counts false migrations per lightpath, and bootstrap CIs resample
   lightpaths. The old `split_seed42.json` survives ONLY as the E1.1
   comparability bridge (`--oldsplit`).
3. Follow the working protocols in plan §8. Never fabricate a metric or citation.
   Unverified numbers are marked `[PLACEHOLDER]`.
4. The predecessor repo is not usable for a code diff. `common/features.py` and
   `common/splits.py` are faithful re-implementations of the **published paper's
   Methods section** (§III-C features, §III-D splits, §III-E targets) — that
   text is the authoritative spec, not any predecessor repo file. The **E1.1
   sanity gate** (reproduce RF/XGB point baseline on real data, MAE ≈ 73.2 s
   ± 10%, `config.PREDECESSOR`) is the sole comparability safeguard: if E1.1
   doesn't land within tolerance, STOP and debug features/splits against
   §III-C/D/E before any conformal work.
5. Real data lives in `data/mendeley/` (Ghosh & Adhya, DOI 10.17632/y3pspy7j83.1).
   If absent, `common/synthetic.py` provides a structure-identical synthetic
   fallback for smoke tests only — results on synthetic data are NEVER paper
   numbers.
6. Experiments are run via `python -m idea1_conformal.experiments <exp_id>`.
   Each run writes a JSON + figures to `results/<exp_id>/`.
