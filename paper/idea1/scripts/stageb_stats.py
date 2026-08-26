"""Derived statistics for the Stage B experiments (E1.15, E1.16).

Single source of truth: `scripts/tables.py` (table cells and captions),
`figs/make_figs.py` (F8), and `scripts/stageb_digest.py` (the
FROZEN_NUMBERS_v5.md provenance digest) all call these functions, so no
Stage B number is derived twice — and none is hand-typed.

Two derivations here are not in the result JSONs and deserve their reasons:

1. `crc_fmr_by_split` averages the three gate quantiles WITHIN a split before
   averaging across splits. The three quantiles share a split, a trained
   model and a test partition, so pooling all 75 split x gate draws as if
   they were independent produces a CI roughly sqrt(3) too narrow. The
   split-level statistic is the honest estimator of E[FMR]: one number per
   independent split.

2. `paired` reports differences computed WITHIN a split (same test
   lightpaths, same trained model), which is the comparison the paper's
   claims actually make. Unpaired marginal intervals overlap for almost
   everything at this sample size and would hide real, consistent gaps.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parents[3] / "results"
ALPHA_RISKS = (0.01, 0.05, 0.10)
GATE_QS = (0.25, 0.50, 0.75)


def load(exp):
    return json.loads((RES / exp / "result.json").read_text())


def row(rows, q, ar):
    for r in rows:
        if abs(r["gate_q"] - q) < 1e-9 and abs(r["alpha_risk"] - ar) < 1e-9:
            return r
    return None


def best_miss(rows, ar=None):
    c = [r["miss_rate"] for r in rows if r.get("certifiable")
         and (ar is None or abs(r["alpha_risk"] - ar) < 1e-9)]
    return min(c) if c else None


def ci95(v):
    """mean, lo, hi (t-based) — the convention Table I already uses."""
    v = np.asarray(v, float)
    m = float(v.mean())
    if len(v) < 2:
        return m, float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, float(m - h), float(m + h)


def summary(v):
    v = np.asarray([x for x in v if x is not None], float)
    m, lo, hi = ci95(v)
    return {"n": int(len(v)), "mean": m, "ci95": [lo, hi],
            "median": float(np.median(v)),
            "p5": float(np.percentile(v, 5)),
            "p95": float(np.percentile(v, 95)),
            "min": float(v.min()), "max": float(v.max())}


def paired(a, b):
    """a - b within split, plus the sign counts and a Wilcoxon signed-rank
    test (n=25 splits, no normality assumed)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    m, lo, hi = ci95(d)
    try:
        p = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
    except ValueError:
        p = float("nan")
    return {"n": int(len(d)), "mean_diff": m, "ci95": [lo, hi],
            "contains_zero": bool(lo <= 0 <= hi),
            "wilcoxon_p": p,
            "n_a_gt_b": int((a > b).sum()), "n_b_gt_a": int((b > a).sum()),
            "n_tied": int((a == b).sum()),
            "mean_a": float(a.mean()), "mean_b": float(b.mean())}


# --------------------------------------------------------------------------
def e1_15_stats(ms=None) -> dict:
    ms = ms or load("e1.15")
    ps = ms["per_seed"]
    seeds = [p["seed"] for p in ps]

    fixed_miss = np.array([p["fixed_60s_point_rule_test"]["miss_rate"]
                           for p in ps])
    fixed_fmr = np.array([p["fixed_60s_point_rule_test"]
                          ["false_migration_rate_lightpath"] for p in ps])
    ltt_best = np.array([best_miss(p["ltt_rows"]) for p in ps], float)
    crc_best = np.array([best_miss(p["crc_rows"]) for p in ps], float)

    def crc_fmr_by_split(ar):
        """One realized-FMR number per split: the mean over the gate
        quantiles that certify at `ar` (see module docstring, note 1)."""
        out = []
        for p in ps:
            v = [row(p["crc_rows"], q, ar)["false_migration_rate_lightpath"]
                 for q in GATE_QS
                 if (row(p["crc_rows"], q, ar) or {}).get("certifiable")]
            if v:
                out.append(float(np.mean(v)))
        return np.array(out, float)

    fmr10 = crc_fmr_by_split(0.10)
    fmr05 = crc_fmr_by_split(0.05)
    all10 = np.array([row(p["crc_rows"], q, 0.10)
                      ["false_migration_rate_lightpath"]
                      for p in ps for q in GATE_QS
                      if (row(p["crc_rows"], q, 0.10) or {}).get("certifiable")])

    # ---- lead-time across splits (pre-submission edit 1) -----------------
    # cells[] already carries median/p5/p95 for lead_mean and
    # frac_lead_gt_budget; Table VI reports mean [95% CI], so those are
    # recomputed here from the raw per-split rows. The fixed rule's
    # frac_lead_gt_budget is not in fixed_rule_across_seeds and is likewise
    # taken from per_seed. Nothing is re-run: all of it is on disk.
    fixed_lead = np.array([p["fixed_60s_point_rule_test"]["lead_mean"]
                           for p in ps])
    fixed_frac = np.array([p["fixed_60s_point_rule_test"]
                           ["frac_lead_gt_budget"] for p in ps])
    lead_per_q, frac_per_q, lead_paired, frac_paired = {}, {}, {}, {}
    for q in GATE_QS:
        rs = [row(p["crc_rows"], q, 0.10) for p in ps]
        ok = [(r, f, ff) for r, f, ff in zip(rs, fixed_lead, fixed_frac)
              if r and r.get("certifiable")]
        L = np.array([r["lead_mean"] for r, _, _ in ok])
        F = np.array([r["frac_lead_gt_budget"] for r, _, _ in ok])
        fl = np.array([f for _, f, _ in ok])
        ff = np.array([x for _, _, x in ok])
        lead_per_q[str(q)] = summary(L)
        frac_per_q[str(q)] = summary(F)
        lead_paired[str(q)] = paired(L, fl)
        frac_paired[str(q)] = paired(F, ff)

    i42 = seeds.index(42)
    return {
        # ---- lead time across splits ----
        "crc_lead_a010_per_q": lead_per_q,
        "crc_frac_budget_a010_per_q": frac_per_q,
        "crc_lead_vs_fixed_per_q": lead_paired,
        "crc_frac_budget_vs_fixed_per_q": frac_paired,
        "fixed_lead": summary(fixed_lead),
        "fixed_frac_budget": summary(fixed_frac),
        "seed42_fixed_lead": float(fixed_lead[i42]),
        "seed42_fixed_frac_budget": float(fixed_frac[i42]),
        "n_splits": len(ps), "seeds": seeds,
        "seed42_index": i42,
        # ---- (a) ----
        "ltt_best_miss": summary(ltt_best),
        "crc_best_miss": summary(crc_best),
        "fixed_miss": summary(fixed_miss),
        "ltt_vs_fixed": paired(ltt_best, fixed_miss),
        "crc_vs_fixed_miss": paired(crc_best, fixed_miss),
        "ltt_ratio_to_fixed": summary(ltt_best / fixed_miss),
        "seed42_ltt_best": float(ltt_best[i42]),
        "seed42_fixed_miss": float(fixed_miss[i42]),
        "seed42_ltt_rank": int((ltt_best <= ltt_best[i42]).sum()),
        "seed42_ltt_is_worst": bool(ltt_best[i42] == ltt_best.max()),
        "n_splits_alpha001_certifiable": int(sum(
            best_miss(p["ltt_rows"], 0.01) is not None for p in ps)),
        "ltt_best_miss_alpha005": summary(
            [best_miss(p["ltt_rows"], 0.05) for p in ps]),
        # ---- (b) ----
        "crc_fmr_a010_by_split": summary(fmr10),
        "crc_fmr_a010_t_vs_alpha": float(
            stats.ttest_1samp(fmr10, 0.10).pvalue),
        "crc_fmr_a010_splits_above": int((fmr10 > 0.10).sum()),
        "crc_fmr_a010_draws_total": int(len(all10)),
        "crc_fmr_a010_draws_above": int((all10 > 0.10).sum()),
        "crc_fmr_a010_draws_frac_above": float((all10 > 0.10).mean()),
        "crc_fmr_a010_draw_min": float(all10.min()),
        "crc_fmr_a010_draw_max": float(all10.max()),
        "crc_fmr_a005_by_split": summary(fmr05),
        "crc_fmr_a005_splits_above": int((fmr05 > 0.05).sum()),
        # ---- (c) ----
        "fixed_fmr": summary(fixed_fmr),
        "fixed_vs_crc_fmr": paired(fixed_fmr, fmr10),
        "seed42_fixed_fmr": float(fixed_fmr[i42]),
        "seed42_crc_fmr": float(fmr10[i42]),
    }


def e1_16_stats(e=None) -> dict:
    e = e or load("e1.16")
    curve = e["curve"]
    n = np.array([c["n_cal_lightpaths"] for c in curve], float)
    ltt = np.array([c["best_certified_miss_ltt"]["median"]
                    if c["best_certified_miss_ltt"]["n"] else np.nan
                    for c in curve], float)
    crc = np.array([c["best_certified_miss_crc"]["median"]
                    if c["best_certified_miss_crc"]["n"] else np.nan
                    for c in curve], float)
    mae = np.array([c["point_mae_test"]["median"] for c in curve], float)
    fixed = np.array([c["fixed_rule_miss"]["median"] for c in curve], float)
    ref = e["reference_fixed_rule_miss_frozen"]

    def at(nn, arr):
        return float(arr[list(n).index(float(nn))])

    n_max = int(n[-1])
    return {
        "ns": [int(x) for x in n], "n_seeds": curve[0]["n_seeds"],
        "ltt_median": [float(x) for x in ltt],
        "crc_median": [float(x) for x in crc],
        "mae_median": [float(x) for x in mae],
        "fixed_median": [float(x) for x in fixed],
        "reference_fixed_miss": ref,
        "ltt_at_113": at(113, ltt), "crc_at_113": at(113, crc),
        "ltt_at_max": at(n_max, ltt), "crc_at_max": at(n_max, crc),
        "fixed_at_max": at(n_max, fixed),
        "mae_at_113": at(113, mae), "mae_at_max": at(n_max, mae),
        "n_max": n_max,
        # does the LTT curve close on the fixed rule, or asymptote above it?
        "ltt_gap_at_113": at(113, ltt) - at(113, fixed),
        "ltt_gap_at_max": at(n_max, ltt) - at(n_max, fixed),
        "ltt_ratio_at_max": at(n_max, ltt) / at(n_max, fixed),
        "crc_gap_at_max": at(n_max, crc) - at(n_max, fixed),
        "mae_cost_at_max": at(n_max, mae) - at(113, mae),
        "mae_cost_pct_at_max": 100.0 * (at(n_max, mae) / at(113, mae) - 1.0),
        "ltt_by_alpha_at_max": {
            k: v["median"] for k, v in curve[-1]["ltt_by_alpha"].items()
            if v["n"]},
        "curve": curve,
    }
