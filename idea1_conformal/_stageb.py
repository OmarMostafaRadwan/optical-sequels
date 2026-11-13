"""E1.15 / E1.16 — multi-split certification and the calibration-size sweep.

Added 2026-08-25 (paper-final-v5 round). Both experiments UNFREEZE nothing:
they are additive result files (`results/e1.15/`, `results/e1.16/`) that leave
every `results-freeze-v3`/`v4` JSON byte-identical. Their seed-42 cells are
asserted to reproduce the frozen E1.7/E1.10/E1.14 numbers before anything new
is reported (`reproduces_frozen_seed42` in each payload).

E1.15 — the certification frontier over 25 independent lightpath-grouped
splits (split seeds 42..66), answering three questions the single-split
tables (V, VI, VII) cannot:
  (a) is the LTT collapse (best certified miss 0.305 at seed 42) stable, or a
      seed-42 artifact?
  (b) does the MEAN realized test FMR at the CRC alpha=0.10 cells sit at or
      below 0.10 across splits, even though individual draws exceed it? That
      is a direct Monte-Carlo estimate of the CRC guarantee's expectation
      E[FMR] <= alpha over the joint calibration+test draw — the
      expectation-vs-high-probability distinction Sec. VI-C argues for.
  (c) how often does the uncertified fixed rule's realized lightpath FMR
      exceed the CRC gates'? (Settles whether 0.113 vs 0.139 is noise.)

E1.16 — calibration-size sweep with the TEST partition held fixed (the frozen
grouped seed-42 test lightpaths). Validation is subsampled to n <= 113
lightpaths, or grown past 113 by moving lightpaths OUT of train, so the
train-set cost of buying calibration units is visible in the point-prediction
MAE reported alongside. Answers: does the LTT certified-miss curve approach
the fixed rule's miss rate as n grows, or asymptote above it?

Protocol invariants (asserted, never assumed):
  * every split is lightpath-grouped: 492/113/151 lightpaths, exact class
    balance in each partition, zero cross-partition lightpath overlap;
  * the calibration/certification code path is the SAME one E1.10 (LTT) and
    E1.14 (CRC) use — a single ascending lambda walk per gate quantile, with
    each rule's stop-at-first-violation applied to the shared cache (both
    rules' statistics are monotone in lambda, so a longer cache cannot change
    either pick — verified against the frozen rows at seed 42);
  * false migrations are counted one Bernoulli per lightpath (v3 protocol);
  * the MODEL seed is held at 0 throughout, so the only thing varying across
    seeds is the split. The fitted models still differ seed to seed because
    the training partition does; fixing the RNG stream is what makes seed 42
    reproduce the frozen tables exactly.
"""
from __future__ import annotations
import json
import sys
import time

import numpy as np
from scipy import stats

from common import config as C
from common import metrics as M
from common.splits import SPLIT_DIR, make_split_grouped, partition
from .censored import TwoStageCQR, simulate_alarms, fm_counts

GROUP = 4                       # trajectories per lightpath quadruple
ALPHA_RISKS = (0.01, 0.05, 0.10)
GATE_QS = (0.25, 0.50, 0.75)
MODEL_SEED = 0                  # C.TREE_SEEDS[0]; the frozen runs' model seed
SPLIT_SEEDS = list(range(42, 67))          # 25 splits, E1.15
SWEEP_SEEDS = list(range(10))              # 10 repeats per n, E1.16
SWEEP_NS = (25, 50, 75, 100, 113, 150, 200, 250, 300)


# --------------------------------------------------------------------------
# split construction + invariant checks
# --------------------------------------------------------------------------
def lps_of(tids) -> set[int]:
    return {int(t) // GROUP for t in tids}


def assign_from_lps(train_lps, val_lps, test_lps) -> dict[str, list[int]]:
    ex = lambda lps: sorted(int(g) * GROUP + j for g in lps for j in range(GROUP))
    return {"train": ex(train_lps), "val": ex(val_lps), "test": ex(test_lps)}


def check_split(feat, assign, want=(492, 113, 151)) -> dict:
    """Assert the three invariants the task requires preserved and return the
    evidence (so it lands in the result JSON rather than only in an assert)."""
    lps = {k: lps_of(v) for k, v in assign.items()}
    sizes = tuple(len(lps[k]) for k in ("train", "val", "test"))
    assert sizes == want, f"lightpath counts {sizes} != {want}"
    assert not (lps["train"] & lps["val"]), "train/val lightpath overlap"
    assert not (lps["train"] & lps["test"]), "train/test lightpath overlap"
    assert not (lps["val"] & lps["test"]), "val/test lightpath overlap"
    bal = {}
    for k, tids in assign.items():
        sub = feat[feat["trajectory_id"].isin(set(tids))]
        cnt = sub.groupby("class")["trajectory_id"].nunique().to_dict()
        cnt = {str(c): int(v) for c, v in cnt.items()}
        assert len(set(cnt.values())) == 1, f"{k} not class-balanced: {cnt}"
        assert set(cnt) == set(C.CLASSES), f"{k} missing a class: {cnt}"
        bal[k] = cnt
    return {"lightpaths": dict(zip(("train", "val", "test"), sizes)),
            "trajectories_per_class": bal,
            "cross_partition_lightpath_overlap": 0}


def env_from_assign(feat, assign, tau, name) -> dict:
    tr, va, te = partition(feat, assign)
    return dict(train=tr, val=va, test=te, tau=tau, is_real=True,
                split_name=name)


# --------------------------------------------------------------------------
# the shared certification grid (E1.10's LTT + E1.14's CRC, one walk)
# --------------------------------------------------------------------------
def fit_pipeline(env, helpers, model_seed=MODEL_SEED, alpha=C.DEFAULT_ALPHA,
                 cqr_kw=None):
    """Everything that depends ONLY on the training partition: the E1.7
    TwoStageCQR (uncalibrated) and the three E1.10/E1.14 gate heads.

    Split out from `cert_grid` so E1.16 can reuse one fit across the n <= 113
    sweep points, whose training partition is by construction identical (only
    the calibration subsample changes). Conformal calibration consumes no RNG,
    so deferring it past the gate fits is numerically identical to E1.10's
    fit -> calibrate -> gate-fit order (asserted against the frozen rows).
    """
    from xgboost import XGBRegressor
    Xy = helpers["Xy"]
    cqr_kw = cqr_kw or {}
    tau = env["tau"]
    Xtr, ytr = Xy(env["train"])

    a = TwoStageCQR(tau, alpha, seed=model_seed, **cqr_kw).fit(
        Xtr, ytr, env["train"]["censored"].to_numpy())

    appr = ~env["train"]["censored"].to_numpy()
    gate_kw = dict(n_estimators=cqr_kw.get("n_estimators", 200),
                   max_depth=cqr_kw.get("max_depth", 4),
                   learning_rate=0.05, subsample=0.9, random_state=model_seed,
                   tree_method="hist", device="cuda")
    gates = {}
    for q in GATE_QS:
        if q == 0.50:
            gates[q] = a.cqr.mid_m          # reuse: same objective, same data
        else:
            m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                             **gate_kw)
            m.fit(np.asarray(Xtr)[appr], np.asarray(ytr, float)[appr])
            gates[q] = m
    return a, gates


def grid_from_fit(a, gates, env, helpers) -> dict:
    """Calibrate `a` on this env's validation partition, then run the LTT and
    CRC lambda walks and report test-set operating characteristics for every
    (gate quantile q, alpha_risk) cell, plus the uncertified fixed 60-s rule.

    `helpers` carries the private helpers from experiments.py (Xy, _cal_draw,
    _series_by_traj, _t_fail_map, _lp_of_map) so this module stays free of a
    circular import.
    """
    Xy = helpers["Xy"]
    cal_draw, series_by_traj = helpers["cal_draw"], helpers["series_by_traj"]
    t_fail_map, lp_of_map = helpers["t_fail_map"], helpers["lp_of_map"]

    tau = env["tau"]
    Xva, _ = Xy(env["val"])
    Xte, _ = Xy(env["test"])

    # --- E1.7's _fit_certified calibration step, verbatim protocol ----------
    cal = cal_draw(env["val"])
    a.calibrate(*Xy(cal), cal["censored"].to_numpy(),
                cal["trajectory_id"].to_numpy())

    grid = np.arange(5, tau, 5, dtype=float)
    val_tf, test_tf = t_fail_map(env["val"]), t_fail_map(env["test"])
    lp_val, lp_te = lp_of_map(env["val"]), lp_of_map(env["test"])
    n_lp = len(set(lp_val.values()))
    budget = C.PREDECESSOR["iac_budget_s"]
    a_max = max(ALPHA_RISKS)

    ltt_rows, crc_rows = [], []
    for q, gm in gates.items():
        gv = np.clip(gm.predict(Xva), 0, tau)
        gt = np.clip(gm.predict(Xte), 0, tau)
        vs, ts_ = series_by_traj(env["val"], gv), series_by_traj(env["test"], gt)

        # ONE ascending walk shared by both rules. k(lambda) is monotone
        # non-decreasing, so both the Clopper-Pearson UCB and (k+1)/(n+1) are
        # monotone too; each rule's own stop-at-first-violation is then applied
        # to the cache below, which is exactly what E1.10/E1.14 do. The walk
        # runs until even the LOOSER (CRC) condition fails at alpha_max, so
        # neither rule's pick can be truncated.
        cache = []
        for lam in grid:
            al = simulate_alarms(vs, lam)
            k, nB = fm_counts(al, val_tf, lp_val)
            ucb = float(stats.beta.ppf(0.95, k + 1, nB - k)) if k < nB else 1.0
            cache.append((float(lam), int(k), ucb))
            if (k + 1) / (nB + 1) > a_max:
                break

        def _test_metrics(lam):
            al_t = simulate_alarms(ts_, lam)
            met = M.actuation_metrics(al_t, test_tf, budget)
            k_te, n_te = fm_counts(al_t, test_tf, lp_te)
            met["false_migration_rate_lightpath"] = k_te / max(n_te, 1)
            return met

        for ar in ALPHA_RISKS:
            # ---- LTT (high-probability, Clopper-Pearson 95%) --------------
            pick = None
            for lam, k, ucb in cache:
                if ucb <= ar:
                    pick = (lam, k, ucb)
                else:
                    break
            if pick is None:
                ltt_rows.append({"gate_q": q, "alpha_risk": ar,
                                 "certifiable": False})
            else:
                lam, k, ucb = pick
                ltt_rows.append({"gate_q": q, "alpha_risk": ar,
                                 "certifiable": True, "lambda": lam,
                                 "fmr_val": k / n_lp,
                                 "certified_fmr_bound": ucb,
                                 **_test_metrics(lam)})
            # ---- CRC (expectation, (k+1)/(n+1) <= alpha) -------------------
            pick = None
            for lam, k, _ in cache:
                if (k + 1) / (n_lp + 1) <= ar:
                    pick = (lam, k)
                else:
                    break
            if pick is None:
                crc_rows.append({"gate_q": q, "alpha_risk": ar,
                                 "certifiable": False})
            else:
                lam, k = pick
                crc_rows.append({"gate_q": q, "alpha_risk": ar,
                                 "certifiable": True, "lambda": lam,
                                 "k_val": int(k), "fmr_val": k / n_lp,
                                 "crc_lhs": (k + 1) / (n_lp + 1),
                                 **_test_metrics(lam)})

    # --- uncertified fixed 60-s rule on the two-stage point prediction ------
    _, _, mid_t, _, _ = a.predict_interval(Xte)
    fixed_al = simulate_alarms(series_by_traj(env["test"], mid_t), C.TTF_ALERT_S)
    fixed = M.actuation_metrics(fixed_al, test_tf, budget)
    k_te, n_te = fm_counts(fixed_al, test_tf, lp_te)
    fixed["false_migration_rate_lightpath"] = k_te / max(n_te, 1)

    return {"n_val_lightpaths": n_lp, "n_test_lightpaths": n_te,
            "ltt_rows": ltt_rows, "crc_rows": crc_rows,
            "fixed_60s_point_rule_test": fixed,
            "stage1_val_err": float(a.stage1_val_err_)}


def cert_grid(env, helpers, model_seed=MODEL_SEED, alpha=C.DEFAULT_ALPHA,
              cqr_kw=None) -> dict:
    """Fit + certify on one split: the E1.7/E1.10/E1.14 pipeline end to end."""
    a, gates = fit_pipeline(env, helpers, model_seed, alpha, cqr_kw)
    return grid_from_fit(a, gates, env, helpers)


# --------------------------------------------------------------------------
# aggregation helpers
# --------------------------------------------------------------------------
def _row(rows, q, ar):
    for r in rows:
        if abs(r["gate_q"] - q) < 1e-9 and abs(r["alpha_risk"] - ar) < 1e-9:
            return r
    return None


def _pcts(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0, "median": None, "p5": None, "p95": None, "mean": None}
    p5, p50, p95 = np.percentile(v, [5, 50, 95])
    return {"n": int(len(v)), "median": float(p50), "p5": float(p5),
            "p95": float(p95), "mean": float(v.mean()),
            "min": float(v.min()), "max": float(v.max())}


def _best_certified_miss(rows, ar=None) -> float | None:
    cand = [r["miss_rate"] for r in rows if r.get("certifiable")
            and (ar is None or abs(r["alpha_risk"] - ar) < 1e-9)]
    return float(min(cand)) if cand else None


# --------------------------------------------------------------------------
# E1.15 — 25 independent lightpath-grouped splits
# --------------------------------------------------------------------------
def run_e1_15(feat, tau, helpers, save, cqr_kw=None, seeds=SPLIT_SEEDS) -> dict:
    frozen = {name: json.loads((helpers["results"] / name / "result.json").read_text())
              for name in ("e1.7", "e1.10", "e1.14")}
    frozen_split = json.loads((SPLIT_DIR / "split_grouped_seed42.json").read_text())

    per_seed, checks = [], None
    t0 = time.time()
    for si, seed in enumerate(seeds):
        assign = make_split_grouped(feat, seed=seed)     # never persisted
        ck = check_split(feat, assign)
        if seed == 42:
            assert all(assign[k] == frozen_split[k] for k in assign), \
                "seed 42 does not reproduce splits/split_grouped_seed42.json"
            ck["identical_to_frozen_split_json"] = True
            checks = ck
        env = env_from_assign(feat, assign, tau, f"grouped_seed{seed}")
        out = cert_grid(env, helpers, MODEL_SEED, C.DEFAULT_ALPHA, cqr_kw)
        out["seed"] = seed
        out["split_check"] = ck
        per_seed.append(out)
        print(f"[e1.15] seed {seed} ({si + 1}/{len(seeds)}) done, "
              f"{time.time() - t0:.0f}s elapsed", file=sys.stderr, flush=True)

    # ---- seed-42 reproduction of the frozen tables ------------------------
    s42 = next(p for p in per_seed if p["seed"] == 42)
    keys = ("lambda", "miss_rate", "n_caught", "lead_mean",
            "false_migration_rate_lightpath", "frac_lead_gt_budget")

    def _same(new_rows, old_rows):
        out = {}
        for old in old_rows:
            q, ar = old["gate_q"], old["alpha_risk"]
            new = _row(new_rows, q, ar)
            tag = f"q={q},a={ar}"
            if not old.get("certifiable"):
                out[tag] = (new is not None and not new.get("certifiable"))
                continue
            out[tag] = bool(new and new.get("certifiable")
                            and all(new[k] == old[k] for k in keys))
        return out

    repro = {
        "e1.10_ltt_rows": _same(s42["ltt_rows"], frozen["e1.10"]["rows"]),
        "e1.14_crc_rows": _same(s42["crc_rows"], frozen["e1.14"]["rows"]),
        "e1.7_fixed_rule": {
            k: s42["fixed_60s_point_rule_test"][k]
               == frozen["e1.7"]["fixed_60s_point_rule_test"][k]
            for k in ("miss_rate", "n_caught", "lead_mean",
                      "false_migration_rate_lightpath")},
    }
    repro["all_cells_reproduced"] = all(
        all(d.values()) for d in (repro["e1.10_ltt_rows"],
                                  repro["e1.14_crc_rows"],
                                  repro["e1.7_fixed_rule"]))
    if not repro["all_cells_reproduced"]:
        # R1 (reviewer 1, item 3): an enforced check must stop the run, not
        # warn — nothing is aggregated or saved from a non-reproducing pipeline
        raise RuntimeError("[e1.15] seed-42 cells do not reproduce the frozen "
                           f"E1.7/E1.10/E1.14 tables exactly: {repro}")

    # ---- per-cell aggregation across seeds --------------------------------
    ns = len(per_seed)
    cells = []
    for q in GATE_QS:
        for ar in ALPHA_RISKS:
            ent = {"gate_q": q, "alpha_risk": ar}
            for tag, key in (("ltt", "ltt_rows"), ("crc", "crc_rows")):
                rs = [_row(p[key], q, ar) for p in per_seed]
                cert = [r for r in rs if r and r.get("certifiable")]
                d = {"frac_seeds_certifiable": len(cert) / ns,
                     "n_seeds_certifiable": len(cert),
                     "n_seeds": ns,
                     "lambda": _pcts([r["lambda"] for r in cert]),
                     "miss_rate": _pcts([r["miss_rate"] for r in cert]),
                     "realized_test_fmr_lightpath":
                         _pcts([r["false_migration_rate_lightpath"] for r in cert]),
                     "n_caught": _pcts([r["n_caught"] for r in cert]),
                     "lead_mean": _pcts([r["lead_mean"] for r in cert]),
                     "frac_lead_gt_budget":
                         _pcts([r["frac_lead_gt_budget"] for r in cert])}
                if tag == "ltt":
                    d["certified_fmr_bound"] = _pcts(
                        [r["certified_fmr_bound"] for r in cert])
                else:
                    d["k_val"] = _pcts([r["k_val"] for r in cert])
                ent[tag] = d
            cells.append(ent)

    fixed_miss = [p["fixed_60s_point_rule_test"]["miss_rate"] for p in per_seed]
    fixed_fmr = [p["fixed_60s_point_rule_test"]["false_migration_rate_lightpath"]
                 for p in per_seed]
    fixed_lead = [p["fixed_60s_point_rule_test"]["lead_mean"] for p in per_seed]

    # ---- (a) is the LTT collapse stable? ----------------------------------
    ltt_best = [_best_certified_miss(p["ltt_rows"]) for p in per_seed]
    crc_best = [_best_certified_miss(p["crc_rows"]) for p in per_seed]
    worse = [b > f for b, f in zip(ltt_best, fixed_miss) if b is not None]
    qa = {
        "question": "is the LTT collapse (best certified miss 0.305 at seed "
                    "42) stable across splits, or a seed-42 artifact?",
        "definition": "per seed, the minimum test miss rate over all "
                      "certifiable LTT cells of the 3x3 grid",
        "best_certified_miss_ltt": _pcts(ltt_best),
        "best_certified_miss_crc": _pcts(crc_best),
        "fixed_rule_miss": _pcts(fixed_miss),
        "seeds_with_no_certifiable_ltt_cell":
            int(sum(b is None for b in ltt_best)),
        "frac_seeds_ltt_best_worse_than_fixed":
            float(np.mean(worse)) if worse else None,
        "per_alpha_risk": {
            str(ar): _pcts([_best_certified_miss(p["ltt_rows"], ar)
                            for p in per_seed]) for ar in ALPHA_RISKS},
    }

    # ---- (b) does mean realized FMR at CRC alpha=0.10 sit <= 0.10? --------
    qb = {"question": "across the 25 splits, does the MEAN realized test FMR "
                      "at the CRC alpha=0.10 cells sit at or below 0.10, even "
                      "though individual draws exceed it?",
          "guarantee_being_estimated": "E[FMR] <= alpha_risk over the joint "
                                       "calibration+test draw (CRC); the "
                                       "seed mean is its Monte-Carlo estimate",
          "per_q": {}}
    pooled = []
    for q in GATE_QS:
        rs = [_row(p["crc_rows"], q, 0.10) for p in per_seed]
        v = [r["false_migration_rate_lightpath"] for r in rs
             if r and r.get("certifiable")]
        pooled += v
        m, lo, hi = M.ci95(v) if len(v) > 1 else (float(np.mean(v)), np.nan, np.nan)
        qb["per_q"][str(q)] = {
            "n_seeds_certifiable": len(v), "mean": float(m),
            "ci95": [float(lo), float(hi)], "median": float(np.median(v)),
            "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
            "max": float(max(v)), "min": float(min(v)),
            "n_seeds_above_0.10": int(sum(x > 0.10 for x in v)),
            "frac_seeds_above_0.10": float(np.mean([x > 0.10 for x in v])),
            "mean_le_alpha": bool(m <= 0.10)}
    m, lo, hi = M.ci95(pooled)
    qb["pooled_over_q"] = {
        "n": len(pooled), "mean": float(m), "ci95": [float(lo), float(hi)],
        "median": float(np.median(pooled)),
        "n_above_0.10": int(sum(x > 0.10 for x in pooled)),
        "frac_above_0.10": float(np.mean([x > 0.10 for x in pooled])),
        "mean_le_alpha": bool(m <= 0.10)}
    qb["also_alpha_0.05"] = {}
    for q in GATE_QS:
        rs = [_row(p["crc_rows"], q, 0.05) for p in per_seed]
        v = [r["false_migration_rate_lightpath"] for r in rs
             if r and r.get("certifiable")]
        if v:
            qb["also_alpha_0.05"][str(q)] = {
                "n_seeds_certifiable": len(v), "mean": float(np.mean(v)),
                "n_seeds_above_0.05": int(sum(x > 0.05 for x in v)),
                "mean_le_alpha": bool(np.mean(v) <= 0.05)}

    # ---- (c) fixed rule vs CRC gates, paired per seed ----------------------
    qc = {"question": "how often does the uncertified fixed rule's realized "
                      "lightpath FMR exceed the CRC gates'? (is 0.113 vs "
                      "0.139 at seed 42 noise?)",
          "pairing": "same split, same test lightpaths — paired comparison",
          "fixed_rule_fmr": _pcts(fixed_fmr), "per_q": {}}
    for q in GATE_QS:
        rs = [_row(p["crc_rows"], q, 0.10) for p in per_seed]
        pairs = [(f, r["false_migration_rate_lightpath"])
                 for f, r in zip(fixed_fmr, rs) if r and r.get("certifiable")]
        if not pairs:
            continue
        f_arr = np.array([p[0] for p in pairs])
        c_arr = np.array([p[1] for p in pairs])
        d = f_arr - c_arr
        m, lo, hi = M.ci95(d) if len(d) > 1 else (float(d.mean()), np.nan, np.nan)
        try:
            w = stats.wilcoxon(f_arr, c_arr, zero_method="zsplit")
            wp = float(w.pvalue)
        except ValueError:
            wp = None
        qc["per_q"][str(q)] = {
            "n_pairs": len(pairs),
            "n_fixed_exceeds_crc": int((f_arr > c_arr).sum()),
            "n_crc_exceeds_fixed": int((c_arr > f_arr).sum()),
            "n_tied": int((c_arr == f_arr).sum()),
            "frac_fixed_exceeds_crc": float((f_arr > c_arr).mean()),
            "mean_fixed": float(f_arr.mean()), "mean_crc": float(c_arr.mean()),
            "mean_diff_fixed_minus_crc": float(m),
            "ci95_diff": [float(lo), float(hi)],
            "diff_ci_contains_zero": bool(lo <= 0 <= hi)
                                     if np.isfinite(lo) else None,
            "wilcoxon_p": wp,
            "seed42_fixed": float(fixed_fmr[seeds.index(42)]),
            "seed42_crc": float(c_arr[0]) if seeds[0] == 42 else None}

    payload = {
        "title": "multi-split certification: 25 independent lightpath-grouped "
                 "splits (E1.15)",
        "split_seeds": list(seeds), "n_splits": ns, "model_seed": MODEL_SEED,
        "alpha": C.DEFAULT_ALPHA,
        "protocol": "identical to E1.10 (LTT) and E1.14 (CRC) in every "
                    "respect except the split seed; one Bernoulli per "
                    "lightpath; conformal calibration draws one trajectory "
                    "per calibration lightpath",
        "split_invariants_checked_every_seed":
            "492/113/151 lightpaths, exact class balance per partition, zero "
            "cross-partition lightpath overlap (asserted, see split_check)",
        "seed42_split_check": checks,
        "reproduces_frozen_seed42": repro,
        "cells": cells,
        "fixed_rule_across_seeds": {
            "miss_rate": _pcts(fixed_miss),
            "false_migration_rate_lightpath": _pcts(fixed_fmr),
            "lead_mean": _pcts(fixed_lead)},
        "question_a_ltt_collapse_stability": qa,
        "question_b_crc_expectation": qb,
        "question_c_fixed_vs_crc_fmr": qc,
        "per_seed": per_seed,
    }
    save("e1.15", payload, True)
    return payload


# --------------------------------------------------------------------------
# E1.16 — calibration-size sweep (test partition held fixed)
# --------------------------------------------------------------------------
def run_e1_16(feat, tau, helpers, save, cqr_kw=None, ns=SWEEP_NS,
              seeds=SWEEP_SEEDS) -> dict:
    """Hold the frozen grouped seed-42 TEST partition fixed. For n <= 113,
    subsample the frozen validation partition to n lightpaths (train
    untouched). For n > 113, move n-113 lightpaths OUT of train into
    validation, so train shrinks to 605-n and the calibration units are paid
    for in point-prediction error.
    """
    fit_rf, Xy = helpers["fit_rf"], helpers["Xy"]
    frozen = json.loads((SPLIT_DIR / "split_grouped_seed42.json").read_text())
    tr0 = sorted(lps_of(frozen["train"]))
    va0 = sorted(lps_of(frozen["val"]))
    te0 = sorted(lps_of(frozen["test"]))
    assert (len(tr0), len(va0), len(te0)) == (492, 113, 151)
    pool = len(tr0) + len(va0)

    frozen_e11 = json.loads((helpers["results"] / "e1.1" / "result.json").read_text())
    rows, t0 = [], time.time()
    for seed in seeds:
        rng = np.random.default_rng(1000 + seed)
        # one RF + one certification pipeline serve every n <= 113: the train
        # partition is identical there, only the calibration subsample changes
        small = [n for n in ns if n <= len(va0)]
        big = [n for n in ns if n > len(va0)]
        shared_rf_mae = shared_fit = None
        for n in list(small) + list(big):
            if n <= len(va0):
                train_lps, val_lps = tr0, sorted(
                    rng.choice(va0, size=n, replace=False).tolist())
            else:
                need = n - len(va0)
                moved = rng.choice(tr0, size=need, replace=False)
                train_lps = sorted(set(tr0) - set(int(x) for x in moved))
                val_lps = sorted(va0 + [int(x) for x in moved])
            assign = assign_from_lps(train_lps, val_lps, te0)
            check_split(feat, assign, want=(len(train_lps), n, len(te0)))
            # n <= 113 subsamples validation and simply DROPS the unused
            # lightpaths (train is untouched, so the point predictor is held
            # fixed and only the calibration size varies); n > 113 conserves
            # the 605-lightpath train+val pool by moving units out of train.
            assert len(train_lps) + n <= pool, "train/val pool overdrawn"
            assert n <= len(va0) or len(train_lps) + n == pool, \
                "train/val pool not conserved above n=113"
            assert not (set(train_lps) & set(val_lps)), "train/val overlap"
            env = env_from_assign(feat, assign, tau,
                                  f"sweep_n{n}_seed{seed}")

            # point-prediction cost of the calibration units (E1.1 protocol).
            # For n <= 113 the training partition is the frozen 492 lightpaths
            # for every n, so both the RF and the certification pipeline are
            # fitted once per seed and reused — identical numbers, 5x less GPU.
            if n <= len(va0) and shared_rf_mae is not None:
                mae, fit = shared_rf_mae, shared_fit
            else:
                Xtr, ytr = Xy(env["train"])
                Xte, yte = Xy(env["test"])
                rf = fit_rf(Xtr, ytr, seed)
                mae = M.point_metrics(yte, rf.predict(Xte))
                fit = fit_pipeline(env, helpers, model_seed=seed,
                                   alpha=C.DEFAULT_ALPHA, cqr_kw=cqr_kw)
                if n <= len(va0):
                    shared_rf_mae, shared_fit = mae, fit

            out = grid_from_fit(fit[0], fit[1], env, helpers)
            rows.append({
                "n_cal_lightpaths": n, "seed": seed,
                "n_train_lightpaths": len(train_lps),
                "point_mae_test": mae["mae"], "point_r2_test": mae["r2"],
                "best_certified_miss_ltt": _best_certified_miss(out["ltt_rows"]),
                "best_certified_miss_crc": _best_certified_miss(out["crc_rows"]),
                "best_certified_miss_ltt_by_alpha": {
                    str(ar): _best_certified_miss(out["ltt_rows"], ar)
                    for ar in ALPHA_RISKS},
                "best_certified_miss_crc_by_alpha": {
                    str(ar): _best_certified_miss(out["crc_rows"], ar)
                    for ar in ALPHA_RISKS},
                "fixed_rule_miss": out["fixed_60s_point_rule_test"]["miss_rate"],
                "fixed_rule_fmr_lightpath":
                    out["fixed_60s_point_rule_test"]["false_migration_rate_lightpath"],
                "ltt_min_possible_bound": float(1 - 0.05 ** (1 / n)),
                "crc_k_tolerated": int(np.floor(0.10 * (n + 1)) - 1),
                "ltt_rows": out["ltt_rows"], "crc_rows": out["crc_rows"],
            })
            print(f"[e1.16] seed {seed} n={n} done, "
                  f"{time.time() - t0:.0f}s elapsed", file=sys.stderr, flush=True)

    curve = []
    for n in ns:
        sub = [r for r in rows if r["n_cal_lightpaths"] == n]
        ltt = [r["best_certified_miss_ltt"] for r in sub]
        crc = [r["best_certified_miss_crc"] for r in sub]
        curve.append({
            "n_cal_lightpaths": n, "n_seeds": len(sub),
            "n_train_lightpaths": sub[0]["n_train_lightpaths"],
            "ltt_certifiable_frac": float(np.mean([c is not None for c in ltt])),
            "crc_certifiable_frac": float(np.mean([c is not None for c in crc])),
            "best_certified_miss_ltt": _pcts(ltt),
            "best_certified_miss_crc": _pcts(crc),
            "point_mae_test": _pcts([r["point_mae_test"] for r in sub]),
            "fixed_rule_miss": _pcts([r["fixed_rule_miss"] for r in sub]),
            "ltt_min_possible_bound": sub[0]["ltt_min_possible_bound"],
            "crc_k_tolerated": sub[0]["crc_k_tolerated"],
            "ltt_by_alpha": {
                str(ar): _pcts([r["best_certified_miss_ltt_by_alpha"][str(ar)]
                                for r in sub]) for ar in ALPHA_RISKS},
            "crc_by_alpha": {
                str(ar): _pcts([r["best_certified_miss_crc_by_alpha"][str(ar)]
                                for r in sub]) for ar in ALPHA_RISKS},
        })

    payload = {
        "title": "calibration-size sweep with the test partition held fixed "
                 "(E1.16)",
        "ns": list(ns), "seeds": list(seeds), "alpha": C.DEFAULT_ALPHA,
        "protocol": "frozen grouped seed-42 TEST partition (151 lightpaths) "
                    "throughout. n <= 113: validation subsampled from the "
                    "frozen 113 (train untouched, 492). n > 113: n-113 "
                    "lightpaths moved OUT of train, so train = 605-n. Model "
                    "seed = repeat seed; certification path identical to "
                    "E1.10/E1.14.",
        "point_predictor": "E1.1 RandomForest (150 trees, depth 12), test MAE "
                           "on the fixed test partition",
        "reference_fixed_rule_miss_frozen":
            json.loads((helpers["results"] / "e1.10" / "result.json").read_text()
                       )["fixed_rule_reference"]["miss_rate"],
        "reference_point_mae_frozen_e1_1": frozen_e11["mae_mean"],
        "reference_point_mae_frozen_e1_1_ci": frozen_e11["mae_ci"],
        "curve": curve, "rows": rows,
    }
    save("e1.16", payload, True)
    return payload
