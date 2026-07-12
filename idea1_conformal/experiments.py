"""Experiment runner for Idea 1 (plan §3.4).

Usage:
    python -m idea1_conformal.experiments e1.1          # RF point baseline
    python -m idea1_conformal.experiments e1.2          # naive sample-level SC
    python -m idea1_conformal.experiments e1.3          # trajectory-level SC
    python -m idea1_conformal.experiments e1.4          # CQR (main method)
    python -m idea1_conformal.experiments e1.5          # censoring A vs B
    python -m idea1_conformal.experiments e1.6          # Mondrian per-class
    python -m idea1_conformal.experiments e1.7          # CRC/LTT actuation
    python -m idea1_conformal.experiments e1.8          # guaranteed lead-time vs IaC budget
    python -m idea1_conformal.experiments e1.9          # cross-domain shift stress test
    python -m idea1_conformal.experiments e1.10         # (q, alpha_risk) conservatism frontier
    python -m idea1_conformal.experiments width_by_ttf  # NLI-vs-EDFA width diagnostic (Discussion)
    python -m idea1_conformal.experiments all
Options: --seeds N (default from config), --alpha A, --synthetic (force synthetic)

Each experiment writes results/<exp>/result.json. On synthetic fallback the JSON
is tagged {"data": "SYNTHETIC-SMOKE-TEST"} and must never enter the paper.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestRegressor

from common import config as C
from common.data_loader import load
from common.features import build_features, FEATURE_NAMES
from common.splits import load_or_make, partition
from common.censoring import add_targets
from common import metrics as M
from .conformal import SplitConformal, CQR, MondrianWrapper, _conformal_quantile
from .censored import (TwoStageCQR, IntervalCensoredCQR,
                       simulate_alarms, calibrate_lambda)

RESULTS = Path(__file__).resolve().parents[1] / "results"
CQR_KW: dict = {}   # set by --fast for smoke tests (smaller GBRs)


# --------------------------- shared prep -------------------------------------
def prepare(force_synth=False):
    df, is_real = load(prefer_real=not force_synth,
                       n_per_class=80, T=300, seed=7)
    tau = C.TAU_REAL if is_real else C.TAU_SYNTH
    feat = add_targets(df, build_features(df), tau)
    name = "split_seed42.json" if is_real else "split_seed42_synth.json"
    assign = load_or_make(feat, persist_name=name)
    tr, va, te = partition(feat, assign)
    return dict(train=tr, val=va, test=te, tau=tau, is_real=is_real)


def Xy(part):
    return part[FEATURE_NAMES].to_numpy(), part["y"].to_numpy(float)


def fit_rf(Xtr, ytr, seed):
    rf = RandomForestRegressor(n_estimators=150, max_depth=12,
                               min_samples_leaf=4, random_state=seed, n_jobs=-1)
    rf.fit(Xtr, ytr)
    return rf


def save(exp, payload, is_real):
    payload["data"] = "REAL" if is_real else "SYNTHETIC-SMOKE-TEST"
    d = RESULTS / exp
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps(payload, indent=2, default=float))


# --------------------------- experiments -------------------------------------
def e1_1(env, seeds, alpha):
    Xtr, ytr = Xy(env["train"]); Xte, yte = Xy(env["test"])
    maes, res = [], None
    for s in seeds:
        rf = fit_rf(Xtr, ytr, s)
        res = M.point_metrics(yte, rf.predict(Xte))
        maes.append(res["mae"])
    mean, lo, hi = M.ci95(maes)
    appr = ~env["test"]["censored"].to_numpy()
    rf = fit_rf(Xtr, ytr, seeds[0])
    save("e1.1", {"mae_mean": mean, "mae_ci": [lo, hi],
                  "last_seed_full": res,
                  "approaching_mae": M.point_metrics(
                      yte[appr], rf.predict(Xte[appr]))["mae"],
                  "censored_frac_test": float(env["test"]["censored"].mean())},
         env["is_real"])


def _sc(env, level, exp, seeds, alpha):
    Xtr, ytr = Xy(env["train"]); Xva, yva = Xy(env["val"])
    Xte, yte = Xy(env["test"])
    covs, widths = [], []
    for s in seeds:
        sc = SplitConformal(fit_rf(Xtr, ytr, s), alpha, level=level)
        sc.calibrate(Xva, yva, env["val"]["trajectory_id"].to_numpy())
        lo, hi, _ = sc.predict_interval(Xte)
        cw = M.coverage_width(yte, lo, hi)
        covs.append(cw["coverage"]); widths.append(cw["mean_width"])
    save(exp, {"alpha": alpha, "level": level,
               "coverage_mean_ci": M.ci95(covs),
               "width_mean_ci": M.ci95(widths)}, env["is_real"])


def e1_4(env, seeds, alpha):
    Xtr, ytr = Xy(env["train"]); Xva, yva = Xy(env["val"])
    Xte, yte = Xy(env["test"])
    tau = env["tau"]
    covs, widths, covs_c, widths_c = [], [], [], []
    cross_frac, cross_max, final_cross_frac = [], [], []
    by_class = by_class_clipped = None
    for s in seeds:
        cqr = CQR(alpha=alpha, seed=s, **CQR_KW).fit(Xtr, ytr)
        cqr.calibrate(Xva, yva, env["val"]["trajectory_id"].to_numpy())
        lo, hi, _ = cqr.predict_interval(Xte)
        # (a) quantile-crossing diagnostics: raw learner heads (pre-conformal)
        # and final conformalized intervals
        gap = cqr.lo_m.predict(Xte) - cqr.hi_m.predict(Xte)
        cross_frac.append(float((gap > 0).mean()))
        cross_max.append(float(max(gap.max(), 0.0)))
        final_cross_frac.append(float((np.asarray(lo) > np.asarray(hi)).mean()))
        cw = M.coverage_width(yte, lo, hi)
        covs.append(cw["coverage"]); widths.append(cw["mean_width"])
        # (b) domain projection: y lives in [0, tau], so clipping intervals
        # onto [0, tau] can only preserve or improve coverage — asserted below
        lo_c, hi_c = np.clip(lo, 0, tau), np.clip(hi, 0, tau)
        cwc = M.coverage_width(yte, lo_c, hi_c)
        assert cwc["coverage"] >= cw["coverage"] - 1e-12
        covs_c.append(cwc["coverage"]); widths_c.append(cwc["mean_width"])
        by_class = M.coverage_by_group(yte, lo, hi,
                                       env["test"]["class"].to_numpy())
        by_class_clipped = M.coverage_by_group(yte, lo_c, hi_c,
                                               env["test"]["class"].to_numpy())
    save("e1.4", {"alpha": alpha,
                  "coverage_mean_ci": M.ci95(covs),
                  "width_mean_ci": M.ci95(widths),
                  "coverage_clipped_mean_ci": M.ci95(covs_c),
                  "width_clipped_mean_ci": M.ci95(widths_c),
                  "quantile_crossing": {
                      "head_crossing_frac_mean": float(np.mean(cross_frac)),
                      "head_crossing_max_gap_s": float(np.max(cross_max)),
                      "final_interval_crossing_frac_mean": float(np.mean(final_cross_frac))},
                  "by_class_last_seed": by_class,
                  "by_class_clipped_last_seed": by_class_clipped}, env["is_real"])


def e1_5(env, seeds, alpha):
    Xtr, ytr = Xy(env["train"]); Xva, yva = Xy(env["val"])
    Xte, yte = Xy(env["test"])
    ctr = env["train"]["censored"].to_numpy()
    cva = env["val"]["censored"].to_numpy()
    tva = env["val"]["trajectory_id"].to_numpy()
    s = seeds[0]
    tau = env["tau"]
    # Treatment A (its intervals are already in-domain by construction;
    # clipped numbers reported anyway for symmetry with B)
    a = TwoStageCQR(tau, alpha, seed=s, **CQR_KW).fit(Xtr, ytr, ctr)
    a.calibrate(Xva, yva, cva, tva)
    lo, hi, _, _, _ = a.predict_interval(Xte)
    resA = M.coverage_width(yte, lo, hi)
    resA["stage1_val_err"] = a.stage1_val_err_
    resA_c = M.coverage_width(yte, np.clip(lo, 0, tau), np.clip(hi, 0, tau))
    assert resA_c["coverage"] >= resA["coverage"] - 1e-12
    # Treatment B
    b = IntervalCensoredCQR(alpha=alpha, seed=s, **CQR_KW).fit(Xtr, ytr)
    b.calibrate(Xva, yva, cva, tau, tva)
    lo, hi, _ = b.predict_interval(Xte)
    resB = M.coverage_width(yte, lo, hi)
    resB_c = M.coverage_width(yte, np.clip(lo, 0, tau), np.clip(hi, 0, tau))
    assert resB_c["coverage"] >= resB["coverage"] - 1e-12
    save("e1.5", {"alpha": alpha, "treatment_A_two_stage": resA,
                  "treatment_A_clipped": resA_c,
                  "treatment_B_interval_censored": resB,
                  "treatment_B_clipped": resB_c}, env["is_real"])


def e1_6(env, seeds, alpha):
    Xtr, ytr = Xy(env["train"]); Xva, yva = Xy(env["val"])
    Xte, yte = Xy(env["test"])
    s = seeds[0]
    shared = CQR(alpha=alpha, seed=s, **CQR_KW).fit(Xtr, ytr)

    def factory():
        obj = CQR.__new__(CQR)
        obj.__dict__.update(shared.__dict__)  # share fitted learners
        return obj

    mw = MondrianWrapper(factory)
    mw.calibrate(Xva, yva, env["val"]["class"].to_numpy(),
                 env["val"]["trajectory_id"].to_numpy())
    lo, hi, _ = mw.predict_interval(Xte, env["test"]["class"].to_numpy())
    tau = env["tau"]
    lo_c, hi_c = np.clip(lo, 0, tau), np.clip(hi, 0, tau)
    ov, ov_c = M.coverage_width(yte, lo, hi), M.coverage_width(yte, lo_c, hi_c)
    assert ov_c["coverage"] >= ov["coverage"] - 1e-12
    gap = shared.lo_m.predict(Xte) - shared.hi_m.predict(Xte)
    save("e1.6", {"alpha": alpha,
                  "by_class": M.coverage_by_group(
                      yte, lo, hi, env["test"]["class"].to_numpy()),
                  "by_class_clipped": M.coverage_by_group(
                      yte, lo_c, hi_c, env["test"]["class"].to_numpy()),
                  "overall": ov, "overall_clipped": ov_c,
                  "quantile_crossing": {
                      "head_crossing_frac": float((gap > 0).mean()),
                      "head_crossing_max_gap_s": float(max(gap.max(), 0.0)),
                      "final_interval_crossing_frac": float((np.asarray(lo) > np.asarray(hi)).mean())}},
         env["is_real"])


def _upper_by_traj(part, lo, hi):
    out = {}
    tids = part["trajectory_id"].to_numpy(); ts = part["t"].to_numpy()
    for tid in np.unique(tids):
        m = tids == tid
        out[int(tid)] = (ts[m], np.asarray(hi)[m])
    return out


def _series_by_traj(part, vals):
    """tid -> (t_array, vals_array), preserving within-trajectory time order."""
    return _upper_by_traj(part, None, vals)


def _t_fail_map(part):
    g = part.groupby("trajectory_id")["t_fail"].first()
    return {int(k): float(v) for k, v in g.items()}


def e1_7(env, seeds, alpha, args_alpha_risk=C.RISK_ALPHA):
    Xtr, ytr = Xy(env["train"]); Xva, yva = Xy(env["val"])
    Xte, yte = Xy(env["test"])
    s = seeds[0]
    a = TwoStageCQR(env["tau"], alpha, seed=s, **CQR_KW).fit(
        Xtr, ytr, env["train"]["censored"].to_numpy())
    a.calibrate(Xva, yva, env["val"]["censored"].to_numpy(),
                env["val"]["trajectory_id"].to_numpy())
    lo_v, hi_v, midv, _, _ = a.predict_interval(Xva)
    qhi_v = np.clip(a.cqr.mid_m.predict(Xva), 0, env["tau"])  # gate score: median quantile (LTT certifies FMR regardless of score choice)
    lo_t, hi_t, mid_t, _, _ = a.predict_interval(Xte)
    qhi_t = np.clip(a.cqr.mid_m.predict(Xte), 0, env["tau"])

    grid = np.arange(5, env["tau"], 5, dtype=float)
    cal = calibrate_lambda(_upper_by_traj(env["val"], lo_v, qhi_v),
                           _t_fail_map(env["val"]), grid, alpha_risk=args_alpha_risk)
    alarms = simulate_alarms(_upper_by_traj(env["test"], lo_t, qhi_t),
                             cal["lambda"])
    certified = M.actuation_metrics(alarms, _t_fail_map(env["test"]),
                                    C.PREDECESSOR["iac_budget_s"])
    # predecessor-style fixed rule on POINT prediction, for the core table
    fixed = simulate_alarms(_upper_by_traj(env["test"], mid_t, mid_t),
                            C.TTF_ALERT_S)
    baseline = M.actuation_metrics(fixed, _t_fail_map(env["test"]),
                                   C.PREDECESSOR["iac_budget_s"])
    save("e1.7", {"alpha_risk": args_alpha_risk, "gate_score": "median_quantile_q50", "lambda_calibration": cal,
                  "certified_rule_test": certified,
                  "fixed_60s_point_rule_test": baseline}, env["is_real"])


def _fit_certified(env, seed, alpha):
    """Shared E1.7-style certified pipeline: TwoStageCQR fit on train,
    conformal-calibrated on val. Nothing here touches test."""
    Xtr, ytr = Xy(env["train"]); Xva, yva = Xy(env["val"])
    a = TwoStageCQR(env["tau"], alpha, seed=seed, **CQR_KW).fit(
        Xtr, ytr, env["train"]["censored"].to_numpy())
    a.calibrate(Xva, yva, env["val"]["censored"].to_numpy(),
                env["val"]["trajectory_id"].to_numpy())
    return a, Xva


def e1_8(env, seeds, alpha):
    """Guaranteed lead-time analysis (plan §3.4): at each certified-rule alarm,
    the conformal LOWER bound at the alarm moment is the guaranteed minimum
    time remaining. λ from val only; all reported numbers from test."""
    a, Xva = _fit_certified(env, seeds[0], alpha)
    Xte, yte = Xy(env["test"])
    tau = env["tau"]
    qgate_v = np.clip(a.cqr.mid_m.predict(Xva), 0, tau)
    grid = np.arange(5, tau, 5, dtype=float)
    cal = calibrate_lambda(_series_by_traj(env["val"], qgate_v),
                           _t_fail_map(env["val"]), grid, alpha_risk=C.RISK_ALPHA)
    qgate_t = np.clip(a.cqr.mid_m.predict(Xte), 0, tau)
    alarms = simulate_alarms(_series_by_traj(env["test"], qgate_t), cal["lambda"])
    lo_t, hi_t, _, _, _ = a.predict_interval(Xte)
    lo_by = _series_by_traj(env["test"], np.clip(lo_t, 0, None))
    tfmap = _t_fail_map(env["test"])
    budget = C.PREDECESSOR["iac_budget_s"]

    g_leads, e_leads = [], []
    for tid, alarm in alarms.items():
        tf = tfmap[tid]
        if alarm is None or np.isnan(tf) or alarm >= tf:
            continue
        ts, lows = lo_by[tid]
        g_leads.append(float(lows[np.where(ts == alarm)[0][0]]))
        e_leads.append(float(tf - alarm))
    g, e = np.asarray(g_leads), np.asarray(e_leads)
    base = M.actuation_metrics(alarms, tfmap, budget)
    save("e1.8", {
        "alpha_risk": C.RISK_ALPHA, "lambda": cal["lambda"],
        "actuation": base,
        "n_caught": int(len(g)),
        "guaranteed_lead": {
            "frac_gt_budget": float((g > budget).mean()),
            "mean": float(g.mean()), "median": float(np.median(g)),
            "p5": float(np.percentile(g, 5)),
        },
        "empirical_lead": {
            "frac_gt_budget": float((e > budget).mean()),
            "mean": float(e.mean()), "median": float(np.median(e)),
            "p5": float(np.percentile(e, 5)),
        },
        # frac of caught failures where the guaranteed bound did NOT overshoot
        # the true remaining time (validity of the lower bound at alarm moments;
        # note the selection effect: alarm moments are not exchangeable samples,
        # so the marginal guarantee does not directly apply here — report it)
        "guaranteed_leq_true_frac": float((g <= e).mean()),
    }, env["is_real"])


def e1_8b(env, seeds, alpha):
    """E1.8 remediation: ALARM-MOMENT one-sided conformal lower bound.

    Validation trajectories are split 50/50 (seeded, class-stratified):
      V1 -> LTT λ-calibration (gate); V2 -> lower-bound calibration.
    This removes the double-use dependence between gate and bound. Once λ is
    fixed on V1, the alarm rule is a fixed deterministic function of a
    trajectory's features; trajectories are i.i.d.; hence the alarm-moment
    scores s = q_lo(x_alarm) − y_alarm collected on V2's failing trajectories
    are exchangeable with those on test, and
        LB = max(q_lo(x_alarm) − q̂_side, 0),  q̂_side = conformal (1−α)-quantile
    satisfies P(y_alarm ≥ LB) ≥ 1−α at alarm moments of FAILING trajectories.
    (False alarms have no failure time to bound — the guarantee is explicitly
    conditional on the trajectory being a failing one that alarms.)
    q_lo is the RAW lower quantile head (train-fit only, never conformalized
    here); nothing in this pipeline touches test except final reporting."""
    s = seeds[0]
    a, Xva = _fit_certified(env, s, alpha)   # calibrate() unused by LB path
    Xtr, ytr = Xy(env["train"]); Xte, yte = Xy(env["test"])
    tau = env["tau"]
    val, test = env["val"], env["test"]

    # ---- V1/V2 trajectory split of validation (seeded, class-stratified) ---
    rng = np.random.default_rng(C.SPLIT_SEED)
    v1 = []
    meta = val[["trajectory_id", "class"]].drop_duplicates()
    for _, g in meta.groupby("class"):
        tids = g["trajectory_id"].to_numpy().copy()
        rng.shuffle(tids)
        v1 += tids[:len(tids) // 2].tolist()
    v1 = set(v1)
    V1 = val[val["trajectory_id"].isin(v1)].reset_index(drop=True)
    V2 = val[~val["trajectory_id"].isin(v1)].reset_index(drop=True)
    XV1, _ = Xy(V1); XV2, yV2 = Xy(V2)
    tf1, tf2, tft = _t_fail_map(V1), _t_fail_map(V2), _t_fail_map(test)
    stable1 = [t for t, v in tf1.items() if np.isnan(v)]
    n1 = len(stable1)

    # ---- gate-score models (same construction as E1.10) --------------------
    from xgboost import XGBRegressor
    appr = ~env["train"]["censored"].to_numpy()
    gate_kw = dict(n_estimators=CQR_KW.get("n_estimators", 200),
                   max_depth=CQR_KW.get("max_depth", 4),
                   learning_rate=0.05, subsample=0.9, random_state=s,
                   tree_method="hist", device="cuda")
    gates = {0.50: a.cqr.mid_m}
    for q in (0.25, 0.75):
        m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, **gate_kw)
        m.fit(np.asarray(Xtr)[appr], np.asarray(ytr, float)[appr])
        gates[q] = m

    qlo_v2 = a.cqr.lo_m.predict(XV2)          # raw lower-quantile head
    qlo_te = a.cqr.lo_m.predict(Xte)
    y_v2 = _series_by_traj(V2, yV2);   qlo2 = _series_by_traj(V2, qlo_v2)
    y_te = _series_by_traj(test, yte); qlot = _series_by_traj(test, qlo_te)
    grid = np.arange(5, tau, 5, dtype=float)
    budget = C.PREDECESSOR["iac_budget_s"]

    def at_alarm(alarms, series):
        out = {}
        for tid, t_a in alarms.items():
            if t_a is None:
                continue
            ts, vals = series[tid]
            out[tid] = float(vals[np.where(ts == t_a)[0][0]])
        return out

    def dist(x):
        x = np.asarray(x, float)
        if not len(x):
            return {"n": 0}
        return {"n": int(len(x)), "mean": float(x.mean()),
                "median": float(np.median(x)), "p5": float(np.percentile(x, 5)),
                "p95": float(np.percentile(x, 95)),
                "frac_lt_1s": float((x < 1.0).mean())}

    cells = [(0.50, 0.05), (0.25, 0.10), (0.50, 0.10), (0.75, 0.10)]
    results = []
    for q, ar in cells:
        gm = gates[q]
        gV1 = np.clip(gm.predict(XV1), 0, tau)
        gV2 = np.clip(gm.predict(XV2), 0, tau)
        gTe = np.clip(gm.predict(Xte), 0, tau)
        # LTT walk on V1 only (stop-at-first-violation; no fabricated λ)
        pick = None
        for lam in grid:
            al = simulate_alarms(_series_by_traj(V1, gV1), lam)
            k = sum(al[t] is not None for t in stable1)
            ucb = float(stats.beta.ppf(0.95, k + 1, n1 - k)) if k < n1 else 1.0
            if ucb <= ar:
                pick = (float(lam), k, ucb)
            else:
                break
        if pick is None:
            results.append({"gate_q": q, "alpha_risk": ar, "certifiable": False})
            continue
        lam, k1, ucb1 = pick
        # V2: one score per failing trajectory that alarms
        al2 = simulate_alarms(_series_by_traj(V2, gV2), lam)
        fail2 = {t: al2[t] for t in al2 if not np.isnan(tf2[t])}
        qlo_at2 = at_alarm(fail2, qlo2); y_at2 = at_alarm(fail2, y_v2)
        scores = np.array([qlo_at2[t] - y_at2[t] for t in qlo_at2])
        n2 = len(scores)
        qhat_side = _conformal_quantile(scores, alpha)
        sens = {}
        if n2 < 10:                          # too thin for α=0.10 — sensitivity
            sens = {"alpha_020_qhat_side": _conformal_quantile(scores, 0.20)}
        # TEST: report only
        alt = simulate_alarms(_series_by_traj(test, gTe), lam)
        failt = {t: alt[t] for t in alt if not np.isnan(tft[t])}
        qlo_att = at_alarm(failt, qlot); y_att = at_alarm(failt, y_te)
        tids_t = list(qlo_att)
        lb = {t: max(qlo_att[t] - qhat_side, 0.0) for t in tids_t}
        cov = np.array([y_att[t] >= lb[t] for t in tids_t], bool)
        caught = np.array([failt[t] < tft[t] for t in tids_t], bool)
        lbs = np.array([lb[t] for t in tids_t])
        leads = np.array([tft[t] - failt[t] for t in tids_t])
        results.append({
            "gate_q": q, "alpha_risk": ar, "certifiable": True,
            "lambda_V1": lam, "fmr_V1": k1 / n1, "cert_bound_V1": ucb1,
            "n_stable_V1": n1, "n_scores_V2": n2,
            "qhat_side": float(qhat_side), **sens,
            "test_alarm_moment": {
                "n_failing_alarms": len(tids_t),
                "n_caught": int(caught.sum()),
                "lb_coverage": float(cov.mean()),
                "lb_coverage_target": 1 - alpha,
                "LB": dist(lbs),
                "frac_LB_gt_budget": float((lbs > budget).mean()),
                "frac_LB_gt_budget_caught_only": float((lbs[caught] > budget).mean()) if caught.any() else None,
                "empirical_lead_caught": dist(leads[caught].clip(min=0)),
            },
            "diagnostic_raw_qlo": {
                "V2_alarm_moments": dist(list(qlo_at2.values())),
                "test_alarm_moments": dist(list(qlo_att.values())),
            },
        })

    save("e1.8b", {
        "alpha": alpha, "design": "V1=LTT-gate, V2=one-sided LB, test=report-only",
        "old_symmetric_bound_frac_gt_budget": 0.0,   # E1.8 motivating baseline
        "cells": results}, env["is_real"])


def e1_9(env, seeds, alpha):
    """Cross-domain shift stress test. Four cells: each domain in-domain
    (reference) and crossed. Train+calibrate on source; evaluate on target
    test partition only. τ mismatch (real 900 vs synth 300) is handled by
    evaluating against the target's NATIVE targets and reporting both raw
    intervals and intervals projected (clipped) onto [0, τ_target]."""
    from common.synthetic import generate
    s = seeds[0]
    sdf = generate(n_per_class=80, T=300, seed=7)   # same generator config as smoke tests
    sfeat = add_targets(sdf, build_features(sdf), C.TAU_SYNTH)
    sassign = load_or_make(sfeat, persist_name="split_seed42_synth.json")
    str_, sva, ste = partition(sfeat, sassign)

    def run(train, val, evalset, tau_eval):
        Xtr, ytr = Xy(train); Xva, yva = Xy(val); Xe, ye = Xy(evalset)
        cqr = CQR(alpha=alpha, seed=s, **CQR_KW).fit(Xtr, ytr)
        cqr.calibrate(Xva, yva, val["trajectory_id"].to_numpy())
        lo, hi, _ = cqr.predict_interval(Xe)
        ap = ~evalset["censored"].to_numpy()
        return {
            "raw": M.coverage_width(ye, lo, hi),
            "clipped_to_tau_eval": M.coverage_width(
                ye, np.clip(lo, 0, tau_eval), np.clip(hi, 0, tau_eval)),
            "approaching_only_raw": M.coverage_width(ye[ap], lo[ap], hi[ap]),
        }

    save("e1.9", {
        "alpha": alpha,
        "real_in_domain": run(env["train"], env["val"], env["test"], env["tau"]),
        "real_to_synth": run(env["train"], env["val"], ste, C.TAU_SYNTH),
        "synth_in_domain": run(str_, sva, ste, C.TAU_SYNTH),
        "synth_to_real": run(str_, sva, env["test"], env["tau"]),
    }, env["is_real"])


def e1_10(env, seeds, alpha):
    """Conservatism frontier: gate-score quantile q × α_risk sweep.
    For each cell, λ is LTT-calibrated on VALIDATION trajectories only, then
    operating characteristics are reported on TEST trajectories. A cell with
    no λ certifiable on validation is reported as such (no fabricated λ)."""
    from xgboost import XGBRegressor
    s = seeds[0]
    a, Xva = _fit_certified(env, s, alpha)
    Xtr, ytr = Xy(env["train"]); Xte, yte = Xy(env["test"])
    tau = env["tau"]
    appr = ~env["train"]["censored"].to_numpy()

    gate_kw = dict(n_estimators=CQR_KW.get("n_estimators", 200),
                   max_depth=CQR_KW.get("max_depth", 4),
                   learning_rate=0.05, subsample=0.9, random_state=s,
                   tree_method="hist", device="cuda")
    gates = {}
    for q in (0.25, 0.50, 0.75):
        if q == 0.50:
            gates[q] = a.cqr.mid_m       # reuse: same objective, same data
        else:
            m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                             **gate_kw)
            m.fit(np.asarray(Xtr)[appr], np.asarray(ytr, float)[appr])
            gates[q] = m

    grid = np.arange(5, tau, 5, dtype=float)
    val_tf = _t_fail_map(env["val"]); test_tf = _t_fail_map(env["test"])
    stable_val = [t for t, v in val_tf.items() if np.isnan(v)]
    n_stab = len(stable_val)
    alpha_risks = (0.01, 0.05, 0.10)
    budget = C.PREDECESSOR["iac_budget_s"]

    rows = []
    for q, gm in gates.items():
        gv = np.clip(gm.predict(Xva), 0, tau)
        gt_ = np.clip(gm.predict(Xte), 0, tau)
        vs = _series_by_traj(env["val"], gv)
        ts_ = _series_by_traj(env["test"], gt_)
        # single ascending λ walk per q (FMR monotone in λ), cached; each
        # α_risk then applies LTT's stop-at-first-violation rule to the cache
        cache = []
        for lam in grid:
            al = simulate_alarms(vs, lam)
            k = sum(al[t] is not None for t in stable_val)
            ucb = float(stats.beta.ppf(0.95, k + 1, n_stab - k)) if k < n_stab else 1.0
            cache.append((float(lam), k, ucb))
            if ucb > max(alpha_risks):
                break
        for ar in alpha_risks:
            pick = None
            for lam, k, ucb in cache:
                if ucb <= ar:
                    pick = (lam, k, ucb)
                else:
                    break
            if pick is None:
                rows.append({"gate_q": q, "alpha_risk": ar, "certifiable": False})
                continue
            lam, k, ucb = pick
            met = M.actuation_metrics(simulate_alarms(ts_, lam), test_tf, budget)
            rows.append({"gate_q": q, "alpha_risk": ar, "certifiable": True,
                         "lambda": lam, "fmr_val": k / n_stab,
                         "certified_fmr_bound": ucb, **met})

    fixed_ref = {"miss_rate": 0.1068, "lead_mean": 54.38}   # E1.7 fixed-60s rule
    beats = [r for r in rows if r.get("certifiable")
             and r["miss_rate"] <= fixed_ref["miss_rate"]]
    save("e1.10", {"alpha": alpha, "n_stable_val": n_stab, "grid_step": 5,
                   "rows": rows, "fixed_rule_reference": fixed_ref,
                   "cells_matching_fixed_missrate": beats}, env["is_real"])


def width_by_ttf(env, seeds, alpha):
    """Discussion diagnostic (correction pass, 2026-07-12): CQR interval
    geometry vs time-until-failure, CLIPPED to the valid domain [0, τ].

    Panel 1: mean clipped width vs TTF bin, failing test trajectories.
    Panel 2: mean clipped LOWER and UPPER bounds vs TTF bin — the paper's
             claim is that the lower bound collapses near failure while the
             upper bound retains survival possibility (hence E1.8's vacuous
             lead-time guarantee when gating on the lower bound).
    Plus: composition decomposition of the class-marginal width gap —
    each class's conditional-width curve reweighted by the other class's
    sample distribution over strata {stable-trajectory, post-failure,
    pre-failure TTF bins}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = seeds[0]
    Xtr, ytr = Xy(env["train"]); Xva, yva = Xy(env["val"])
    Xte, yte = Xy(env["test"])
    tau = env["tau"]
    cqr = CQR(alpha=alpha, seed=s, **CQR_KW).fit(Xtr, ytr)
    cqr.calibrate(Xva, yva, env["val"]["trajectory_id"].to_numpy())
    lo, hi, _ = cqr.predict_interval(Xte)
    lo, hi = np.asarray(lo), np.asarray(hi)
    n_final_crossed = int((lo > hi).sum())
    if n_final_crossed:                     # sort-fix crossed pairs, documented
        lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    lo_c, hi_c = np.clip(lo, 0, tau), np.clip(hi, 0, tau)
    w = hi_c - lo_c

    te = env["test"]
    cls_arr = te["class"].to_numpy()
    ttf = (te["t_fail"] - te["t"]).to_numpy(float)
    has_fail = te["t_fail"].notna().to_numpy()
    pre = has_fail & (ttf > 0)
    post = has_fail & (ttf <= 0)
    stable = ~has_fail
    edges = np.array([0, 15, 30, 60, 120, 240, 480, env["tau"]], float)
    centers = (edges[:-1] + edges[1:]) / 2
    nb = len(centers)

    # ---- per-class conditional curves over pre-failure TTF bins ------------
    curves = {}
    for cls in ("edfa", "nli", "ecl", "no_failure"):
        m = pre & (cls_arr == cls)
        if m.sum() == 0:
            continue
        idx = np.digitize(ttf[m], edges) - 1
        curves[cls] = {
            "bin_edges": edges.tolist(),
            "mean_width": [float(w[m][idx == b].mean()) if (idx == b).any() else None
                           for b in range(nb)],
            "mean_lo": [float(lo_c[m][idx == b].mean()) if (idx == b).any() else None
                        for b in range(nb)],
            "mean_hi": [float(hi_c[m][idx == b].mean()) if (idx == b).any() else None
                        for b in range(nb)],
            "n": [int((idx == b).sum()) for b in range(nb)],
        }

    # ---- composition decomposition over the FULL class marginal ------------
    # strata: pre-failure TTF bins 0..nb-1, then post-failure (nb), stable (nb+1)
    def strata_of(mask_cls):
        sid = np.full(mask_cls.sum(), nb + 1, int)       # default: stable
        tt, po, pr = ttf[mask_cls], post[mask_cls], pre[mask_cls]
        sid[po] = nb
        sid[pr] = np.digitize(tt[pr], edges) - 1
        return sid

    stratum_names = [f"ttf_{int(a)}-{int(b)}" for a, b in zip(edges[:-1], edges[1:])] \
        + ["post_failure", "stable_trajectory"]
    decomp = {}
    stats_ = {}
    for cls in ("edfa", "nli"):
        m = cls_arr == cls
        sid = strata_of(m)
        shares = np.array([(sid == k).mean() for k in range(nb + 2)])
        cond_w = np.array([w[m][sid == k].mean() if (sid == k).any() else 0.0
                           for k in range(nb + 2)])
        stats_[cls] = (shares, cond_w)
        decomp[cls] = {"stratum": stratum_names,
                       "share": shares.round(4).tolist(),
                       "cond_mean_width": cond_w.round(1).tolist()}
    obs = {c: float((stats_[c][0] * stats_[c][1]).sum()) for c in ("edfa", "nli")}
    cf = {"edfa_at_nli_mix": float((stats_["nli"][0] * stats_["edfa"][1]).sum()),
          "nli_at_edfa_mix": float((stats_["edfa"][0] * stats_["nli"][1]).sum())}
    # sanity: stratum-weighted marginal must reproduce the direct class mean
    for c in ("edfa", "nli"):
        direct = float(w[cls_arr == c].mean())
        assert abs(obs[c] - direct) < 1.0, (c, obs[c], direct)
    # pre-failure-only counterfactual (the literal reweighting requested)
    pre_stats = {}
    for cls in ("edfa", "nli"):
        m = pre & (cls_arr == cls)
        idx = np.digitize(ttf[m], edges) - 1
        sh = np.array([(idx == b).mean() for b in range(nb)])
        cw_ = np.array([w[m][idx == b].mean() if (idx == b).any() else 0.0
                        for b in range(nb)])
        pre_stats[cls] = (sh, cw_)
    pre_cf = {
        "edfa_observed": float((pre_stats["edfa"][0] * pre_stats["edfa"][1]).sum()),
        "nli_observed": float((pre_stats["nli"][0] * pre_stats["nli"][1]).sum()),
        "edfa_at_nli_ttf_mix": float((pre_stats["nli"][0] * pre_stats["edfa"][1]).sum()),
        "nli_at_edfa_ttf_mix": float((pre_stats["edfa"][0] * pre_stats["nli"][1]).sum()),
    }

    # ---- figure -------------------------------------------------------------
    d = RESULTS / "width_by_ttf"
    d.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for cls in ("edfa", "nli"):
        cv = curves[cls]
        ax1.plot(centers, cv["mean_width"], marker="o", label=cls)
        ax2.plot(centers, cv["mean_lo"], marker="v", linestyle="--",
                 label=f"{cls} lower")
        ax2.plot(centers, cv["mean_hi"], marker="^", label=f"{cls} upper")
    ax1.set_xlabel("true time-until-failure (s)")
    ax1.set_ylabel("mean clipped CQR width (s)")
    ax1.set_xscale("log"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_xlabel("true time-until-failure (s)")
    ax2.set_ylabel("mean clipped bound (s)")
    ax2.set_xscale("log"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    ax2.axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    fig.savefig(d / "width_vs_ttf.pdf")
    plt.close(fig)

    save("width_by_ttf", {
        "alpha": alpha, "clipped_to": [0, tau],
        "n_final_crossed_intervals_sortfixed": n_final_crossed,
        "curves": curves,
        "marginal_decomposition": {
            "per_stratum": decomp, "observed_marginal": obs,
            "counterfactual": cf},
        "pre_failure_only_reweighting": pre_cf,
        "figure": "results/width_by_ttf/width_vs_ttf.pdf",
    }, env["is_real"])


def e1_11(env, seeds, alpha):
    """Additive (review M2): coverage/width of the UNCONFORMALIZED CQR quantile
    heads (q_{alpha/2}, q_{1-alpha/2}), clipped to [0, tau] — no calibration.
    Same 10-seed protocol as E1.4. Shows what the conformal layer adds."""
    Xtr, ytr = Xy(env["train"]); Xte, yte = Xy(env["test"])
    tau = env["tau"]
    covs, widths = [], []
    for s in seeds:
        cqr = CQR(alpha=alpha, seed=s, **CQR_KW).fit(Xtr, ytr)
        lo = np.clip(cqr.lo_m.predict(Xte), 0, tau)
        hi = np.clip(cqr.hi_m.predict(Xte), 0, tau)
        cw = M.coverage_width(yte, lo, hi)
        covs.append(cw["coverage"]); widths.append(cw["mean_width"])
    save("e1.11", {"alpha": alpha,
                   "protocol": "raw q0.05/q0.95 heads, clipped to [0,tau], "
                               "no conformal calibration, 10 seeds",
                   "coverage_mean_ci": M.ci95(covs),
                   "width_mean_ci": M.ci95(widths)}, env["is_real"])


def _v1v2_split(val):
    """Replicates e1_8b's seeded, class-stratified V1/V2 split exactly."""
    rng = np.random.default_rng(C.SPLIT_SEED)
    v1 = []
    meta = val[["trajectory_id", "class"]].drop_duplicates()
    for _, g in meta.groupby("class"):
        tids = g["trajectory_id"].to_numpy().copy()
        rng.shuffle(tids)
        v1 += tids[:len(tids) // 2].tolist()
    v1 = set(v1)
    return (val[val["trajectory_id"].isin(v1)].reset_index(drop=True),
            val[~val["trajectory_id"].isin(v1)].reset_index(drop=True))


BOOTSTRAP_SEED = 20260712


def e1_12(env, seeds, alpha, B=2000):
    """Additive (review M3): trajectory-clustered bootstrap CIs (B=2000,
    percentile) for E1.2/E1.3/E1.4 coverage and the E1.8b LB coverage at the
    recommended (q=0.25, alpha_risk=0.10) cell. Coverage indicators come from
    seed-0 models (the seed-CI in the frozen JSONs quantifies training
    variability; this quantifies sampling variability under dependence)."""
    from xgboost import XGBRegressor
    s = seeds[0]
    Xtr, ytr = Xy(env["train"]); Xva, yva = Xy(env["val"])
    Xte, yte = Xy(env["test"])
    tau = env["tau"]
    tids_te = env["test"]["trajectory_id"].to_numpy()
    tva = env["val"]["trajectory_id"].to_numpy()
    uniq = np.unique(tids_te)

    per_traj = {}     # name -> {tid: (covered, total)}
    def add(name, cov_bool, tids):
        d = {}
        for t in np.unique(tids):
            m = tids == t
            d[int(t)] = (int(cov_bool[m].sum()), int(m.sum()))
        per_traj[name] = d

    rf = fit_rf(Xtr, ytr, s)
    for level, name in (("sample", "e1.2"), ("trajectory", "e1.3")):
        sc = SplitConformal(rf, alpha, level=level)
        sc.calibrate(Xva, yva, tva)
        lo, hi, _ = sc.predict_interval(Xte)
        add(name, (yte >= lo) & (yte <= hi), tids_te)
    cqr = CQR(alpha=alpha, seed=s, **CQR_KW).fit(Xtr, ytr)
    cqr.calibrate(Xva, yva, tva)
    lo, hi, _ = cqr.predict_interval(Xte)
    add("e1.4", (yte >= lo) & (yte <= hi), tids_te)

    # ---- E1.8b recommended cell, replicated exactly then asserted ----------
    a, _ = _fit_certified(env, s, alpha)
    V1, V2 = _v1v2_split(env["val"])
    XV1, _ = Xy(V1); XV2, yV2 = Xy(V2)
    tf1, tf2, tft = _t_fail_map(V1), _t_fail_map(V2), _t_fail_map(env["test"])
    stable1 = [t for t, v in tf1.items() if np.isnan(v)]
    gate_kw = dict(n_estimators=CQR_KW.get("n_estimators", 200),
                   max_depth=CQR_KW.get("max_depth", 4),
                   learning_rate=0.05, subsample=0.9, random_state=s,
                   tree_method="hist", device="cuda")
    appr = ~env["train"]["censored"].to_numpy()
    gm = XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.25, **gate_kw)
    gm.fit(np.asarray(Xtr)[appr], np.asarray(ytr, float)[appr])
    grid = np.arange(5, tau, 5, dtype=float)
    pick = None
    gV1 = np.clip(gm.predict(XV1), 0, tau)
    for lam in grid:
        al = simulate_alarms(_series_by_traj(V1, gV1), lam)
        k = sum(al[t] is not None for t in stable1)
        ucb = float(stats.beta.ppf(0.95, k + 1, len(stable1) - k)) if k < len(stable1) else 1.0
        if ucb <= 0.10:
            pick = float(lam)
        else:
            break
    frozen = json.loads((RESULTS / "e1.8b" / "result.json").read_text())
    fcell = next(c for c in frozen["cells"]
                 if c["gate_q"] == 0.25 and c["alpha_risk"] == 0.10)
    assert pick == fcell["lambda_V1"], (pick, fcell["lambda_V1"])
    gV2 = np.clip(gm.predict(XV2), 0, tau)
    al2 = simulate_alarms(_series_by_traj(V2, gV2), pick)
    qlo_v2 = a.cqr.lo_m.predict(XV2)
    y2s = _series_by_traj(V2, yV2); q2s = _series_by_traj(V2, qlo_v2)
    scores = []
    for t, t_a in al2.items():
        if t_a is None or np.isnan(tf2[t]):
            continue
        ts, qv = q2s[t]
        i = np.where(ts == t_a)[0][0]
        scores.append(qv[i] - y2s[t][1][i])
    qhat_side = _conformal_quantile(np.asarray(scores), alpha)
    assert qhat_side == fcell["qhat_side"], (qhat_side, fcell["qhat_side"])
    gTe = np.clip(gm.predict(Xte), 0, tau)
    alt = simulate_alarms(_series_by_traj(env["test"], gTe), pick)
    qlo_te = a.cqr.lo_m.predict(Xte)
    yts = _series_by_traj(env["test"], yte); qts = _series_by_traj(env["test"], qlo_te)
    lb_ind = {}
    for t, t_a in alt.items():
        if t_a is None or np.isnan(tft[t]):
            continue
        ts, qv = qts[t]
        i = np.where(ts == t_a)[0][0]
        lb = max(qv[i] - qhat_side, 0.0)
        lb_ind[int(t)] = (int(yts[t][1][i] >= lb), 1)
    point_lb = sum(c for c, _ in lb_ind.values()) / len(lb_ind)
    assert abs(point_lb - fcell["test_alarm_moment"]["lb_coverage"]) < 1e-12
    per_traj["e1.8b_lb_recommended"] = lb_ind

    # ---- clustered bootstrap ------------------------------------------------
    brng = np.random.default_rng(BOOTSTRAP_SEED)
    out = {}
    names = list(per_traj)
    draws = {n: [] for n in names}
    for _ in range(B):
        sample = brng.choice(uniq, size=len(uniq), replace=True)
        for n in names:
            d = per_traj[n]
            cov = tot = 0
            for t in sample:
                if int(t) in d:
                    c, m = d[int(t)]
                    cov += c; tot += m
            if tot:
                draws[n].append(cov / tot)
    for n in names:
        v = np.asarray(draws[n])
        d = per_traj[n]
        point = sum(c for c, _ in d.values()) / sum(m for _, m in d.values())
        out[n] = {"point": float(point),
                  "ci95_clustered_bootstrap": [float(np.percentile(v, 2.5)),
                                               float(np.percentile(v, 97.5))],
                  "n_bootstrap_effective": int(len(v))}
    save("e1.12", {"alpha": alpha, "B": B, "bootstrap_seed": BOOTSTRAP_SEED,
                   "protocol": "seed-0 indicators; resample 604 test "
                               "trajectories with replacement; percentile CI",
                   "coverage": out}, env["is_real"])


def e1_13(env, seeds, alpha):
    """Additive (review M4): the fixed rule's own threshold swept over the LTT
    grid on the seed-0 point predictor (persistence 3) — the uncertified
    operating curve. No calibration anywhere."""
    a, _ = _fit_certified(env, seeds[0], alpha)
    Xte, yte = Xy(env["test"])
    tau = env["tau"]
    _, _, mid_t, _, _ = a.predict_interval(Xte)
    series = _series_by_traj(env["test"], mid_t)
    tfm = _t_fail_map(env["test"])
    budget = C.PREDECESSOR["iac_budget_s"]
    curve = []
    for lam in np.arange(5, tau, 5, dtype=float):
        met = M.actuation_metrics(simulate_alarms(series, lam), tfm, budget)
        curve.append({"lambda": float(lam),
                      "fmr": met["false_migration_rate"],
                      "miss": met["miss_rate"],
                      "lead_mean": met["lead_mean"],
                      "n_caught": met["n_caught"]})
    at60 = next(c for c in curve if c["lambda"] == 60.0)
    frozen = json.loads((RESULTS / "e1.7" / "result.json").read_text())
    ref = frozen["fixed_60s_point_rule_test"]
    assert abs(at60["fmr"] - ref["false_migration_rate"]) < 1e-12
    assert abs(at60["miss"] - ref["miss_rate"]) < 1e-12
    save("e1.13", {"alpha": alpha, "grid": "5..895 step 5, persistence 3",
                   "score": "two-stage median point prediction (as E1.7 fixed rule)",
                   "consistency_lambda60_matches_e1_7": True,
                   "curve": curve}, env["is_real"])


REGISTRY = {"e1.1": e1_1,
            "e1.2": lambda e, s, a: _sc(e, "sample", "e1.2", s, a),
            "e1.3": lambda e, s, a: _sc(e, "trajectory", "e1.3", s, a),
            "e1.4": e1_4, "e1.5": e1_5, "e1.6": e1_6,
            "e1.7": lambda e, s, a: e1_7(e, s, a, args_alpha_risk=(0.15 if not e["is_real"] else C.RISK_ALPHA)),
            "e1.8": e1_8, "e1.8b": e1_8b, "e1.9": e1_9, "e1.10": e1_10,
            "e1.11": e1_11, "e1.12": e1_12, "e1.13": e1_13,
            "width_by_ttf": width_by_ttf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(REGISTRY) + ["all"])
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=C.DEFAULT_ALPHA)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--fast", action="store_true", help="small models, smoke test only")
    args = ap.parse_args()
    if args.fast:
        CQR_KW.update(n_estimators=50, max_depth=3)
    env = prepare(force_synth=args.synthetic)
    seeds = C.TREE_SEEDS[:args.seeds] if args.seeds else C.TREE_SEEDS
    todo = list(REGISTRY) if args.exp == "all" else [args.exp]
    for e in todo:
        print(f"\n=== {e} ===", file=sys.stderr)
        REGISTRY[e](env, seeds, args.alpha)


if __name__ == "__main__":
    main()
