"""Resubmission (R2): quantities requested in the second-round reviews that
need no model refit. Everything is recomputed from the raw benchmark, the
R1 per-split caches (results/r1_cache, model seed 0) or stored result files.

  1. Recurrence as identification (R1 reviewer): nearest-baseline matching
     of each test trajectory to the training trajectory with the closest
     baseline OSNR, trajectory-level split (splits/split_seed42.json), over
     test trajectories with a same-lightpath sibling in training; sibling
     baseline differences (mean and count above 0.04 dB).
  2. Risk denominators: validation and test lightpaths with at least one
     stable trajectory, split 42.
  3. Warnings counted over ALL failing test trajectories (R2 reviewer): a
     qualifying warning is an alarm before the crossing whose alarm-time
     lower bound exceeds the 6.7 s reference budget; resplits where the gate
     cannot be certified contribute zero. Also the realized lead above
     6.7 s over all failing trajectories for every policy of results/r1_ed.
  4. Point prediction before failure (Table 1): the earlier "y < 900"
     column also contains post-failure samples (y = 0). MAE on failing
     trajectories at t < t_fail, grouped split 42, for the RF (cache) and
     every heuristic; re-implemented heuristics also on the trajectory-level
     split. Gate: the cached rows must reproduce the stored all-failing-
     sample MAEs (RAISES otherwise).

Writes results/r2_extra/result.json.  Run: python -m idea1_conformal._r2_extra
"""
from __future__ import annotations
import json
import subprocess

import numpy as np

from common import config as C
from ._r1_analyses import ROOT, RES, CACHE, load, pcts, heuristic_predictions, TAU
from ._r1_baselines import FUNCS, FEATURE_NAMES, x_from_osnr

SPLITS = list(range(42, 67))
BUDGET = C.PREDECESSOR["iac_budget_s"]


def raw():
    from common.data_loader import load as load_raw
    df, is_real = load_raw(prefer_real=True)
    assert is_real
    return df


def recurrence(df):
    base = df[df["t"] < 10].groupby("trajectory_id")["osnr"].mean().to_dict()
    sp = json.loads((ROOT / "splits" / "split_seed42.json").read_text())
    k = {x.lower(): x for x in sp}
    tr = [int(x) for x in sp[k["train"]]]; te = [int(x) for x in sp[k["test"]]]
    trs = set(tr); tra = np.array(tr); trb = np.array([base[t] for t in tr])
    elig = [t for t in te if any((t // 4) * 4 + j in trs for j in range(4) if (t // 4) * 4 + j != t)]
    hit = int(sum(tra[np.argmin(np.abs(trb - base[t]))] // 4 == t // 4 for t in elig))
    b4 = np.array([base[t] for t in sorted(base)]).reshape(-1, 4)
    cls = df.groupby("trajectory_id")["class"].first().to_numpy()[:4]
    ci = {c: i for i, c in enumerate(cls)}
    d_edfa = np.abs(b4[:, ci["edfa"]] - b4[:, ci["no_failure"]])
    d_ecl = np.abs(b4[:, ci["ecl"]] - b4[:, ci["no_failure"]])
    L = df.groupby("trajectory_id")["lp_length_km"].first().to_numpy().reshape(-1, 4)[:, 0]
    _, cnt = np.unique(L, return_counts=True)
    return {"trajectory_level_split": "splits/split_seed42.json",
            "n_test_with_sibling_in_train": len(elig),
            "n_nearest_baseline_same_lightpath": hit,
            "frac_nearest_baseline_same_lightpath": hit / len(elig),
            "edfa_minus_no_failure_abs_mean_db": float(d_edfa.mean()),
            "edfa_minus_no_failure_n_pairs_above_0p04_db": int((d_edfa > 0.04).sum()),
            "ecl_minus_no_failure_abs_mean_db": float(d_ecl.mean()),
            "n_lightpaths": int(len(L)), "n_distinct_lengths": int(len(cnt)),
            "n_lightpaths_sharing_length_with_another": int(cnt[cnt > 1].sum())}


def denominators():
    D = load(42)
    out = {}
    for part in ("val", "test"):
        P = D[part]
        stable_lp = set(P.lp[~P.fail].tolist())
        out[part] = {"n_lightpaths": int(len(set(P.lp.tolist()))),
                     "n_lightpaths_with_stable_trajectory": len(stable_lp),
                     "n_failing_trajectories": int(P.fail.sum()),
                     "n_failing_catchable_tfail_gt_12": int((P.tf > 12).sum())}
    return out


def warnings_all_failures():
    ef = json.loads((RES / "r1_ef" / "result.json").read_text())
    ed = json.loads((RES / "r1_ed" / "result.json").read_text())
    per_ed = {p["split_seed"]: p["policies"] for p in ed["per_split"]}
    cells = {}
    for sp in ef["per_split"]:
        s = sp["split_seed"]
        nf = per_ed[s]["q50|ltt|0.1"]["n_failing"]
        for c in sp["cells"]:
            key = f'{c["rule"]}|q{c["gate_q"]:.2f}|{c["alpha_risk"]}'
            row = cells.setdefault(key, {"rate": [], "n_certifiable": 0, "n_failing": []})
            row["n_failing"].append(nf)
            if not c.get("certifiable", False):
                row["rate"].append(0.0)
                continue
            row["n_certifiable"] += 1
            ii = c["test"]["ii_caught_before_crossing"]
            row["rate"].append(ii["n_alarms"] * ii["frac_LB_gt_budget"] / nf)
            if s == 42:
                i = c["test"]["i_all_alarmed_failing"]
                row["split42"] = {"n_failing": nf, "n_alarmed_failing": i["n_alarms"],
                                  "n_alarm_at_or_after_crossing": i["n_post_failure_alarms"],
                                  "n_alarm_before_crossing": ii["n_alarms"],
                                  "n_before_crossing_LB_gt_budget":
                                      int(round(ii["n_alarms"] * ii["frac_LB_gt_budget"])),
                                  "coverage_clipped_target_all_alarmed": i["coverage_clipped_target"]}
    out = {}
    for key, r in cells.items():
        out[key] = {"qualifying_rate_all_failures": pcts(r["rate"]),
                    "n_certifiable_of_25": r["n_certifiable"],
                    **({"split42": r["split42"]} if "split42" in r else {})}
    lead = {}
    for pol in per_ed[42]:
        v, ndep = [], 0
        for s in SPLITS:
            r = per_ed[s][pol]
            nf = per_ed[s]["q50|ltt|0.1"]["n_failing"]
            if r.get("lambda") is None or not np.isfinite(r.get("frac_lead_gt_budget", np.nan)):
                v.append(0.0)               # not deployable on this resplit
                continue
            ndep += 1
            v.append(r["n_caught"] * r["frac_lead_gt_budget"] / nf)
        lead[pol] = {**pcts(v), "n_deployable_of_25": ndep}
    return {"definition": "alarm before the crossing with alarm-time lower bound > "
                          f"{BUDGET} s, divided by all failing test trajectories; "
                          "non-certifiable resplits count as zero",
            "alarm_time_bound_cells": out,
            "realized_lead_gt_budget_all_failures": lead}


def before_failure(df):
    osnr = {int(t): g.sort_values("t")["osnr"].to_numpy() for t, g in df.groupby("trajectory_id")}
    ei = json.loads((RES / "r1_ei" / "result.json").read_text())["measured"]
    eib = json.loads((RES / "r1_ei_baselines" / "result.json").read_text())["grouped_split_seed42"]["target_cap_900"]["rows"]
    z = np.load(CACHE / "split42_m0.npz")
    tid, t, y = z["test_tid"], z["test_t"], z["test_y"].astype(float)
    tf = z["test_t_fail"].astype(float)
    fail = ~np.isnan(tf)
    pre = fail & (t < np.where(fail, tf, np.inf))
    appr = y < TAU

    def chk(e, want, what):
        got = float(e[appr].mean())
        if abs(got - want) > 1e-6:
            raise SystemExit(f"[r2] {what}: {got} vs stored {want}")

    g = {}
    e = np.abs(np.clip(z["test_rf"], 0, TAU) - y)
    chk(e, json.loads((RES / "e1.1" / "result.json").read_text())["approaching_mae"], "RF grouped")
    g["RF (model seed 0)"] = float(e[pre].mean())
    Xg = x_from_osnr(osnr, tid, t)
    for bc in (300.0, 900.0):
        for n, f in FUNCS.items():
            name = f"{n} (fallback cap {int(bc)})"
            e = np.abs(np.asarray(f(Xg, FEATURE_NAMES, cap=bc), float) - y)
            chk(e, eib[name]["mae_approaching"], name)
            g["original code: " + name] = float(e[pre].mean())
    e = np.abs(900.0 - y)
    chk(e, eib["constant 900"]["mae_approaching"], "constant 900")
    g["constant 900"] = float(e[pre].mean())
    hp = heuristic_predictions(osnr)
    for n in ("moving_average_ewma", "linear_extrapolation", "simple_threshold"):
        p = np.array([hp[int(a)][n][int(b) - 10] for a, b in zip(tid, t)])
        e = np.abs(p - y)
        chk(e, ei["grouped"][n]["mae_approaching"], "re-implemented " + n)
        g["re-implemented: " + n] = float(e[pre].mean())
    # re-implemented heuristics on the trajectory-level split of this re-implementation
    from . import experiments as E
    te = E.prepare(oldsplit=True)["test"]
    yo = te["y"].to_numpy(float); po = (~te["censored"].to_numpy()) & (yo > 0)
    ao = yo < TAU
    old = {}
    for n in ("moving_average_ewma", "linear_extrapolation", "simple_threshold"):
        p = np.array([hp[int(a)][n][int(b) - 10] for a, b in
                      zip(te["trajectory_id"].to_numpy(), te["t"].to_numpy())])
        e = np.abs(p - yo)
        want = ei["old_split_bridge"][n]["mae_approaching"]
        if abs(float(e[ao].mean()) - want) > 1e-6:
            raise SystemExit(f"[r2] old-split {n} not reproduced")
        old["re-implemented: " + n] = float(e[po].mean())
    # RF before failure over the 25 grouped resplits (cache, model seed 0)
    rs = []
    for s in SPLITS:
        T = load(s)["test"]
        pm = T.fail[:, None] & (T.t < T.tf[:, None])
        rs.append(float(np.abs(np.clip(T["rf"], 0, TAU) - T.y)[pm].mean()))
    return {"population": "failing test trajectories at t < t_fail",
            "grouped_split42": {"n_samples": int(pre.sum()), "n_failing_all_samples": int(appr.sum()),
                                "mae": g},
            "trajectory_level_split": {"n_samples": int(po.sum()), "mae": old},
            "rf_grouped_resplits": pcts(rs)}


def main():
    df = raw()
    out = {"item": "R2 additions without refitting",
           "recurrence_identification": recurrence(df),
           "risk_denominators_split42": denominators(),
           "warnings_all_failures": warnings_all_failures(),
           "point_prediction_before_failure": before_failure(df),
           "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                 text=True).strip(),
           "data": "REAL"}
    d = RES / "r2_extra"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
