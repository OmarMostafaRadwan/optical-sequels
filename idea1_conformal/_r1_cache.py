"""Revision R1, step 1 — fit once per split, cache per-sample predictions.

REVISION_PLAN_R1 §2.00 (compute policy: reuse first). No per-sample
predictions from the frozen runs were saved, so each split is fitted ONCE
here, through the exact E1.15 code path (`_stageb.fit_pipeline` +
`grid_from_fit`), and every per-sample quantity the R1 analyses need is
written to `results/r1_cache/` (gitignored; regenerable). All R1 analyses
(`_r1_analyses.py`) then recalibrate and recount from these caches without
refitting.

Reproduction gate (RAISES, never warns): at model seed 0, the certification
rows produced here must equal `results/e1.15/result.json` per_seed rows for
the same split seed on every reported key — so the cache is provably the
model behind the frozen numbers. At split seed 42 the routed Treatment-A
intervals rebuilt from cached heads must also equal `predict_interval`.

Cached per split (val and test rows, partition order):
  meta      trajectory_id, lightpath_id, t, y (T1 label), t_fail, class code
  p_cens    stage-1 RF P(censored)            (Treatment A router)
  a_lo/hi/mid   raw heads of Treatment A's approaching-only CQR (q.05/.95/.5)
  a_qhat    Treatment A's conformal correction (one-per-lightpath draw)
  g25, g75  extra gate heads (g50 = a_mid)
  f_lo/hi/mid   raw heads of the all-sample CQR (E1.4 / E1.5-B / E1.6 heads)
  lpb_<c0>  T2 lower-quantile head (alpha=0.10) for c0 in LPB_C0S, fit on
            train rows with t <= tau - c0 against min(y, c0)
  rf        RF point prediction (predecessor regressor, one model seed)
  cls_proba failure-type RF classifier probabilities (seed 42 only; E-G)
"""
from __future__ import annotations
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common import config as C
from common.splits import make_split_grouped
from ._stageb import fit_pipeline, grid_from_fit, check_split, env_from_assign

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "r1_cache"
ALPHA = C.DEFAULT_ALPHA
LPB_ALPHA = 0.10
LPB_C0S = (60, 120, 300)          # prespecified; 120 s is the primary c0
CLASS_CODE = {c: i for i, c in enumerate(C.CLASSES)}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse",
                                        "HEAD"], text=True).strip()
    except Exception:                                   # pragma: no cover
        return "unknown"


def _xgb(q, seed):
    from xgboost import XGBRegressor
    return XGBRegressor(objective="reg:quantileerror", quantile_alpha=q,
                        n_estimators=200, max_depth=4, learning_rate=0.05,
                        subsample=0.9, random_state=seed, tree_method="hist",
                        device="cuda")


def _rows_equal(new_rows, old_rows, keys):
    for old in old_rows:
        new = next((r for r in new_rows
                    if abs(r["gate_q"] - old["gate_q"]) < 1e-9
                    and abs(r["alpha_risk"] - old["alpha_risk"]) < 1e-9), None)
        if new is None or bool(new.get("certifiable")) != bool(old.get("certifiable")):
            return False
        if old.get("certifiable") and any(new[k] != old[k] for k in keys
                                           if k in old):
            return False
    return True


def build(feat, split_seed, model_seed, helpers, e115_by_seed,
          arrays=True, with_rf=True, with_class=False) -> dict:
    """Fit split `split_seed` with `model_seed`; return the certification grid
    and (if `arrays`) write the per-sample cache."""
    t0 = time.time()
    assign = make_split_grouped(feat, seed=split_seed)
    ck = check_split(feat, assign)
    env = env_from_assign(feat, assign, C.TAU_REAL, f"grouped_seed{split_seed}")
    Xy = helpers["Xy"]
    a, gates = fit_pipeline(env, helpers, model_seed)
    grid = grid_from_fit(a, gates, env, helpers)      # calibrates `a`
    timing = {"pipeline_s": time.time() - t0}

    if model_seed == 0 and split_seed in e115_by_seed:
        old = e115_by_seed[split_seed]
        keys = ("lambda", "miss_rate", "n_caught", "lead_mean",
                "false_migration_rate_lightpath", "frac_lead_gt_budget",
                "fmr_val", "k_val", "certified_fmr_bound")
        ok = (_rows_equal(grid["ltt_rows"], old["ltt_rows"], keys)
              and _rows_equal(grid["crc_rows"], old["crc_rows"], keys)
              and all(grid["fixed_60s_point_rule_test"][k]
                      == old["fixed_60s_point_rule_test"][k]
                      for k in ("miss_rate", "n_caught", "lead_mean",
                                "false_migration_rate_lightpath")))
        if not ok:
            raise RuntimeError(f"split seed {split_seed}: refit does not "
                               "reproduce results/e1.15 per_seed rows")
        grid["reproduces_e1_15"] = True

    if not arrays:
        return {"grid": grid, "split_check": ck, "timing": timing}

    tau = env["tau"]
    Xtr, ytr = Xy(env["train"])
    out = {"a_qhat": np.float64(a.cqr.qhat_),
           "stage1_val_err": np.float64(a.stage1_val_err_)}
    full = None
    from .conformal import CQR
    t1 = time.time()
    full = CQR(alpha=ALPHA, seed=model_seed).fit(Xtr, ytr)
    lpb = {}
    ttr = env["train"]["t"].to_numpy()
    for c0 in LPB_C0S:
        w = ttr <= tau - c0
        m = _xgb(LPB_ALPHA, model_seed)
        m.fit(Xtr[w], np.minimum(ytr[w], c0))
        lpb[c0] = m
    timing["xgb_extra_s"] = time.time() - t1
    rf = cls = None
    if with_rf:
        t1 = time.time()
        rf = helpers["fit_rf"](Xtr, ytr, model_seed)
        timing["rf_s"] = time.time() - t1
    if with_class:
        from sklearn.ensemble import RandomForestClassifier
        t1 = time.time()
        cls = RandomForestClassifier(n_estimators=150, max_depth=12,
                                     min_samples_leaf=4,
                                     random_state=model_seed, n_jobs=-1)
        cls.fit(Xtr, env["train"]["class"].map(CLASS_CODE).to_numpy())
        timing["class_rf_s"] = time.time() - t1

    for part in ("val", "test"):
        df = env[part]
        X, y = Xy(df)
        p = {"tid": df["trajectory_id"].to_numpy(np.int32),
             "lp": df["lightpath_id"].to_numpy(np.int32),
             "t": df["t"].to_numpy(np.int32),
             "y": y.astype(np.float32),
             "t_fail": df["t_fail"].to_numpy(np.float32),
             "cls": df["class"].map(CLASS_CODE).to_numpy(np.int8),
             "p_cens": a.clf.predict_proba(X)[:, list(a.clf.classes_).index(True)].astype(np.float32),
             "a_lo": a.cqr.lo_m.predict(X), "a_hi": a.cqr.hi_m.predict(X),
             "a_mid": a.cqr.mid_m.predict(X),
             "g25": gates[0.25].predict(X), "g75": gates[0.75].predict(X),
             "f_lo": full.lo_m.predict(X), "f_hi": full.hi_m.predict(X),
             "f_mid": full.mid_m.predict(X)}
        for c0, m in lpb.items():
            p[f"lpb_{c0}"] = m.predict(X)
        if rf is not None:
            p["rf"] = rf.predict(X).astype(np.float32)
        if cls is not None:
            p["cls_proba"] = cls.predict_proba(X).astype(np.float32)
        if part == "test" and split_seed == 42:
            # rebuilt routed intervals must equal TwoStageCQR.predict_interval
            lo, hi, mid, _, _ = a.predict_interval(X)
            rlo, rhi, rmid = routed_A(p, out["a_qhat"], tau)
            if not (np.allclose(lo, rlo) and np.allclose(hi, rhi)
                    and np.allclose(mid, rmid)):
                raise RuntimeError("cached Treatment-A heads do not rebuild "
                                   "predict_interval")
        out.update({f"{part}_{k}": v for k, v in p.items()})

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"split{split_seed}_m{model_seed}.npz", **out)
    meta = {"split_seed": split_seed, "model_seed": model_seed,
            "split": f"lightpath-grouped seed {split_seed}",
            "protocol": "E1.15 pipeline (fit_pipeline+grid_from_fit); "
                        "one-per-lightpath conformal calibration draw",
            "git_commit": git_commit(), "split_check": ck,
            "grid": grid, "timing": timing,
            "lpb_c0s": list(LPB_C0S), "lpb_alpha": LPB_ALPHA}
    (CACHE / f"split{split_seed}_m{model_seed}.json").write_text(
        json.dumps(meta, indent=1, default=float))
    return meta


def routed_A(p, qhat, tau):
    """Treatment A's predict_interval, rebuilt from cached heads (exactly
    censored.TwoStageCQR.predict_interval)."""
    pc = np.asarray(p["p_cens"], float)
    lo = np.full(len(pc), float(tau)); hi = lo.copy(); mid = lo.copy()
    m = pc < 0.90
    lo[m] = np.clip(np.asarray(p["a_lo"])[m] - qhat, 0, tau)
    mid[m] = np.clip(np.asarray(p["a_mid"])[m], 0, tau)
    h = np.clip(np.asarray(p["a_hi"])[m] + qhat, 0, tau)
    h[~(pc[m] <= 0.10)] = tau
    hi[m] = h
    return lo, hi, mid


def main():
    import argparse
    from . import experiments as E
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="42-66")
    ap.add_argument("--model-seeds", default="0")
    ap.add_argument("--no-arrays", action="store_true")
    ap.add_argument("--class-clf", action="store_true")
    args = ap.parse_args()
    rng = lambda s: (list(range(int(s.split("-")[0]), int(s.split("-")[1]) + 1))
                     if "-" in s else [int(x) for x in s.split(",")])
    env = E.prepare()
    feat = E._whole_feat(env)
    e115 = json.loads((ROOT / "results" / "e1.15" / "result.json").read_text())
    by_seed = {p["seed"]: p for p in e115["per_seed"]}
    for ms in rng(args.model_seeds):
        for ss in rng(args.splits):
            f = CACHE / f"split{ss}_m{ms}.json"
            if f.exists():
                print(f"[r1-cache] split {ss} m{ms} cached, skip", flush=True)
                continue
            t0 = time.time()
            res = build(feat, ss, ms, E._stageb_helpers(), by_seed,
                        arrays=not args.no_arrays,
                        with_rf=not args.no_arrays,
                        with_class=args.class_clf and ss == 42)
            if args.no_arrays:
                CACHE.mkdir(parents=True, exist_ok=True)
                res.update({"split_seed": ss, "model_seed": ms,
                            "git_commit": git_commit()})
                f.write_text(json.dumps(res, indent=1, default=float))
            print(f"[r1-cache] split {ss} m{ms} done {time.time()-t0:.0f}s "
                  f"{res.get('timing')}", flush=True)


if __name__ == "__main__":
    main()
