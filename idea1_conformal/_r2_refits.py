"""Resubmission (R2): the two quantities that need a model refit.

Population "before failure" = failing trajectories at t < t_fail (y > 0 and
not censored); the earlier "approaching" subset (y < tau) also contains the
post-failure samples of failing trajectories (y = 0).

  1. RF point prediction on the trajectory-level split of this
     re-implementation (splits/split_seed42.json), model seed TREE_SEEDS[0]:
     MAE before failure. Gate: the refit must reproduce the stored
     results/e1.1_oldsplit approaching_mae exactly (RAISES otherwise).
  2. Cross-domain shift (E1.9): CQR coverage on the before-failure samples of
     the evaluation domain. Gate: each cell must reproduce the stored
     results/e1.9 approaching_only_raw coverage exactly (RAISES otherwise).

Writes results/r2_refits/result.json.  Run: python -m idea1_conformal._r2_refits
"""
from __future__ import annotations
import json
import subprocess

import numpy as np

from common import config as C
from common import metrics as M
from common.censoring import add_targets
from common.features import build_features
from common.splits import load_or_make, partition
from . import experiments as E
from .conformal import CQR

ROOT = E.RESULTS.parent


def prefail(part):
    return (~part["censored"].to_numpy()) & (part["y"].to_numpy(float) > 0)


def rf_oldsplit():
    env = E.prepare(oldsplit=True)
    Xtr, ytr = E.Xy(env["train"]); Xte, yte = E.Xy(env["test"])
    rf = E.fit_rf(Xtr, ytr, C.TREE_SEEDS[0])
    p = rf.predict(Xte)
    appr = ~env["test"]["censored"].to_numpy()
    stored = json.loads((E.RESULTS / "e1.1_oldsplit" / "result.json").read_text())["approaching_mae"]
    got = float(np.abs(p[appr] - yte[appr]).mean())
    if abs(got - stored) > 1e-6:
        raise SystemExit(f"[r2] RF old-split refit does not reproduce e1.1_oldsplit: {got} vs {stored}")
    pre = prefail(env["test"])
    return {"model_seed": C.TREE_SEEDS[0], "split": env["split_name"],
            "mae_failing_all_samples_reproduced": got,
            "mae_before_failure": float(np.abs(p[pre] - yte[pre]).mean()),
            "n_before_failure": int(pre.sum()), "n_failing_all_samples": int(appr.sum())}


def shift():
    from common.synthetic import generate
    s = C.TREE_SEEDS[0]
    alpha = C.DEFAULT_ALPHA
    env = E.prepare()
    sdf = generate(n_per_class=80, T=300, seed=7)
    sfeat = add_targets(sdf, build_features(sdf), C.TAU_SYNTH)
    sfeat["lightpath_id"] = sfeat["trajectory_id"]
    sassign = load_or_make(sfeat, persist_name="split_seed42_synth.json")
    str_, sva, ste = partition(sfeat, sassign)
    stored = json.loads((E.RESULTS / "e1.9" / "result.json").read_text())

    def run(name, train, val, evalset):
        Xtr, ytr = E.Xy(train); Xe, ye = E.Xy(evalset)
        cal = E._cal_draw(val)
        Xcal, ycal = E.Xy(cal)
        cqr = CQR(alpha=alpha, seed=s, **E.CQR_KW).fit(Xtr, ytr)
        cqr.calibrate(Xcal, ycal, cal["trajectory_id"].to_numpy())
        lo, hi, _ = cqr.predict_interval(Xe)
        ap = ~evalset["censored"].to_numpy()
        rep = M.coverage_width(ye[ap], lo[ap], hi[ap])
        want = stored[name]["approaching_only_raw"]["coverage"]
        if abs(rep["coverage"] - want) > 1e-9:
            raise SystemExit(f"[r2] e1.9 {name} not reproduced: {rep['coverage']} vs {want}")
        pre = prefail(evalset)
        return {"failing_all_samples_raw_reproduced": rep,
                "before_failure_raw": M.coverage_width(ye[pre], lo[pre], hi[pre])}

    return {"real_in_domain": run("real_in_domain", env["train"], env["val"], env["test"]),
            "real_to_synth": run("real_to_synth", env["train"], env["val"], ste),
            "synth_in_domain": run("synth_in_domain", str_, sva, ste),
            "synth_to_real": run("synth_to_real", str_, sva, env["test"])}


def main():
    out = {"item": "R2 refits: RF before-failure MAE on the trajectory-level split; "
                   "domain-shift coverage before failure",
           "population_before_failure": "failing trajectories, t < t_fail (y > 0, not censored)",
           "rf_trajectory_level_split": rf_oldsplit(),
           "shift": shift(),
           "git_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                 text=True).strip(),
           "data": "REAL"}
    d = E.RESULTS / "r2_refits"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
