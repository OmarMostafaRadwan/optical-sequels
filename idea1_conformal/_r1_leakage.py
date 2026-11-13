"""R1 (2026-11-13): leakage cost of trajectory-level splitting, over 25 splits.

PRESPECIFIED (written before running):
  * trajectory-level side: common.splits.make_split (class-stratified,
    65/15/20 of trajectories) with seeds 42..66; RF = experiments.fit_rf with
    model seed 0, trained on the training partition, test MAE on the test
    partition (T1 label, all samples). The seed-42 split must equal
    splits/split_seed42.json (raises otherwise).
  * grouped side: the 25 lightpath-grouped resplits (seeds 42..66) already
    cached in results/r1_cache (RF model seed 0, same features and label).
  * leakage cost = MAE_grouped / MAE_trajectory - 1 over all 25 x 25 pairs
    (seed pairing across split types is arbitrary, so every pair is used);
    reported as median [5th, 95th percentile]. Each side's MAE distribution
    is reported too.

Usage: python -m idea1_conformal._r1_leakage
"""
from __future__ import annotations
import json
import time

import numpy as np

from common import config as C
from common.data_loader import load
from common.features import build_features
from common.censoring import add_targets
from common.splits import make_split, partition
from . import experiments as E
from ._r1_analyses import save, pcts, ROOT, CACHE

SEEDS = list(range(42, 67))


def main():
    df, is_real = load(prefer_real=True)
    assert is_real
    feat = add_targets(df, build_features(df), C.TAU_REAL)
    feat["lightpath_id"] = feat["trajectory_id"] // 4
    frozen = json.loads((ROOT / "splits" / "split_seed42.json").read_text())
    traj = {}
    for s in SEEDS:
        t0 = time.time()
        assign = make_split(feat, seed=s)
        if s == 42 and any(sorted(assign[k]) != sorted(frozen[k]) for k in frozen):
            raise RuntimeError("seed-42 trajectory-level split != splits/split_seed42.json")
        tr, va, te = partition(feat, assign)
        Xtr, ytr = E.Xy(tr); Xte, yte = E.Xy(te)
        rf = E.fit_rf(Xtr, ytr, 0)
        traj[s] = float(np.mean(np.abs(rf.predict(Xte) - yte)))
        print(f"[leak] trajectory split {s}: MAE {traj[s]:.3f} ({time.time()-t0:.0f}s)",
              flush=True)
    grp = {}
    for s in SEEDS:
        z = np.load(CACHE / f"split{s}_m0.npz")
        grp[s] = float(np.mean(np.abs(z["test_rf"].astype(float) - z["test_y"].astype(float))))
    t = np.array([traj[s] for s in SEEDS]); g = np.array([grp[s] for s in SEEDS])
    ratios = (g[:, None] / t[None, :] - 1.0).ravel()
    save("leakage", {
        "item": "leakage cost of trajectory-level splitting (RF MAE, 25 + 25 splits)",
        "estimator": "MAE_grouped / MAE_trajectory - 1 over all 25 x 25 pairs",
        "trajectory_level_mae": {"per_seed": traj, "summary": pcts(t)},
        "grouped_mae": {"per_seed": grp, "summary": pcts(g)},
        "leakage_cost_relative": pcts(ratios),
        "leakage_cost_percent": pcts(100 * ratios),
        "n_pairs": int(ratios.size)},
        SEEDS, "trajectory-level splits: make_split seeds 42-66; grouped: "
               "r1_cache seeds 42-66; RF model seed 0")


if __name__ == "__main__":
    main()
