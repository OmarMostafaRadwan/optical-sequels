"""R1 item 6 (2026-11-13): does the predecessor's RF MAE (73.23 s) reproduce
on the predecessor's OWN trajectory-level partition?

The predecessor project saved its partition as trajectory-id arrays
(real_data_features/{train,val,test}_trajectory_ids.npy). This module
  1. writes them to splits/split_predecessor_original.json;
  2. verifies, row for row, that this repo's features and labels on that test
     partition equal the predecessor's saved X_test (current OSNR column) and
     y_test after sorting by (trajectory, time) — raises otherwise;
  3. refits the E1.1 random forest (experiments.fit_rf, seeds 0..9) on that
     partition and reports test MAE, mean and 95% CI, as E1.1 does.

Usage: python -m idea1_conformal._r1_predsplit "<predecessor project dir>"
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

from common import config as C
from common import metrics as M
from common.data_loader import load
from common.features import build_features
from common.censoring import add_targets
from common.splits import partition
from . import experiments as E
from ._r1_analyses import save, ROOT


def main():
    pred = Path(sys.argv[1]) / "real_data_features"
    ids = {p: np.load(pred / f"{p}_trajectory_ids.npy").astype(int).tolist()
           for p in ("train", "val", "test")}
    sp = ROOT / "splits" / "split_predecessor_original.json"
    sp.write_text(json.dumps(ids))
    df, is_real = load(prefer_real=True)
    assert is_real
    feat = add_targets(df, build_features(df), C.TAU_REAL)
    feat["lightpath_id"] = feat["trajectory_id"] // 4
    tr, va, te = partition(feat, ids)
    # --- row-for-row check against the predecessor's saved test arrays -------
    Xp = np.load(pred / "X_test.npy"); yp = np.load(pred / "y_test.npy")
    tp = np.load(pred / "traj_test.npy")
    names = json.loads((pred / "feature_names.json").read_text())
    o = np.lexsort((np.arange(len(tp)), tp))           # stable within trajectory
    te_s = te.sort_values(["trajectory_id", "t"])
    same_tid = np.array_equal(tp[o], te_s["trajectory_id"].to_numpy())
    dy = float(np.abs(yp[o] - te_s["y"].to_numpy()).max())
    dx = float(np.abs(Xp[o, names.index("SNR_dB")] - te_s["snr_t"].to_numpy()).max())
    check = {"same_trajectory_rows": bool(same_tid), "max_abs_diff_y": dy,
             "max_abs_diff_current_osnr": dx, "n_test_rows": int(len(tp))}
    if not (same_tid and dy < 1e-6 and dx < 1e-4):
        raise RuntimeError(f"predecessor partition does not match this repo: {check}")
    print("[predsplit] row check passed", check, flush=True)
    # --- E1.1 random forest on the predecessor's partition -------------------
    Xtr, ytr = E.Xy(tr); Xte, yte = E.Xy(te)
    maes = []
    for s in C.TREE_SEEDS:
        rf = E.fit_rf(Xtr, ytr, s)
        maes.append(M.point_metrics(yte, rf.predict(Xte))["mae"])
        print(f"[predsplit] seed {s}: MAE {maes[-1]:.4f}", flush=True)
    mean, lo, hi = M.ci95(maes)
    save("predsplit", {
        "item": "E1.1 RF on the predecessor's original trajectory-level partition",
        "split_file": "splits/split_predecessor_original.json",
        "row_check_vs_predecessor_test_arrays": check,
        "seeds": C.TREE_SEEDS, "mae_per_seed": maes,
        "mae_mean": mean, "mae_ci": [lo, hi],
        "published_mae_predecessor": 73.23,
        "censored_frac_test": float(te["censored"].mean())},
        [42], "predecessor's saved trajectory-level partition; E1.1 RF, 10 seeds")


if __name__ == "__main__":
    main()
