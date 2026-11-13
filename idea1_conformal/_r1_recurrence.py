"""Revision R1 — the benchmark's lightpath-recurrence diagnostics as a JSON.

The submitted manuscript quoted these numbers from the concern-3 diagnostic
(HANDOFF_STATE.md, 2026-07-12) without a result file. This module recomputes
them from the raw benchmark and writes results/r1_recurrence/result.json,
so every recurrence number in the revised paper has a JSON source.

Definitions (fixed here, matching HANDOFF_STATE.md's description):
  * quadruple k = trajectories 4k..4k+3 (one per class, data_loader order);
  * baseline OSNR of a trajectory = mean OSNR over t < 10;
  * within-trajectory early noise = mean over trajectories of the SD of OSNR
    over t < 10;
  * between-trajectory spread = SD of the baselines over all trajectories;
  * exposure under the trajectory-level split (splits/split_seed42.json):
    fraction of test trajectories with >= 1 sibling (same quadruple) in train;
  * stable validation units: trajectories (trajectory-level split) and
    lightpaths (grouped split) whose OSNR never falls below 15 dB, counted as
    the actuation-risk units (one per lightpath with >= 1 stable sibling).
"""
from __future__ import annotations
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import config as C
from ._r1_analyses import save, ROOT


def main():
    from common.data_loader import load as load_raw
    df, is_real = load_raw(prefer_real=True)
    assert is_real
    g = df.sort_values(["trajectory_id", "t"]).groupby("trajectory_id")
    length = g["lp_length_km"].first()
    cls = g["class"].first()
    early = df[df["t"] < 10].groupby("trajectory_id")["osnr"]
    base, noise = early.mean(), early.std(ddof=1)
    minosnr = g["osnr"].min()
    tid = length.index.to_numpy()
    quad = tid // 4
    L = length.to_numpy()
    Lq = L.reshape(-1, 4)
    out = {"n_trajectories": int(len(tid)), "n_quadruples": int(len(Lq)),
           "quadruple_classes_distinct": int(sum(len(set(c)) == 4 for c in
                                                cls.to_numpy().reshape(-1, 4))),
           "quadruple_length_max_abs_diff_km": float(np.abs(Lq - Lq[:, :1]).max()),
           "quadruples_with_identical_length": int((Lq == Lq[:, :1]).all(1).sum()),
           "n_unique_lengths": int(len(np.unique(Lq[:, 0]))),
           "length_min_km": float(L.min()), "length_max_km": float(L.max())}
    rho = {c: float(stats.spearmanr(L[cls.to_numpy() == c], base.to_numpy()[cls.to_numpy() == c])[0])
           for c in C.CLASSES}
    out["spearman_length_baseline_by_class"] = rho
    r = stats.pearsonr(L, base.to_numpy())[0]
    out["pearson_r2_length_baseline_pooled"] = float(r ** 2)
    out["within_trajectory_early_noise_db"] = float(noise.mean())
    out["between_trajectory_baseline_sd_db"] = float(base.std(ddof=1))
    out["between_over_within_ratio"] = float(base.std(ddof=1) / noise.mean())
    b4 = base.to_numpy().reshape(-1, 4)
    ci = {c: i for i, c in enumerate(cls.to_numpy()[:4])}
    nf = b4[:, ci["no_failure"]]
    out["sibling_baseline_diff_db"] = {
        "ecl_minus_no_failure_mean_abs": float(np.abs(b4[:, ci["ecl"]] - nf).mean()),
        "edfa_minus_no_failure_mean_abs": float(np.abs(b4[:, ci["edfa"]] - nf).mean()),
        "nli_minus_no_failure_mean": float((b4[:, ci["nli"]] - nf).mean())}
    # exposure under the trajectory-level split of [1] (comparability bridge)
    old = json.loads((ROOT / "splits" / "split_seed42.json").read_text())
    key = {k.lower(): k for k in old}
    tr = set(int(x) for x in old[key.get("train", "train")])
    te = [int(x) for x in old[key.get("test", "test")]]
    va = [int(x) for x in old[key.get("val", "val")]]
    sib = [any((t // 4) * 4 + j in tr for j in range(4) if (t // 4) * 4 + j != t) for t in te]
    out["trajectory_split_frac_test_with_sibling_in_train"] = float(np.mean(sib))
    stable = (minosnr >= C.HARD_THRESHOLD_DB)
    out["trajectory_split_stable_val_trajectories"] = int(stable.loc[va].sum())
    grp = json.loads((ROOT / "splits" / "split_grouped_seed42.json").read_text())
    gk = {k.lower(): k for k in grp}
    gva = [int(x) for x in grp[gk.get("val", "val")]]
    lp_stable = {t // 4 for t in gva if stable.loc[t]}
    out["grouped_split_val_lightpaths_with_stable_sibling"] = len(lp_stable)
    out["grouped_split_val_lightpaths"] = len({t // 4 for t in gva})
    save("recurrence", out, [42], "raw benchmark; trajectory-level split "
         "splits/split_seed42.json (bridge) and grouped split "
         "splits/split_grouped_seed42.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
