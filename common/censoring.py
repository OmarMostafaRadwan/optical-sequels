"""Censored time-to-failure target (predecessor Eq. 1):

    y_t = clip(min(t_fail - t, τ), 0, τ),   t_fail = first timestep with OSNR < 15 dB.

Trajectories that never cross the hard threshold are censored at τ. Post-failure
samples (t > t_fail) are KEPT with y clipped to 0 — NOT dropped. Confirmed
(2026-07-11) against the predecessor's reported sample counts (1968x890≈1.75M
train, 604x890≈538k test), which only hold if every post-warm-up timestep is
kept; dropping post-failure rows had inflated censored_frac_test to 0.79 vs the
predecessor's 0.64 and biased the point-regressor's approaching-class MAE high
(see HANDOFF_STATE.md, E1.1 gate).

Also emits per-sample `censored` flag and per-trajectory `t_fail` (NaN if none),
both required by the conformal censoring treatments (plan §3.3).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import HARD_THRESHOLD_DB


def add_targets(df_long: pd.DataFrame, feat: pd.DataFrame, tau: int) -> pd.DataFrame:
    t_fail = {}
    for tid, g in df_long.groupby("trajectory_id"):
        below = g.loc[g["osnr"] < HARD_THRESHOLD_DB, "t"]
        t_fail[tid] = int(below.iloc[0]) if len(below) else np.nan

    feat = feat.copy()
    tf = feat["trajectory_id"].map(t_fail)
    raw = tf - feat["t"]
    y = np.minimum(raw.fillna(np.inf), tau)
    feat["t_fail"] = tf
    feat["y"] = y.clip(lower=0)
    feat["censored"] = (feat["y"] >= tau)
    return feat.reset_index(drop=True)
