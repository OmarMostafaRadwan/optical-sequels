"""15-dimensional physics-inspired feature pipeline (predecessor §III-D).

Faithful re-implementation from the published spec:
  10 lags [SNR_{t-1}..SNR_{t-10}], current SNR_t, velocity v_t, acceleration a_t,
  rolling std σ^(5)_t, rolling mean μ^(5)_t  (windows over most recent 5 lags).

NOTE (CLAUDE.md rule 4): if Omar provides the predecessor repo's original
features module, diff and prefer the original.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import N_LAGS, ROLL_WIN

FEATURE_NAMES = (
    [f"snr_lag_{k}" for k in range(1, N_LAGS + 1)]
    + ["snr_t", "velocity", "acceleration", "rolling_std5", "rolling_mean5"]
)


def _one_traj(osnr: np.ndarray) -> np.ndarray:
    T = len(osnr)
    lo = N_LAGS  # first usable timestep (needs 10 lags + accel needs t-2)
    X = np.empty((T - lo, len(FEATURE_NAMES)))
    for i, t in enumerate(range(lo, T)):
        lags = osnr[t - N_LAGS:t][::-1]                # SNR_{t-1}..SNR_{t-10}
        v = osnr[t] - osnr[t - 1]
        v_prev = osnr[t - 1] - osnr[t - 2]
        recent5 = osnr[t - ROLL_WIN:t]
        X[i] = np.concatenate([
            lags, [osnr[t], v, v - v_prev, recent5.std(ddof=0), recent5.mean()]
        ])
    return X


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Long-format frame -> per-timestep feature frame with metadata columns
    (trajectory_id, class, t) preserved for splitting/censoring/actuation."""
    out = []
    for tid, g in df.groupby("trajectory_id", sort=True):
        osnr = g["osnr"].to_numpy()
        X = _one_traj(osnr)
        meta = g.iloc[N_LAGS:][["trajectory_id", "class", "t"]].reset_index(drop=True)
        out.append(pd.concat([meta, pd.DataFrame(X, columns=FEATURE_NAMES)], axis=1))
    return pd.concat(out, ignore_index=True)
