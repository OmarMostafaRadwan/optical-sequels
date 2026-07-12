"""Structure-identical synthetic stand-in for the Ghosh–Adhya benchmark.

Purpose: smoke-testing the full pipeline when data/mendeley/ is absent
(e.g., offline environments). Mimics the schema and the class-level OSNR
phenomenology reported in the predecessor's Table I:

  - no_failure : flat OSNR ~19 dB + noise           (≈0.5% reach 15 dB)
  - ecl        : OSNR flat (AGC-compensated), laser current drifts +2 mA
  - edfa       : gradual decline, mean ΔOSNR ≈ -4 dB, ~52% reach 15 dB
  - nli        : accelerating decline, ΔOSNR ≈ -5 dB, ~82% reach 15 dB

NEVER report results from this generator as paper numbers (CLAUDE.md rule 5).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import CLASSES


def _traj_osnr(cls: str, T: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(T, dtype=float)
    noise = rng.normal(0, 0.12, T)
    base = 19.0 + rng.normal(0, 0.4)
    if cls in ("no_failure", "ecl"):
        return base + noise
    if cls == "edfa":
        # exponential pump-aging decline, heterogeneous rate (some marginal ~3 dB,
        # some full collapse) -> wide per-class variance like the real benchmark
        depth = rng.uniform(2.5, 9.0)
        rate = rng.uniform(1.2, 3.5) / T
        onset = rng.integers(0, T // 3)
        d = np.zeros(T)
        d[onset:] = depth * (1 - np.exp(-rate * (t[onset:] - onset) * 3))
        return base - d + noise
    if cls == "nli":
        # accelerating (quadratic-ish) drift
        depth = rng.uniform(4.0, 8.0)
        onset = rng.integers(0, T // 4)
        d = np.zeros(T)
        span = T - onset
        d[onset:] = depth * ((t[onset:] - onset) / span) ** rng.uniform(1.6, 2.4)
        return base - d + noise
    raise ValueError(cls)


def generate(n_per_class: int = 100, T: int = 300, seed: int = 0) -> pd.DataFrame:
    """Return long-format frame: trajectory_id, class, t, osnr, laser_current,
    rx_power, ber — mirroring the real benchmark's per-record fields."""
    rng = np.random.default_rng(seed)
    rows = []
    tid = 0
    for cls in CLASSES:
        for _ in range(n_per_class):
            osnr = _traj_osnr(cls, T, rng)
            cur = 40.0 + rng.normal(0, 0.05, T)
            if cls == "ecl":
                onset = rng.integers(0, T // 2)
                cur[onset:] += 2.0 * (1 - np.exp(-(np.arange(T - onset)) / (T / 4)))
            rxp = -20.0 + 0.3 * (osnr - 19.0) + rng.normal(0, 0.05, T)
            ber = 10 ** (-(osnr - 8.0) / 2.5) * (1 + rng.normal(0, 0.05, T))
            df = pd.DataFrame({
                "trajectory_id": tid, "class": cls, "t": np.arange(T),
                "osnr": osnr, "laser_current": cur, "rx_power": rxp, "ber": ber,
            })
            rows.append(df)
            tid += 1
    return pd.concat(rows, ignore_index=True)
