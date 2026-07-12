"""Load the Ghosh–Adhya (2025) Mendeley benchmark (DOI 10.17632/y3pspy7j83.1).

Raw layout (verified by inspection, 2026-07-11): two whitespace-delimited
.txt files in `data/mendeley/`, each a comment line + a quoted header line,
then data rows with columns in this order:

    "Time stamp" "LP length (km)" "Laser current (mA)" "LP power (dBm)"
    "OSNR (dB)" "BER (dB)" "Failure type"

`Failure type` in {0,1,2,3} maps to {no_failure, ecl, edfa, nli} per the
file's own `failure_description` comment (line 1) — confirmed against the
predecessor's Table I per-class mean-ΔOSNR / 15 dB-crossing-rate stats (see
HANDOFF_STATE.md for the verification numbers).

Trajectories are not id-tagged in the raw file: each is a fixed-length block
of T consecutive rows (the "Time stamp" column cycles 1..T), so
`trajectory_id = row_index // T`. `BER (dB)` is log-domain
(10*log10(raw_ber)); canonical `ber` is the linear tiny-positive-float form.

Two files, two roles (CLAUDE.md rule 2, plan §2.2 freezes τ=900 as the real
benchmark cap):
  - `train_900.txt` (τ=900, 756×4=3024 trajectories) — the ONLY file
    `load_real()` reads. This is what E1.1 must reproduce for comparability.
  - `test_300.txt` (τ=300) — a separate holdout, exposed only via
    `load_holdout_300()`. Nothing in this repo consumes it yet; keep it aside.
"""
from __future__ import annotations
import argparse, hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
from .config import CLASSES, TAU_REAL

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "mendeley"
TRAIN_FILE = DATA_DIR / "Lightpath_756_label_4_QoT_dataset_train_900.txt"
HOLDOUT_FILE = DATA_DIR / "Lightpath_756_label_4_QoT_dataset_test_300.txt"

RAW_COLUMNS = ["time_stamp", "lp_length_km", "laser_current", "rx_power", "osnr", "ber_db", "failure_type"]
RAW_DTYPES = {
    "time_stamp": np.int32, "lp_length_km": np.float32, "laser_current": np.float64,
    "rx_power": np.float64, "osnr": np.float64, "ber_db": np.float64, "failure_type": np.int8,
}
CLASS_MAP = {0: "no_failure", 1: "ecl", 2: "edfa", 3: "nli"}


def _read_raw(path: Path, T: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Mendeley dataset "
            "(DOI 10.17632/y3pspy7j83.1) and unpack it into data/mendeley/."
        )
    df = pd.read_csv(path, sep=r"\s+", skiprows=2, header=None,
                      names=RAW_COLUMNS, dtype=RAW_DTYPES)
    n = len(df)
    if n % T != 0:
        raise ValueError(
            f"{path.name}: {n} rows not divisible by T={T}; the fixed-block "
            "trajectory-framing assumption (row_index // T) is broken."
        )
    df["trajectory_id"] = np.arange(n) // T
    df["t"] = df["time_stamp"] - 1
    df["ber"] = 10.0 ** (df["ber_db"] / 10.0)
    df["class"] = df["failure_type"].map(CLASS_MAP)
    bad = set(df["class"].unique()) - set(CLASSES)
    if bad:
        raise ValueError(f"Unmapped failure_type values: {bad}.")
    return (df[["trajectory_id", "class", "t", "osnr", "laser_current", "rx_power", "ber", "lp_length_km"]]
            .sort_values(["trajectory_id", "t"]).reset_index(drop=True))


def load_real() -> pd.DataFrame:
    """τ=900 real benchmark — the ONLY file used for Idea 1 (plan §2.2)."""
    return _read_raw(TRAIN_FILE, TAU_REAL)


def load_holdout_300() -> pd.DataFrame:
    """τ=300 holdout file. Kept aside — do not wire into Idea 1 experiments."""
    return _read_raw(HOLDOUT_FILE, 300)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(prefer_real: bool = True, **synth_kw) -> tuple[pd.DataFrame, bool]:
    """Return (df, is_real). Falls back to synthetic with a loud warning."""
    if prefer_real:
        try:
            return load_real(), True
        except FileNotFoundError as e:
            print(f"[data_loader] {e}\n[data_loader] FALLING BACK TO SYNTHETIC "
                  "— smoke test only, never paper numbers.", file=sys.stderr)
    from .synthetic import generate
    return generate(**synth_kw), False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        df = load_real()
        n_traj = df["trajectory_id"].nunique()
        print("=== trajectory counts (train_900.txt) ===")
        print(df.groupby("class")["trajectory_id"].nunique().reindex(CLASSES))
        print(f"total trajectories: {n_traj}, rows: {len(df)}, "
              f"samples/trajectory: {len(df) // n_traj}")

        print("\n=== Table-I-style verification (mean delta-OSNR, 15 dB-crossing rate) ===")
        first = df.groupby("trajectory_id")["osnr"].first()
        last = df.groupby("trajectory_id")["osnr"].last()
        tmin = df.groupby("trajectory_id")["osnr"].min()
        cls_by_traj = df.groupby("trajectory_id")["class"].first()
        for cls in CLASSES:
            sel = cls_by_traj == cls
            delta = last[sel] - first[sel]
            crossed = tmin[sel] < 15.0
            print(f"{cls:12s} mean_delta_osnr={delta.mean():+.2f} dB  "
                  f"15dB_crossing_rate={crossed.mean() * 100:.1f}%")

        print("\n=== file hashes ===")
        for f in (TRAIN_FILE, HOLDOUT_FILE):
            print(f.name, sha256(f)[:16])
