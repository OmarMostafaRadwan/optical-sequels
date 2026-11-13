"""Revision R1, E-I follow-up — why [1]'s heuristic baselines score ~440 s.

Step (a): the predecessor's original baseline implementation exists outside
this repo, in `03_train_and_evaluate_real.py` of the predecessor project.
The three functions are copied below VERBATIM. At run time, if the original
file is present (`--pred-dir`), each function's source text is extracted
from it and asserted to be identical to the copy here, and the file's
sha256 is recorded.

They are run unchanged:
  1. on the predecessor's own saved test arrays (`real_data_features/`),
     where they must reproduce its `real_data_results/summary.csv`;
  2. on the old split and the lightpath-grouped split built by this repo.

Step (b): the alternative evaluation settings that could explain ~440 s.
  - baseline fallback cap: 300 (the functions' default, as [1] ran them)
    vs 900 (equal to the target cap tau);
  - target cap: 900 (the benchmark label) vs 300;
  - population: all samples / approaching-only (y < cap) / per-trajectory
    mean of the per-sample absolute errors;
  - split: predecessor saved test / old split / grouped split.

Reference rows on the grouped split use the same test rows: the RF point
prediction (R1 cache, split 42, model seed 0) and constant predictions
y = 900 and y = 300.

Output: results/r1_ei_baselines/result.json.
"""
from __future__ import annotations
import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_FILE = ROOT / "results" / "r1_ei_baselines" / "result.json"
DEFAULT_PRED_DIR = Path(r"C:/Main/NEW PAPER/after Q1 revision")
ORIG_FILE = "03_train_and_evaluate_real.py"
PUBLISHED = {"Simple Threshold": 441.7021484375,
             "Linear Extrapolation": 438.108154296875,
             "Moving Average": 436.8357849121094}   # [1] summary.csv
FEATURE_NAMES = ["SNR_dB"] + [f"SNR_Lag_{i}" for i in range(1, 11)]


# ---------------- VERBATIM copy of the predecessor's functions ---------------
def simple_threshold_predict(X, feature_names, cap=300.0, soft_alarm_dB=20.0):
    """
    Predict TTF via linear extrapolation from last 5 lag samples.
    Fallback to cap if not below threshold.
    """
    snr_idx = feature_names.index("SNR_dB")
    lag1 = feature_names.index("SNR_Lag_1")
    lag5 = feature_names.index("SNR_Lag_5")

    snr_now = X[:, snr_idx]
    # rate = (SNR_t - SNR_{t-5}) / 5   -- positive = improving, negative = worsening
    rate = (X[:, snr_idx] - X[:, lag5]) / 5.0
    # predict TTF only if currently below soft_alarm AND declining
    pred = np.full(len(X), cap, dtype=np.float32)
    mask = (snr_now < soft_alarm_dB) & (rate < -1e-4)
    pred[mask] = np.clip((snr_now[mask] - 15.0) / (-rate[mask]), 0, cap)
    return pred


def linear_extrap_predict(X, feature_names, cap=300.0):
    """Fit line to SNR_dB + 10 lags, extrapolate to SNR==15."""
    cols = ["SNR_dB"] + [f"SNR_Lag_{i}" for i in range(1, 11)]
    idx = [feature_names.index(c) for c in cols]
    y_hist = X[:, idx]                      # shape (N, 11), reversed time order
    # time axis: 0 for current, 1 for lag_1, ..., 10 for lag_10 (looking BACKWARD)
    # so forward time from the oldest point is t_rev = 10 - idx
    # Use least-squares on each row
    t = np.arange(y_hist.shape[1])[::-1]    # 10, 9, ..., 0 (most recent last)
    t_mean = t.mean()
    t_dev = t - t_mean
    denom = (t_dev ** 2).sum()
    y_mean = y_hist.mean(axis=1, keepdims=True)
    slope = ((y_hist - y_mean) * t_dev).sum(axis=1) / denom
    intercept = y_mean.squeeze() - slope * t_mean
    # current prediction == intercept + slope * t=10 (most recent)
    # crossing 15 dB:  15 = intercept + slope * t_cross  =>  t_cross = (15 - intercept) / slope
    # lead time = t_cross - 10
    pred = np.full(len(X), cap, dtype=np.float32)
    valid = slope < -1e-4
    t_cross = (15.0 - intercept[valid]) / slope[valid]
    lead = np.clip(t_cross - 10.0, 0, cap)
    pred[valid] = lead
    return pred


def moving_avg_predict(X, feature_names, cap=300.0, alpha=0.3):
    """EWMA rate over the lag window."""
    cols = ["SNR_dB"] + [f"SNR_Lag_{i}" for i in range(1, 11)]
    idx = [feature_names.index(c) for c in cols]
    y_hist = X[:, idx]   # newest to oldest: [SNR_t, SNR_{t-1}, ..., SNR_{t-10}]
    # compute differences (current - previous) from newest pair onward
    diffs = y_hist[:, :-1] - y_hist[:, 1:]   # shape (N, 10)
    # EWMA weights, most recent first
    weights = alpha * (1 - alpha) ** np.arange(diffs.shape[1])
    weights /= weights.sum()
    rate = (diffs * weights).sum(axis=1)     # average dSNR per step
    snr_now = X[:, feature_names.index("SNR_dB")]
    pred = np.full(len(X), cap, dtype=np.float32)
    mask = rate < -1e-4
    pred[mask] = np.clip((snr_now[mask] - 15.0) / (-rate[mask]), 0, cap)
    return pred
# ----------------------------------------------------------------------------

FUNCS = {"Simple Threshold": simple_threshold_predict,
         "Linear Extrapolation": linear_extrap_predict,
         "Moving Average": moving_avg_predict}


def verify_verbatim(path: Path) -> dict:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    orig = {n.name: ast.get_source_segment(src, n) for n in tree.body
            if isinstance(n, ast.FunctionDef)}
    here_src = Path(__file__).read_text(encoding="utf-8")
    here = {n.name: ast.get_source_segment(here_src, n)
            for n in ast.parse(here_src).body if isinstance(n, ast.FunctionDef)}
    out = {}
    for f in FUNCS.values():
        same = orig.get(f.__name__) == here[f.__name__]
        if not same:
            raise RuntimeError(f"{f.__name__} differs from the predecessor's code")
        out[f.__name__] = "identical source text"
    out["sha256_" + path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def mae_table(X, y, traj, base_caps=(300.0, 900.0), target_caps=(900.0, 300.0),
              extra=None):
    """MAE over the settings grid. `extra` = {name: prediction} rows that do
    not depend on the baseline cap (RF, constants)."""
    out = {}
    for tc in target_caps:
        yt = np.minimum(y, tc)
        appr = yt < tc
        preds = {}
        for bc in base_caps:
            for n, f in FUNCS.items():
                preds[f"{n} (fallback cap {int(bc)})"] = f(X, FEATURE_NAMES, cap=bc)
        for n, p in (extra or {}).items():
            preds[n] = p
        preds["constant 900"] = np.full(len(y), 900.0)
        preds["constant 300"] = np.full(len(y), 300.0)
        rows = {}
        for n, p in preds.items():
            e = np.abs(np.asarray(p, float) - yt)
            _, inv = np.unique(traj, return_inverse=True)
            per_traj = np.bincount(inv, e) / np.bincount(inv)
            rows[n] = {"mae_all": float(e.mean()),
                       "mae_approaching": float(e[appr].mean()) if appr.any() else None,
                       "mae_per_trajectory": float(per_traj.mean())}
        out[f"target_cap_{int(tc)}"] = {"n_samples": int(len(y)),
                                        "frac_censored": float((~appr).mean()),
                                        "rows": rows}
    return out


def x_from_osnr(osnr_by_tid, tids, ts):
    """Predecessor feature layout: SNR_dB = OSNR at t, SNR_Lag_k = OSNR at t-k."""
    X = np.empty((len(tids), 11), np.float32)
    for k in range(11):
        X[:, k] = [osnr_by_tid[int(a)][int(b) - k] for a, b in zip(tids, ts)]
    return X


def main():
    pred_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PRED_DIR
    from ._r1_analyses import save, CACHE
    res = {"item": "E-I follow-up: origin of [1]'s ~440 s heuristic MAEs",
           "published_summary_csv": PUBLISHED}

    # (a) original code, unchanged, on the predecessor's own saved test arrays.
    # These artifacts are not part of this repository; without them the
    # vendored verbatim functions still produce the old/grouped-split rows.
    fdir = pred_dir / "real_data_features"
    if not (pred_dir / ORIG_FILE).exists():
        prev = RES_FILE.read_text() if RES_FILE.exists() else None
        if prev:   # keep the recorded step-(a) results instead of dropping them
            old = json.loads(prev)
            for k in ("verbatim_check", "predecessor_ttf_cap_txt",
                      "step_a_original_code_on_predecessor_test",
                      "step_b_predecessor_saved_test"):
                if k in old:
                    res[k] = old[k]
        res["predecessor_artifacts_available_this_run"] = False
    else:
        res["predecessor_artifacts_available_this_run"] = True
        res["verbatim_check"] = verify_verbatim(pred_dir / ORIG_FILE)
        names = json.loads((fdir / "feature_names.json").read_text())
        Xp = np.load(fdir / "X_test.npy"); yp = np.load(fdir / "y_test.npy")
        trp = np.load(fdir / "traj_test.npy")
        res["predecessor_ttf_cap_txt"] = float((fdir / "ttf_cap.txt").read_text())
        rep = {}
        for n, f in FUNCS.items():
            m = float(np.mean(np.abs(yp - f(Xp, names))))  # exactly as [1]: default cap
            rep[n] = {"mae": m, "published": PUBLISHED[n],
                      "reproduced": abs(m - PUBLISHED[n]) < 1e-3}
        if not all(r["reproduced"] for r in rep.values()):
            raise RuntimeError(f"original code does not reproduce summary.csv: {rep}")
        res["step_a_original_code_on_predecessor_test"] = rep
        Xp11 = Xp[:, [names.index(c) for c in FEATURE_NAMES]]
        res["step_b_predecessor_saved_test"] = mae_table(Xp11, yp.astype(float), trp)

    # same settings on this repo's old split and grouped split (seed 42)
    from common.data_loader import load as load_raw
    df, is_real = load_raw(prefer_real=True)
    assert is_real
    osnr = {int(t): g.sort_values("t")["osnr"].to_numpy()
            for t, g in df.groupby("trajectory_id")}
    from . import experiments as E
    env = E.prepare(oldsplit=True)
    te = env["test"]
    Xo = x_from_osnr(osnr, te["trajectory_id"].to_numpy(), te["t"].to_numpy())
    res["step_b_old_split"] = mae_table(Xo, te["y"].to_numpy(float),
                                        te["trajectory_id"].to_numpy())
    P = np.load(CACHE / "split42_m0.npz")
    Xg = x_from_osnr(osnr, P["test_tid"], P["test_t"])
    res["grouped_split_seed42"] = mae_table(
        Xg, P["test_y"].astype(float), P["test_tid"],
        extra={"RF point prediction (model seed 0)": P["test_rf"]})

    # which setting lands within +-1% of the published values
    hits = []
    for scope in ("step_b_predecessor_saved_test", "step_b_old_split"):
        for tc, blk in res.get(scope, {}).items():
            for row, v in blk["rows"].items():
                for metric, val in v.items():
                    for n, pub in PUBLISHED.items():
                        if row.startswith(n) and val is not None \
                                and abs(val / pub - 1) <= 0.01:
                            hits.append({"scope": scope, "target": tc, "row": row,
                                         "metric": metric, "mae": val,
                                         "published": pub})
    res["settings_reproducing_published_within_1pct"] = hits
    save("ei_baselines", res, [42],
         "training-free; [1]'s original baseline functions (verbatim) on "
         "[1]'s saved test arrays, this repo's old split and grouped split")


if __name__ == "__main__":
    main()
