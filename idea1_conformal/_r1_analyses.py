"""Revision R1, step 2 — analyses E-A … E-J from the per-split caches.

Every function reads `results/r1_cache/` (built by `_r1_cache.py`, which
asserts each refit reproduces the frozen E1.15 rows) and writes
`results/r1_<item>/result.json`, stamped with split, protocol, seeds and
git_commit. Nothing here fits a model except the training-free heuristic
baselines of E-I. Seed-42 reproduction of the frozen numbers is asserted
(raise, never warn) wherever an analysis re-derives a frozen quantity.

Usage:  python -m idea1_conformal._r1_analyses <item> [<item> ...]
        items: ea eb ec ed ee ef eg ei all

PRESPECIFIED CHOICES (written before any R1 result was inspected):
  * T2 lower prediction bound: c0 in {60, 120, 300} s, primary c0 = 120 s,
    level alpha = 0.10, one trajectory per calibration lightpath, score =
    max over the trajectory's window samples (t <= tau - c0).
  * E-C selection rule: minimise the half-1 validation miss rate over
    certifiable cells; ties -> smaller alpha_risk, then smaller q. Halves:
    validation lightpaths shuffled with default_rng(1000 + split_seed),
    half 1 = first floor(n/2).
  * E-D tuned-uncertified threshold: largest lambda on the 5-s grid whose
    validation lightpath FMR (k/n) <= target, ascending walk stopped at the
    first violation (same walk as LTT/CRC).
  * E-E dependence-aware interval: Nadeau & Bengio (2003) corrected
    resampled-t, variance factor (1/J + n_test/n_train) with n_test = 151
    test lightpaths and n_train = 605 train+validation lightpaths.
  * Bootstrap: lightpath-clustered, B = 2000, seed 20260712 (as E1.12).
"""
from __future__ import annotations
import json
import sys
from math import ceil
from pathlib import Path

import numpy as np
from scipy import stats

from common import config as C
from ._r1_cache import CACHE, git_commit, routed_A, LPB_C0S, CLASS_CODE

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TAU = float(C.TAU_REAL)
ALPHA = C.DEFAULT_ALPHA
BUDGET = C.PREDECESSOR["iac_budget_s"]
GRID = np.arange(5, C.TAU_REAL, 5, dtype=float)          # 179 values
SPLITS = list(range(42, 67))
GATE_QS = (0.25, 0.50, 0.75)
ARS = (0.01, 0.05, 0.10)
B_BOOT = 2000
BOOT_SEED = 20260712
LPB_C0_PRIMARY = 120
T_LEN = 890


# ============================ loading =======================================
class Part:
    """One partition (val or test) of one cached split, rows sorted by
    (trajectory, t) and reshaped to (n_traj, 890)."""

    def __init__(self, z, pre):
        tid = z[f"{pre}_tid"]; t = z[f"{pre}_t"]
        o = np.lexsort((t, tid))
        self.n = len(tid) // T_LEN
        assert self.n * T_LEN == len(tid)
        self.cols = {}
        for k in z.files:
            if k.startswith(pre + "_"):
                a = z[k][o]
                name = k[len(pre) + 1:]
                if a.ndim == 1:
                    self.cols[name] = a.reshape(self.n, T_LEN)
                else:
                    self.cols[name] = a.reshape(self.n, T_LEN, -1)
        assert np.all(np.diff(self.cols["t"], axis=1) == 1), "t not contiguous"
        self.tid = self.cols["tid"][:, 0].astype(int)
        self.lp = self.cols["lp"][:, 0].astype(int)
        self.cls = self.cols["cls"][:, 0].astype(int)
        self.tf = self.cols["t_fail"][:, 0].astype(float)
        self.fail = ~np.isnan(self.tf)
        self.t = self.cols["t"].astype(float)
        self.y = self.cols["y"].astype(float)
        _, self.lp_idx = np.unique(self.lp, return_inverse=True)
        self.n_lp = int(self.lp_idx.max() + 1)

    def __getitem__(self, k):
        return self.cols[k]

    def subset(self, mask):
        """Trajectory subset (copy) — used for V1/V2 and E-C halves."""
        new = object.__new__(Part)
        new.n = int(mask.sum())
        new.cols = {k: v[mask] for k, v in self.cols.items()}
        for a in ("tid", "lp", "cls", "tf", "fail", "t", "y"):
            setattr(new, a, getattr(self, a)[mask])
        _, new.lp_idx = np.unique(new.lp, return_inverse=True)
        new.n_lp = int(new.lp_idx.max() + 1)
        return new


def load(split, ms=0):
    z = np.load(CACHE / f"split{split}_m{ms}.npz")
    meta = json.loads((CACHE / f"split{split}_m{ms}.json").read_text())
    return {"val": Part(z, "val"), "test": Part(z, "test"),
            "a_qhat": float(z["a_qhat"]),
            "stage1_val_err": float(z["stage1_val_err"]), "meta": meta}


def scores(P):
    """Gate/decision scores on a partition, all clipped to [0, tau]."""
    rl, rh, rm = routed_A({k: P[k].ravel() for k in ("p_cens", "a_lo",
                                                    "a_hi", "a_mid")},
                          0.0, TAU)
    out = {"q25": np.clip(P["g25"], 0, TAU), "q50": np.clip(P["a_mid"], 0, TAU),
           "q75": np.clip(P["g75"], 0, TAU),
           "routed_mid": rm.reshape(P.n, T_LEN)}
    if "rf" in P.cols:
        out["rf"] = np.clip(P["rf"], 0, TAU)
    return out


QKEY = {0.25: "q25", 0.50: "q50", 0.75: "q75"}


# ============================ alarm engine ==================================
def alarm_times(P, s, lams):
    """Alarm time per (trajectory, lambda): first t at which s < lambda for
    PERSISTENCE (=3) consecutive polls — identical to censored.simulate_alarms
    (alarm = the third poll). inf = never."""
    s = np.asarray(s, float)
    m = np.maximum(np.maximum(s[:, 2:], s[:, 1:-1]), s[:, :-2])  # window max
    pm = np.minimum.accumulate(m, axis=1)                         # non-incr.
    lams = np.atleast_1d(np.asarray(lams, float))
    idx = (pm[:, :, None] >= lams[None, None, :]).sum(1)          # n x L
    tt = P.t[:, 2:]
    out = np.full(idx.shape, np.inf)
    ok = idx < pm.shape[1]
    rows = np.nonzero(ok)
    out[rows] = tt[rows[0], idx[rows]]
    return out


def actuation(P, A):
    """Operating characteristics per lambda column of alarm matrix A."""
    tf = P.tf[:, None]
    fail = P.fail
    caught = (A < tf) & fail[:, None]
    nf = max(fail.sum(), 1)
    miss = 1.0 - caught.sum(0) / nf
    lead = np.where(caught, tf - A, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        lead_mean = np.nanmean(lead, 0)
        frac = np.nansum(lead > BUDGET, 0) / np.maximum(caught.sum(0), 1)
    fm_traj = np.isfinite(A) & ~fail[:, None]
    k_lp = np.zeros((P.n_lp, A.shape[1]), bool)
    np.logical_or.at(k_lp, P.lp_idx, fm_traj)
    k = k_lp.sum(0)
    # catchable = failing trajectory whose crossing comes after the earliest
    # possible alarm (first predictable t = 10, persistence 3 -> alarm t >= 12,
    # caught needs alarm < t_fail); earlier crossings are a structural floor
    catchable = fail & (P.tf > 12)
    miss_c = 1.0 - (caught & catchable[:, None]).sum(0) / max(catchable.sum(), 1)
    return {"miss_rate": miss, "miss_rate_catchable": miss_c,
            "n_failing": int(fail.sum()), "n_catchable": int(catchable.sum()),
            "n_caught": caught.sum(0), "lead_mean": lead_mean,
            "frac_lead_gt_budget": np.where(caught.sum(0) > 0, frac, np.nan),
            "k_lp": k, "n_lp": P.n_lp, "fmr_lp": k / P.n_lp,
            "fmr_traj": fm_traj.sum(0) / max((~fail).sum(), 1)}


def walk(k, n, rule, alpha, delta=0.05):
    """Ascending fixed-sequence walk over GRID, stop at first violation.
    Returns grid index of the pick or None."""
    pick = None
    for i, ki in enumerate(k):
        if rule == "ltt":
            ok = (stats.beta.ppf(1 - delta, ki + 1, n - ki) if ki < n else 1.0) <= alpha
        elif rule == "crc":
            ok = (ki + 1) / (n + 1) <= alpha
        elif rule == "tuned":
            ok = ki / n <= alpha
        else:
            raise ValueError(rule)
        if not ok:
            break
        pick = i
    return pick


def at(m, i):
    return {kk: (float(v[i]) if np.ndim(v) else v) for kk, v in m.items()}


NEVER = {"miss_rate": 1.0, "miss_rate_catchable": 1.0, "n_caught": 0, "lead_mean": float("nan"),
         "frac_lead_gt_budget": float("nan"), "fmr_lp": 0.0, "fmr_traj": 0.0}


# ============================ statistics ====================================
def pcts(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    p5, q1, p50, q3, p95 = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(len(v)), "median": float(p50), "iqr": [float(q1), float(q3)],
            "p5_p95": [float(p5), float(p95)], "mean": float(v.mean()),
            "min": float(v.min()), "max": float(v.max())}


def resplit_mean_interval(v, n_test=151, n_train=605):
    """Mean over J repeated resplits with (a) the naive t-interval (treats
    resplits as independent — overstates precision) and (b) the Nadeau-Bengio
    corrected resampled-t interval (variance x (1/J + n_test/n_train))."""
    v = np.asarray(v, float); J = len(v)
    m, sd = v.mean(), v.std(ddof=1)
    t = stats.t.ppf(0.975, J - 1)
    naive = t * sd / np.sqrt(J)
    nb = t * sd * np.sqrt(1 / J + n_test / n_train)
    return {"J": J, "mean": float(m), "sd": float(sd),
            "naive_t_interval": [float(m - naive), float(m + naive)],
            "nadeau_bengio_interval": [float(m - nb), float(m + nb)],
            "label": "variability over repeated resplits of one fixed pool "
                     "of 756 lightpaths; NOT sampling uncertainty across "
                     "independently collected networks"}


def cluster_boot(num_by_lp, den_by_lp, B=B_BOOT, seed=BOOT_SEED):
    """Percentile CI of sum(num)/sum(den) resampling lightpaths."""
    num_by_lp = np.asarray(num_by_lp, float); den_by_lp = np.asarray(den_by_lp, float)
    rng = np.random.default_rng(seed)
    L = len(num_by_lp)
    idx = rng.integers(0, L, size=(B, L))
    num = num_by_lp[idx].sum(1); den = den_by_lp[idx].sum(1)
    r = num[den > 0] / den[den > 0]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def save(item, payload, splits, protocol):
    payload.update({"split": "lightpath-grouped (make_split_grouped), seeds "
                             + (f"{splits[0]}-{splits[-1]}" if len(splits) > 1
                                else str(splits[0])),
                    "split_seeds": list(splits), "model_seed": 0,
                    "protocol": protocol, "git_commit": git_commit(),
                    "data": "REAL"})
    d = RES / f"r1_{item}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps(payload, indent=1, default=_js))
    print(f"[r1] wrote results/r1_{item}/result.json")


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def frozen(name):
    return json.loads((RES / name / "result.json").read_text())


def available_splits():
    return [s for s in SPLITS if (CACHE / f"split{s}_m0.npz").exists()]


# ============================ E-A ===========================================
def conformal_q(s, alpha=ALPHA):
    s = np.sort(np.asarray(s, float)); n = len(s)
    k = ceil((n + 1) * (1 - alpha))
    return (float("inf") if k > n or n == 0 else float(s[k - 1])), k, n


def cal_mask(P, seed=42):
    """Trajectory mask = conformal.one_per_lightpath_mask on this partition."""
    rng = np.random.default_rng(seed)
    order = np.argsort(P.tid)
    tids, lps = P.tid[order], P.lp[order]
    keep = []
    for g in np.unique(lps):
        cand = tids[lps == g]
        keep.append(cand[rng.integers(len(cand))])
    return np.isin(P.tid, keep)


def interval_methods(D):
    """Test intervals and coverage events for every E-A method on one split.
    Returns {method: dict(lo, hi, cov, window)} with per-sample arrays
    (n_traj x 890); `cov` is the method's own coverage event."""
    V, T = D["val"], D["test"]
    cm = cal_mask(V)
    tau = TAU
    out = {}
    yv, yt = V.y, T.y
    cen_v = yv >= tau; cen_t = yt >= tau

    def traj_max(s, mask_traj, mask_samples=None):
        s = np.where(mask_samples, s, -np.inf) if mask_samples is not None else s
        return s[mask_traj].max(1)

    # --- E1.4 CQR (all-sample heads) ---------------------------------------
    s = np.maximum(V["f_lo"] - yv, yv - V["f_hi"])
    q, _, _ = conformal_q(traj_max(s, cm))
    lo, hi = np.clip(T["f_lo"] - q, 0, tau), np.clip(T["f_hi"] + q, 0, tau)
    out["cqr_e1.4"] = dict(lo=lo, hi=hi, cov=(yt >= lo) & (yt <= hi), qhat=q,
                           event="T1 label in interval")
    # --- Treatment A (as submitted) ----------------------------------------
    rl, rh, _ = routed_A({k: T[k].ravel() for k in ("p_cens", "a_lo", "a_hi",
                                                   "a_mid")}, D["a_qhat"], tau)
    lo, hi = rl.reshape(T.n, T_LEN), rh.reshape(T.n, T_LEN)
    out["treatment_A"] = dict(lo=lo, hi=hi, cov=(yt >= lo) & (yt <= hi),
                              qhat=D["a_qhat"], event="T1 label in interval")
    # --- A*: full routed rule calibrated conformally ------------------------
    def route(P):
        p = P["p_cens"]
        return np.where(p >= 0.90, 1, np.where(p <= 0.10, 2, 3))
    rv = route(V)
    s = np.where(rv == 1, tau - yv,
                 np.where(rv == 2, np.maximum(V["a_lo"] - yv, yv - V["a_hi"]),
                          V["a_lo"] - yv))
    q, _, _ = conformal_q(traj_max(s, cm))
    rt = route(T)
    lo = np.where(rt == 1, tau - q, T["a_lo"] - q)
    hi = np.where(rt == 2, T["a_hi"] + q, tau)
    lo, hi = np.clip(lo, 0, tau), np.clip(hi, 0, tau)
    out["treatment_A_star_routed_calibrated"] = dict(
        lo=lo, hi=hi, cov=(yt >= lo) & (yt <= hi), qhat=q,
        event="T1 label in interval")
    # --- Treatment B, as submitted: censored label [tau, inf) --------------
    s = np.maximum(V["f_lo"] - yv, yv - V["f_hi"])
    s_b = np.where(cen_v, np.maximum(tau - V["f_hi"], 0.0), s)
    q, _, _ = conformal_q(traj_max(s_b, cm))
    lo, hi = np.clip(T["f_lo"] - q, 0, tau), np.clip(T["f_hi"] + q, 0, tau)
    out["treatment_B_submitted"] = dict(lo=lo, hi=hi, cov=(yt >= lo) & (yt <= hi),
                                        qhat=q, event="T1 label in interval")
    # --- Treatment B corrected: censored label [tau - t, inf) --------------
    c_v = tau - V.t; c_t = tau - T.t
    s_bc = np.where(cen_v, np.maximum(c_v - V["f_hi"], 0.0), s)
    q, _, _ = conformal_q(traj_max(s_bc, cm))
    lo, hi = np.clip(T["f_lo"] - q, 0, tau), np.clip(T["f_hi"] + q, 0, tau)
    cov = np.where(cen_t, hi >= c_t, (yt >= lo) & (yt <= hi))
    out["treatment_B_corrected"] = dict(
        lo=lo, hi=hi, cov=cov, qhat=q,
        cov_T1=(yt >= lo) & (yt <= hi),
        event="uncensored: T1=T2 label in interval; censored: interval "
              "consistent with T2 in [tau-t, inf) (hi >= tau - t)")
    # --- Mondrian, oracle (true) class --------------------------------------
    lo = np.empty_like(yt); hi = np.empty_like(yt); qs = {}
    for c in range(4):
        mv = V.cls == c
        qc, _, _ = conformal_q(s[mv].max(1))
        qs[C.CLASSES[c]] = qc
        mt = T.cls == c
        lo[mt] = np.clip(T["f_lo"][mt] - qc, 0, tau)
        hi[mt] = np.clip(T["f_hi"][mt] + qc, 0, tau)
    out["mondrian_oracle_class"] = dict(lo=lo, hi=hi, cov=(yt >= lo) & (yt <= hi),
                                        qhat=qs, event="T1 label in interval")
    # --- T2 lower prediction bound (right-censoring, Candes-Lei-Ren) --------
    for c0 in LPB_C0S:
        wv = V.t <= tau - c0; wt = T.t <= tau - c0
        s_l = V[f"lpb_{c0}"] - np.minimum(yv, c0)
        q, _, _ = conformal_q(traj_max(s_l, cm, wv))
        L = np.clip(T[f"lpb_{c0}"] - q, 0, c0)
        # true remaining lifetime T2 >= L: failing -> exact (y = t_fail-t,
        # clipped at 0 after failure); non-failing -> T2 > tau - t >= c0 >= L
        cov = np.where(cen_t, True, yt >= L)
        out[f"lpb_T2_c0_{c0}"] = dict(lo=L, hi=np.full_like(L, np.inf),
                                      cov=cov, window=wt, qhat=q,
                                      event="T2 >= L (one-sided), window "
                                            f"t <= tau - {c0}")
    return out


def populations(T, window=None):
    pre = T.fail[:, None] & (T.t < T.tf[:, None])
    base = np.ones_like(T.y, bool) if window is None else window
    pops = {"i_all_samples": base, "ii_failing_prefailure": base & pre}
    for c in range(4):
        pops[f"iii_class_{C.CLASSES[c]}"] = base & (T.cls == c)[:, None]
        if C.CLASSES[c] in ("edfa", "nli"):
            pops[f"iii_class_{C.CLASSES[c]}_prefailure"] = (
                base & pre & (T.cls == c)[:, None])
    return pops


def summarize(T, mres, pop, boot=True):
    cov = mres["cov"] & pop
    n = pop.sum()
    if n == 0:
        return {"n_samples": 0}
    num = np.zeros(T.n_lp); den = np.zeros(T.n_lp)
    np.add.at(num, T.lp_idx, cov.sum(1)); np.add.at(den, T.lp_idx, pop.sum(1))
    traj_has = pop.any(1)
    traj_all = (~pop | mres["cov"]).all(1)
    r = {"n_samples": int(n), "n_trajectories": int(traj_has.sum()),
         "n_lightpaths": int((den > 0).sum()),
         "coverage": float(cov.sum() / n),
         "all_timestep_traj_coverage": float(traj_all[traj_has].mean())}
    if boot:
        r["coverage_ci95_lightpath_clustered"] = cluster_boot(num, den)
    lo = mres["lo"][pop]; hi = mres["hi"][pop]
    if np.isfinite(hi).all():
        w = hi - lo
        r.update(mean_width=float(w.mean()), median_width=float(np.median(w)))
    r["lower_bound_median"] = float(np.median(lo))
    r["frac_lower_bound_gt_budget"] = float((lo > BUDGET).mean())
    if "cov_T1" in mres:
        r["coverage_T1_label"] = float((mres["cov_T1"] & pop).sum() / n)
    return r


def run_ea(splits):
    D = load(42)
    M = interval_methods(D)
    T = D["test"]
    # ---- seed-42 reproduction of frozen interval numbers (raise) ----------
    chk = {"cqr_e1.4": (M["cqr_e1.4"]["cov"].mean(),
                        frozen("e1.12")["coverage"]["e1.4"]["point"]),
           "treatment_A": (M["treatment_A"]["cov"].mean(),
                           frozen("e1.5")["treatment_A_two_stage"]["coverage"]),
           "treatment_B_submitted": (
               M["treatment_B_submitted"]["cov"].mean(),
               frozen("e1.5")["treatment_B_interval_censored"]["coverage"]),
           "mondrian_oracle_class": (M["mondrian_oracle_class"]["cov"].mean(),
                                     frozen("e1.6")["overall"]["coverage"])}
    for k, (a, b) in chk.items():
        if abs(a - b) > 1e-9:
            raise RuntimeError(f"E-A: {k} coverage {a} != frozen {b}")
    seed42 = {}
    for name, m in M.items():
        pops = populations(T, m.get("window"))
        seed42[name] = {"event": m["event"],
                        "qhat": m["qhat"],
                        **{p: summarize(T, m, msk) for p, msk in pops.items()}}
    # ---- across resplits (point values, no bootstrap) ---------------------
    across = {}
    for s in splits:
        Ds = D if s == 42 else load(s)
        Ms = M if s == 42 else interval_methods(Ds)
        for name, m in Ms.items():
            pops = populations(Ds["test"], m.get("window"))
            for p in ("i_all_samples", "ii_failing_prefailure"):
                r = summarize(Ds["test"], m, pops[p], boot=False)
                a = across.setdefault(name, {}).setdefault(p, {})
                for kk in ("coverage", "mean_width", "median_width",
                           "frac_lower_bound_gt_budget",
                           "all_timestep_traj_coverage"):
                    if kk in r:
                        a.setdefault(kk, []).append(r[kk])
    across_s = {n: {p: {k: pcts(v) for k, v in d.items()} for p, d in pd_.items()}
                for n, pd_ in across.items()}
    save("ea", {
        "item": "E-A prediction target and censoring",
        "target_as_coded": "y_t = clip(min(t_fail - t, tau), 0, tau), tau = "
                           "900; t_fail = first t with OSNR < 15 dB, +inf if "
                           "none (common/censoring.py:30-33). Non-failing "
                           "trajectories: y_t = 900 at every t. Post-failure "
                           "rows kept with y_t = 0.",
        "T1": "capped benchmark label = the coded y_t above",
        "T2": "remaining lifetime max(t_fail - t, 0); for non-failing "
              "trajectories right-censored at c_t = tau - t (only T2 > tau - t "
              "is known); censoring is administrative and a deterministic "
              "function of t",
        "false_migration_definition": "a stable trajectory = one whose OSNR "
              "never falls below 15 dB within its 900-s window; a false "
              "migration is a gate alarm (3 consecutive polls below lambda) "
              "anywhere in that window on a stable trajectory; at the "
              "lightpath level, a lightpath counts once if any of its stable "
              "sibling trajectories alarms (censored.fm_counts)",
        "lpb_construction": "Candes, Lei & Ren (2023) conformalized survival "
              "LPB with threshold c0: on samples with censoring time C_t = "
              "tau - t >= c0, min(T2, c0) is observed exactly; since C_t is a "
              "known deterministic function of t, P(C >= c0 | t) is 1 on the "
              "window t <= tau - c0 and 0 outside, so the weighted conformal "
              "step has constant weights on the window and reduces to "
              "unweighted split conformal on min(T2, c0). No bound is issued "
              "outside the window (positivity fails there). Guarantee "
              "(exchangeable lightpaths, one calibration trajectory per "
              "lightpath, trajectory-max score): P(T2_t >= L(x_t) for all "
              "window t of a test trajectory) >= 1 - alpha.",
        "lpb_c0_primary": LPB_C0_PRIMARY,
        "reproduces_frozen_seed42": {k: True for k in chk},
        "seed42": seed42, "across_resplits": across_s,
        "n_resplits": len(splits)},
        splits, "one trajectory per calibration lightpath; trajectory-max "
                "scores; alpha = 0.10; intervals clipped to [0, tau]")


# ============================ E-B ===========================================
def run_eb(splits):
    rows = []
    for s in splits:
        D = load(s); T = D["test"]
        p = T["p_cens"]
        br = np.where(p >= 0.90, "cap_[tau,tau]",
                      np.where(p <= 0.10, "cqr", "extended_to_cap"))
        rl, rh, _ = routed_A({k: T[k].ravel() for k in ("p_cens", "a_lo",
                                                       "a_hi", "a_mid")},
                             D["a_qhat"], TAU)
        lo, hi = rl.reshape(T.n, T_LEN), rh.reshape(T.n, T_LEN)
        y = T.y; cov = (y >= lo) & (y <= hi)
        unc = y < TAU
        pre = T.fail[:, None] & (T.t < T.tf[:, None])
        r = {"split_seed": s, "stage1_val_err": D["stage1_val_err"],
             "overall_coverage": float(cov.mean())}
        for b in ("cap_[tau,tau]", "cqr", "extended_to_cap"):
            m = br == b
            r[b] = {"n_samples": int(m.sum()),
                    "n_uncensored": int((m & unc).sum()),
                    "n_failing_prefailure": int((m & pre).sum()),
                    "coverage": float(cov[m].mean()) if m.any() else None,
                    "coverage_uncensored": float(cov[m & unc].mean()) if (m & unc).any() else None,
                    "coverage_failing_prefailure": float(cov[m & pre].mean()) if (m & pre).any() else None}
        m1 = (br == "cap_[tau,tau]") & unc
        r["uncensored_routed_to_cap"] = {
            "n_samples": int(m1.sum()),
            "coverage": float(cov[m1].mean()) if m1.any() else None,
            "n_failing_trajectories_affected": int(((br == "cap_[tau,tau]") & pre).any(1).sum()),
            # denominator of the line above: failing trajectories that HAVE
            # pre-failure samples (t_fail > 10, the first scored time point)
            "n_failing_trajectories_with_prefailure_samples": int(pre.any(1).sum()),
            "n_failing_trajectories": int(T.fail.sum())}
        rows.append(r)
        if s == 42 and abs(r["overall_coverage"]
                           - frozen("e1.5")["treatment_A_two_stage"]["coverage"]) > 1e-9:
            raise RuntimeError("E-B: seed-42 Treatment A coverage mismatch")
    agg = {}
    for b in ("cap_[tau,tau]", "cqr", "extended_to_cap"):
        agg[b] = {k: pcts([r[b][k] for r in rows if r[b][k] is not None])
                  for k in rows[0][b]}
    agg["uncensored_routed_to_cap"] = {
        k: pcts([r["uncensored_routed_to_cap"][k] for r in rows
                 if r["uncensored_routed_to_cap"][k] is not None])
        for k in rows[0]["uncensored_routed_to_cap"]}
    save("eb", {"item": "E-B Treatment A by routing branch (test)",
                "branches": "p_cens >= 0.90 -> [tau,tau]; p_cens <= 0.10 -> "
                            "CQR interval; otherwise [CQR lo, tau]",
                "coverage_event": "T1 label in interval, per sample",
                "seed42": rows[0] if rows[0]["split_seed"] == 42 else None,
                "per_split": rows, "across_resplits": agg}, splits,
         "Treatment A as submitted (one-per-lightpath calibration of the "
         "approaching-only CQR; stage-1 RF router)")


# ============================ certification helpers =========================
def cert_cells(Pv, Pt, sv, st, rules=("ltt", "crc"), ars=ARS, qs=GATE_QS,
               score_key=None):
    """Return {(rule, q, ar): dict} for gate scores sv/st (dict by q-key)."""
    out = {}
    for q in qs:
        key = score_key or QKEY[q]
        mv = actuation(Pv, alarm_times(Pv, sv[key], GRID))
        mt = actuation(Pt, alarm_times(Pt, st[key], GRID))
        for rule in rules:
            for ar in ars:
                i = walk(mv["k_lp"], mv["n_lp"], rule, ar)
                if i is None:
                    out[(rule, q, ar)] = {"certifiable": False}
                else:
                    out[(rule, q, ar)] = {"certifiable": True,
                                          "lambda": float(GRID[i]),
                                          "val": at(mv, i), "test": at(mt, i)}
    return out


# ============================ E-C ===========================================
def run_ec(splits):
    per = []
    for s in splits:
        D = load(s); V, T = D["val"], D["test"]
        sv, st = scores(V), scores(T)
        lps = np.unique(V.lp)
        rng = np.random.default_rng(1000 + s)
        perm = rng.permutation(lps)
        h1 = set(perm[:len(lps) // 2].tolist())
        H1 = V.subset(np.isin(V.lp, list(h1)))
        H2 = V.subset(~np.isin(V.lp, list(h1)))
        c1 = cert_cells(H1, T, sv_sub(sv, V, H1), st)
        c2 = cert_cells(H2, T, sv_sub(sv, V, H2), st)
        cf = cert_cells(V, T, sv, st)
        rec = {"split_seed": s, "n_val_lp": int(V.n_lp),
               "n_half1_lp": int(H1.n_lp), "n_half2_lp": int(H2.n_lp)}
        for rule in ("ltt", "crc"):
            # joint selection over the 9 cells (plan E-C.2)
            cand = [(c1[(rule, q, ar)]["val"]["miss_rate"], ar, q)
                    for q in GATE_QS for ar in ARS
                    if c1[(rule, q, ar)]["certifiable"]]
            rec[f"{rule}_joint"] = _select_and_deploy(cand, c2, rule)
            # per fixed budget: select q only
            for ar in ARS:
                cand = [(c1[(rule, q, ar)]["val"]["miss_rate"], ar, q)
                        for q in GATE_QS if c1[(rule, q, ar)]["certifiable"]]
                rec[f"{rule}_alpha{ar}"] = _select_and_deploy(cand, c2, rule)
        # Bonferroni LTT over the 9 cells on the full validation set
        bon = cert_cells(V, T, sv, st, rules=("ltt",), ars=ARS)
        cand = []
        for q in GATE_QS:
            mv = actuation(V, alarm_times(V, sv[QKEY[q]], GRID))
            for ar in ARS:
                i = walk_delta(mv["k_lp"], mv["n_lp"], ar, 0.05 / 9)
                if i is not None:
                    cand.append((float(mv["miss_rate"][i]), ar, q, i))
        if cand:
            cand.sort(key=lambda c: (c[0], c[1], c[2]))
            mr, ar, q, i = cand[0]
            mt = actuation(T, alarm_times(T, st[QKEY[q]], GRID[i:i + 1]))
            rec["ltt_bonferroni9_fullval"] = {"selected": {"gate_q": q, "alpha_risk": ar},
                                              "lambda": float(GRID[i]),
                                              "val_miss": mr, "test": at(mt, 0)}
        else:
            rec["ltt_bonferroni9_fullval"] = {"selected": None, "test": NEVER}
        # descriptive oracle (best certified test miss on full val, as submitted)
        rec["oracle_best_cell_by_test_miss"] = {
            rule: min((cf[(rule, q, ar)]["test"]["miss_rate"]
                       for q in GATE_QS for ar in ARS
                       if cf[(rule, q, ar)]["certifiable"]), default=None)
            for rule in ("ltt", "crc")}
        fx = actuation(T, alarm_times(T, st["routed_mid"], [C.TTF_ALERT_S]))
        rec["fixed_60s_routed_mid"] = at(fx, 0)
        per.append(rec)
    # seed-42 Bonferroni bound check against the addendum
    D = load(42); V = D["val"]; sv = scores(V)
    mv = actuation(V, alarm_times(V, sv["q25"], [15.0]))
    k, n = int(mv["k_lp"][0]), mv["n_lp"]
    bnd = float(stats.beta.ppf(1 - 0.05 / 9, k + 1, n - k))
    bon_ref = json.loads((RES / "e1.10" / "bonferroni_addendum.json").read_text())
    if abs(round(bnd, 4) - bon_ref["bonferroni_bound_delta_0.05_over_9"]) > 1e-9:
        raise RuntimeError(f"E-C: Bonferroni bound {bnd} != addendum")
    keys = [k for k in per[0] if k.startswith(("ltt_", "crc_"))]
    agg = {}
    for k in keys:
        sel = [r[k].get("selected") for r in per]
        agg[k] = {
            "frac_resplits_deployable": float(np.mean([r[k].get("deployed", r[k].get("selected") is not None) for r in per])),
            "selected_cells": _count(sel),
            **{m: pcts([r[k]["test"][m] for r in per])
               for m in ("fmr_lp", "miss_rate", "miss_rate_catchable", "lead_mean", "frac_lead_gt_budget")}}
    agg["fixed_60s_routed_mid"] = {m: pcts([r["fixed_60s_routed_mid"][m] for r in per])
                                   for m in ("fmr_lp", "miss_rate", "lead_mean",
                                             "frac_lead_gt_budget")}
    agg["oracle_best_cell_by_test_miss"] = {
        rule: pcts([r["oracle_best_cell_by_test_miss"][rule] for r in per])
        for rule in ("ltt", "crc")}
    save("ec", {"item": "E-C selection-aware deployment",
                "rule": "half 1: certify every (q, alpha_risk) cell, select "
                        "the certifiable cell with the lowest half-1 miss rate "
                        "(ties: smaller alpha_risk, then smaller q); half 2: "
                        "re-certify lambda for the selected cell only; test: "
                        "report. Not certifiable on half 2 -> gate never "
                        "fires (miss 1, FMR 0).",
                "bonferroni": "LTT at delta = 0.05/9 for each of the 9 cells "
                              "on the full validation set; any selection "
                              "among them keeps P(FMR <= alpha_risk) >= 0.95",
                "seed42_bonferroni_bound_best_cell": bnd,
                "per_split": per, "across_resplits": agg}, splits,
         "split-half selection within validation; lightpath Bernoullis")


def sv_sub(sv, V, H):
    m = np.isin(V.tid, H.tid)
    return {k: v[m] for k, v in sv.items()}


def walk_delta(k, n, ar, delta):
    return walk(k, n, "ltt", ar, delta)


def _select_and_deploy(cand, c2, rule):
    if not cand:
        return {"selected": None, "deployed": False, "test": NEVER}
    cand.sort(key=lambda c: (c[0], c[1], c[2]))
    _, ar, q = cand[0]
    cell = c2[(rule, q, ar)]
    if not cell["certifiable"]:
        return {"selected": {"gate_q": q, "alpha_risk": ar}, "deployed": False,
                "test": NEVER}
    return {"selected": {"gate_q": q, "alpha_risk": ar}, "deployed": True,
            "lambda": cell["lambda"], "test": cell["test"]}


def _count(sel):
    c = {}
    for s in sel:
        k = "none" if s is None else f"q={s['gate_q']},a={s['alpha_risk']}"
        c[k] = c.get(k, 0) + 1
    return c


# ============================ E-D ===========================================
SCORE_LABEL = {"rf": "(a) RF point prediction of [1]",
               "routed_mid": "(b) classifier-routed midpoint (fixed rule's score)",
               "q25": "(c) raw q=0.25 head", "q50": "(c) raw q=0.50 head",
               "q75": "(c) raw q=0.75 head"}


def run_ed(splits):
    per, curves = [], {}
    for s in splits:
        D = load(s); V, T = D["val"], D["test"]
        sv, st = scores(V), scores(T)
        rec = {"split_seed": s, "policies": {}}
        for sc in SCORE_LABEL:
            mv = actuation(V, alarm_times(V, sv[sc], GRID))
            mt = actuation(T, alarm_times(T, st[sc], GRID))
            cv = curves.setdefault(sc, {m: [] for m in ("miss_rate", "fmr_lp",
                                                        "lead_mean",
                                                        "frac_lead_gt_budget")})
            for m in cv:
                cv[m].append(np.asarray(mt[m], float))
            for target in (0.05, 0.10):
                for rule in ("ltt", "crc", "tuned"):
                    i = walk(mv["k_lp"], mv["n_lp"], rule, target)
                    rec["policies"][f"{sc}|{rule}|{target}"] = (
                        {"lambda": None, **NEVER} if i is None else
                        {"lambda": float(GRID[i]), **at(mt, i)})
            i60 = int(np.where(GRID == C.TTF_ALERT_S)[0][0])
            rec["policies"][f"{sc}|fixed60|-"] = {"lambda": 60.0, **at(mt, i60)}
        per.append(rec)
        if s == 42:
            _check_ed_seed42(rec, D)
    pol = sorted(per[0]["policies"])
    agg = {p: {m: pcts([r["policies"][p][m] for r in per])
               for m in ("fmr_lp", "miss_rate", "miss_rate_catchable",
                         "lead_mean", "frac_lead_gt_budget", "lambda")}
           for p in pol}
    for p in pol:
        agg[p]["frac_resplits_certifiable_or_feasible"] = float(np.mean(
            [per_r["policies"][p]["lambda"] is not None for per_r in per]))
    curve_s = {sc: {m: {"median": np.nanmedian(np.vstack(v), 0),
                        "p5": np.nanpercentile(np.vstack(v), 5, 0),
                        "p95": np.nanpercentile(np.vstack(v), 95, 0),
                        "per_split": np.vstack(v)}
                    for m, v in d.items()} for sc, d in curves.items()}
    save("ed", {"item": "E-D matched-score / matched-FMR comparisons",
                "score_audit": {
                    "fixed_60s_rule": "routed midpoint: tau if stage-1 "
                        "P(censored) >= 0.90, else clip(q0.50 head, 0, tau) "
                        "(TwoStageCQR.predict_interval mid; experiments.e1_7, "
                        "_stageb.grid_from_fit)",
                    "certified_gates": "clip(raw q-head, 0, tau), no routing; "
                        "the q=0.50 gate is the same head as the fixed rule's "
                        "midpoint, unrouted"},
                "origin_60s": "[1] Sec. III-G states 'predicted TTF < 60 s for "
                    "three consecutive polling intervals' as a design "
                    "constant (details deferred to Sgambelluri et al.); [1] "
                    "Fig. 5 calls 60 s the 'operational target'. No tuning "
                    "procedure is reported in [1].",
                "score_labels": SCORE_LABEL, "grid": GRID,
                "policies_note": "ltt = Clopper-Pearson 95% fixed-sequence; "
                    "crc = (k+1)/(n+1) <= target; tuned = uncertified, val "
                    "lightpath FMR k/n <= target; fixed60 = lambda 60 s. All "
                    "lambdas from the full validation partition, metrics on "
                    "test. Uncertifiable -> gate never fires.",
                "per_split": per, "across_resplits": agg,
                "curves_test": curve_s}, splits,
         "grouped resplits; lightpath-level FMR; persistence 3")


def _check_ed_seed42(rec, D):
    e115 = {p["seed"]: p for p in frozen("e1.15")["per_seed"]}[42]
    fx = e115["fixed_60s_point_rule_test"]
    mine = rec["policies"]["routed_mid|fixed60|-"]
    if abs(mine["miss_rate"] - fx["miss_rate"]) > 1e-12 or \
       abs(mine["fmr_lp"] - fx["false_migration_rate_lightpath"]) > 1e-12 or \
       abs(mine["lead_mean"] - fx["lead_mean"]) > 1e-9:
        raise RuntimeError("E-D: fixed rule does not reproduce E1.15 seed 42")
    for rule, rows in (("ltt", e115["ltt_rows"]), ("crc", e115["crc_rows"])):
        for row in rows:
            if row["alpha_risk"] not in (0.05, 0.10):
                continue
            mine = rec["policies"][f"{QKEY[row['gate_q']]}|{rule}|{row['alpha_risk']}"]
            if not row["certifiable"]:
                if mine["lambda"] is not None:
                    raise RuntimeError(f"E-D: {rule} {row} certifiable mismatch")
                continue
            if mine["lambda"] != row["lambda"] or \
               abs(mine["miss_rate"] - row["miss_rate"]) > 1e-12 or \
               abs(mine["fmr_lp"] - row["false_migration_rate_lightpath"]) > 1e-12:
                raise RuntimeError(f"E-D: {rule} cell {row['gate_q']},"
                                   f"{row['alpha_risk']} does not reproduce")


# ============================ E-E ===========================================
def _key_quantities(grid):
    """Per-fit key quantities from a cache-json grid (E1.15 row format)."""
    def r(rows, q, ar):
        return next(x for x in rows if abs(x["gate_q"] - q) < 1e-9
                    and abs(x["alpha_risk"] - ar) < 1e-9)
    crc10 = [r(grid["crc_rows"], q, 0.10) for q in GATE_QS]
    crc10_c = [x for x in crc10 if x.get("certifiable")]
    ltt = [x["miss_rate"] for x in grid["ltt_rows"] if x.get("certifiable")]
    fx = grid["fixed_60s_point_rule_test"]
    return {"crc_a010_fmr_mean_over_q": float(np.mean([x["false_migration_rate_lightpath"] for x in crc10_c])) if crc10_c else None,
            "crc_a010_miss_mean_over_q": float(np.mean([x["miss_rate"] for x in crc10_c])) if crc10_c else None,
            "crc_a010_lead_mean_over_q": float(np.mean([x["lead_mean"] for x in crc10_c])) if crc10_c else None,
            "ltt_best_certified_miss_oracle": float(min(ltt)) if ltt else None,
            "fixed_miss": fx["miss_rate"],
            "fixed_fmr_lp": fx["false_migration_rate_lightpath"],
            "fixed_lead": fx["lead_mean"]}


def run_ee(splits):
    e115 = frozen("e1.15")
    per = {p["seed"]: _key_quantities(p) for p in e115["per_seed"]}
    # (1) descriptive over resplits
    desc = {}
    for k in per[42]:
        v = [per[s][k] for s in SPLITS if per[s][k] is not None]
        desc[k] = {**pcts(v), **resplit_mean_interval(v)}
    # (2a) model-seed variability on split 42
    ms_vals = {}
    for ms in range(5):
        f = CACHE / f"split42_m{ms}.json"
        if not f.exists():
            continue
        g = json.loads(f.read_text())["grid"]
        for k, v in _key_quantities(g).items():
            ms_vals.setdefault(k, []).append(v)
    # (2c) test-sampling variability within split 42 (lightpath bootstrap of
    # test metrics at the fixed seed-42 lambdas)
    D = load(42); T = D["test"]; st = scores(T)
    g42 = per[42]
    rows = {(x["gate_q"], x["alpha_risk"]): x for x in e115["per_seed"][0]["crc_rows"]}
    rng = np.random.default_rng(BOOT_SEED)
    boot = {"crc_a010_fmr_mean_over_q": [], "crc_a010_miss_mean_over_q": [],
            "fixed_fmr_lp": [], "fixed_miss": []}
    alarms = {q: alarm_times(T, st[QKEY[q]], [rows[(q, 0.10)]["lambda"]])[:, 0]
              for q in GATE_QS}
    alarms_fx = alarm_times(T, st["routed_mid"], [60.0])[:, 0]
    lp_members = [np.where(T.lp_idx == g)[0] for g in range(T.n_lp)]
    for _ in range(B_BOOT):
        pick = rng.integers(0, T.n_lp, T.n_lp)
        idx = np.concatenate([lp_members[g] for g in pick])
        lp_new = np.repeat(np.arange(T.n_lp), [len(lp_members[g]) for g in pick])
        def met(A):
            tf = T.tf[idx]; fail = T.fail[idx]; a = A[idx]
            caught = (a < tf) & fail
            miss = 1 - caught.sum() / max(fail.sum(), 1)
            fm = np.isfinite(a) & ~fail
            k = np.zeros(T.n_lp, bool); np.logical_or.at(k, lp_new, fm)
            return k.mean(), miss
        f_c, m_c = zip(*[met(alarms[q]) for q in GATE_QS])
        boot["crc_a010_fmr_mean_over_q"].append(np.mean(f_c))
        boot["crc_a010_miss_mean_over_q"].append(np.mean(m_c))
        f, m = met(alarms_fx)
        boot["fixed_fmr_lp"].append(f); boot["fixed_miss"].append(m)
    comp = {}
    for k in boot:
        comp[k] = {"sd_resplit": float(np.std([per[s][k] for s in SPLITS], ddof=1)),
                   "sd_model_seed_split42": (float(np.std(ms_vals[k], ddof=1))
                                             if len(ms_vals.get(k, [])) > 1 else None),
                   "n_model_seeds": len(ms_vals.get(k, [])),
                   "model_seed_values": ms_vals.get(k),
                   "sd_test_lightpath_bootstrap_split42": float(np.std(boot[k], ddof=1))}
    # (4) exceedance recount
    cnt, tot, per_split_cnt = 0, 0, []
    for p in e115["per_seed"]:
        c = 0
        for q in GATE_QS:
            x = next(r for r in p["crc_rows"] if abs(r["gate_q"] - q) < 1e-9
                     and abs(r["alpha_risk"] - 0.10) < 1e-9)
            if x.get("certifiable"):
                tot += 1
                c += x["false_migration_rate_lightpath"] > 0.10
        cnt += c; per_split_cnt.append(c)
    save("ee", {"item": "E-E repeated-resplit statistics",
                "descriptive_over_25_resplits": desc,
                "variance_components": comp,
                "p_values": "REMOVED from the manuscript (decision R1): the "
                            "25 resplits share lightpaths, so Wilcoxon and "
                            "t-tests treating them as independent overstate "
                            "precision; the Nadeau-Bengio corrected interval "
                            "is reported where an interval is kept",
                "exceedances_crc_a010": {
                    "n_gate_quantile_x_resplit_above_0.10": cnt,
                    "denominator": tot,
                    "per_resplit_count_of_3_gates": per_split_cnt,
                    "n_resplits_with_any_gate_above": int(sum(c > 0 for c in per_split_cnt)),
                    "n_resplits_with_all_3_above": int(sum(c == 3 for c in per_split_cnt)),
                    "n_resplits_mean_over_q_above": int(sum(
                        per[s]["crc_a010_fmr_mean_over_q"] > 0.10 for s in SPLITS))}},
         SPLITS, "E1.15 per_seed rows (frozen) + R1 caches for model seeds "
                 "1-4 at split 42 and lightpath bootstrap at split 42")


# ============================ E-F ===========================================
def v1v2(V):
    rng = np.random.default_rng(C.SPLIT_SEED)
    lps = np.unique(V.lp); rng.shuffle(lps)
    v1 = set(lps[:len(lps) // 2].tolist())
    m = np.isin(V.lp, list(v1))
    return V.subset(m), V.subset(~m)


def pick_one_per_lp(tids, lp_of):
    by = {}
    for t in sorted(int(x) for x in tids):
        by.setdefault(lp_of[t], []).append(t)
    rng = np.random.default_rng(C.SPLIT_SEED)
    return {g: by[g][rng.integers(len(by[g]))] for g in sorted(by)}


def ef_cell(D, q, rule, ar):
    V, T = D["val"], D["test"]
    V1, V2 = v1v2(V)
    key = {0.25: "g25", 0.50: "a_mid", 0.75: "g75"}[q]   # cache column
    s1 = np.clip(V1[key], 0, TAU)
    m1 = actuation(V1, alarm_times(V1, s1, GRID))
    i = walk(m1["k_lp"], m1["n_lp"], rule, ar)
    out = {"gate_q": q, "rule": rule, "alpha_risk": ar,
           "n_lightpaths_V1": int(V1.n_lp)}
    if i is None:
        out["certifiable"] = False
        return out
    lam = float(GRID[i])
    out.update(certifiable=True, lambda_V1=lam)

    def alarm_scores(P):
        A = alarm_times(P, np.clip(P[key], 0, TAU), [lam])[:, 0]
        res = {}
        for j in np.where(P.fail & np.isfinite(A))[0]:
            col = int(A[j] - P.t[j, 0])
            res[int(P.tid[j])] = dict(qlo=float(P["a_lo"][j, col]),
                                      y=float(P.y[j, col]), t_a=float(A[j]),
                                      tf=float(P.tf[j]), lp=int(P.lp[j]))
        return res
    a2 = alarm_scores(V2)
    lp2 = {t: d["lp"] for t, d in a2.items()}
    picked2 = pick_one_per_lp(list(a2), lp2)
    sc = np.array([a2[t]["qlo"] - a2[t]["y"] for t in picked2.values()])
    qhat, rank, n2 = conformal_q(sc, ALPHA)
    out.update(n_scores_V2=n2, n_scores_V2_alarms_all=len(a2),
               conformal_rank=rank, rank_formula="ceil((n+1)(1-alpha))",
               qhat_side=qhat)
    at_ = alarm_scores(T)
    lpt = {t: d["lp"] for t, d in at_.items()}
    lb = {t: max(d["qlo"] - qhat, 0.0) for t, d in at_.items()}
    # (i) all alarmed failing lightpaths (incl. alarms after failure)
    pick_all = pick_one_per_lp(list(at_), lpt)
    cov_i = [at_[t]["y"] >= lb[t] for t in pick_all.values()]
    cov_i_unc = [(at_[t]["tf"] - at_[t]["t_a"]) >= lb[t] for t in pick_all.values()]
    # (ii) caught before threshold crossing only
    caught = {t: d for t, d in at_.items() if d["t_a"] < d["tf"]}
    pick_c = pick_one_per_lp(list(caught), {t: d["lp"] for t, d in caught.items()})
    cov_ii = [caught[t]["y"] >= lb[t] for t in pick_c.values()]
    lbc = np.array([lb[t] for t in caught])
    out["test"] = {
        "i_all_alarmed_failing": {
            "n_alarms": len(at_), "n_lightpaths": len(pick_all),
            "n_post_failure_alarms": int(sum(d["t_a"] >= d["tf"] for d in at_.values())),
            "coverage_clipped_target": float(np.mean(cov_i)) if cov_i else None,
            "coverage_unclipped_target_diagnostic": float(np.mean(cov_i_unc)) if cov_i else None},
        "ii_caught_before_crossing": {
            "n_alarms": len(caught), "n_lightpaths": len(pick_c),
            "coverage": float(np.mean(cov_ii)) if cov_ii else None,
            "LB_median": float(np.median(lbc)) if len(lbc) else None,
            "frac_LB_gt_budget": float((lbc > BUDGET).mean()) if len(lbc) else None}}
    return out


EF_CELLS = [(0.50, "ltt", 0.05), (0.25, "ltt", 0.10), (0.50, "ltt", 0.10),
            (0.75, "ltt", 0.10), (0.25, "crc", 0.10), (0.50, "crc", 0.10),
            (0.75, "crc", 0.10)]


def run_ef(splits):
    per = []
    for s in splits:
        D = load(s)
        cells = [ef_cell(D, q, r, a) for q, r, a in EF_CELLS]
        per.append({"split_seed": s, "cells": cells})
        if s == 42:
            fz = frozen("e1.8b")["cells"]
            for c in cells:
                if c["rule"] != "ltt":
                    continue
                f = next(x for x in fz if x["gate_q"] == c["gate_q"]
                         and x["alpha_risk"] == c["alpha_risk"])
                if f["certifiable"] != c["certifiable"] or (c["certifiable"] and (
                        f["lambda_V1"] != c["lambda_V1"]
                        or f["n_scores_V2"] != c["n_scores_V2"]
                        or f["qhat_side"] != c["qhat_side"]
                        or abs(f["test_alarm_moment"]["lb_coverage"]
                               - c["test"]["i_all_alarmed_failing"]["coverage_clipped_target"]) > 1e-12)):
                    raise RuntimeError(f"E-F: e1.8b cell {c['gate_q']},{c['alpha_risk']} mismatch")
            fc = frozen("e1.14")["e1_8b_crc_rerun"]
            c = next(x for x in cells if x["rule"] == "crc" and x["gate_q"] == 0.25)
            if fc["lambda_V1"] != c["lambda_V1"] or fc["n_scores_V2"] != c["n_scores_V2"] \
               or abs(fc["test_alarm_moment"]["lb_coverage"]
                      - c["test"]["i_all_alarmed_failing"]["coverage_clipped_target"]) > 1e-12:
                raise RuntimeError("E-F: e1.14 CRC alarm-moment cell mismatch")
    agg = {}
    for j, (q, r, a) in enumerate(EF_CELLS):
        cs = [p["cells"][j] for p in per]
        ok = [c for c in cs if c["certifiable"]]
        g = lambda f: pcts([f(c) for c in ok if f(c) is not None])
        agg[f"{r}|q={q}|a={a}"] = {
            "n_resplits_certifiable": len(ok),
            "n_scores_V2": g(lambda c: c["n_scores_V2"]),
            "conformal_rank": g(lambda c: c["conformal_rank"]),
            "qhat_side": g(lambda c: c["qhat_side"] if np.isfinite(c["qhat_side"]) else None),
            "coverage_all_alarmed": g(lambda c: c["test"]["i_all_alarmed_failing"]["coverage_clipped_target"]),
            "coverage_all_alarmed_unclipped": g(lambda c: c["test"]["i_all_alarmed_failing"]["coverage_unclipped_target_diagnostic"]),
            "coverage_caught_only": g(lambda c: c["test"]["ii_caught_before_crossing"]["coverage"]),
            "n_lightpaths_all_alarmed": g(lambda c: c["test"]["i_all_alarmed_failing"]["n_lightpaths"]),
            "n_lightpaths_caught": g(lambda c: c["test"]["ii_caught_before_crossing"]["n_lightpaths"]),
            "LB_median_caught": g(lambda c: c["test"]["ii_caught_before_crossing"]["LB_median"]),
            "frac_LB_gt_budget_caught": g(lambda c: c["test"]["ii_caught_before_crossing"]["frac_LB_gt_budget"])}
    save("ef", {"item": "E-F alarm-time lower bound, denominators",
                "construction": "e1_8b verbatim: V1/V2 lightpath split "
                    "(rng 42), gate lambda on V1 (LTT or CRC), one "
                    "alarm-moment score q_lo(x) - y per failing V2 lightpath, "
                    "LB = max(q_lo - qhat, 0); test report only",
                "populations": "(i) one alarm per alarmed failing lightpath, "
                    "INCLUDING alarms at/after threshold crossing (as "
                    "submitted); (ii) one alarm per lightpath among alarms "
                    "strictly before crossing; unclipped diagnostic uses "
                    "t_fail - t_alarm (negative after failure)",
                "per_split": per, "across_resplits": agg}, splits,
         "E1.8b / E1.14 alarm-moment protocol")


# ============================ E-G ===========================================
def run_eg(splits=(42,)):
    D = load(42); V, T = D["val"], D["test"]
    if "cls_proba" not in V.cols:
        raise RuntimeError("E-G needs the split-42 class classifier cache")
    pv = V["cls_proba"].argmax(-1); pt = T["cls_proba"].argmax(-1)
    yv, yt = V.y, T.y
    s_v = np.maximum(V["f_lo"] - yv, yv - V["f_hi"])
    qs, ncal = {}, {}
    lo = np.empty_like(yt); hi = np.empty_like(yt)
    for c in range(4):
        elig = (pv == c).any(1)
        lp_of = {int(t): int(l) for t, l in zip(V.tid[elig], V.lp[elig])}
        picked = pick_one_per_lp(list(lp_of), lp_of)
        rows = np.isin(V.tid, list(picked.values()))
        sc = np.where(pv[rows] == c, s_v[rows], -np.inf).max(1)
        q, _, n = conformal_q(sc)
        qs[C.CLASSES[c]] = q; ncal[C.CLASSES[c]] = n
        m = pt == c
        lo[m] = np.clip(T["f_lo"][m] - q, 0, TAU)
        hi[m] = np.clip(T["f_hi"][m] + q, 0, TAU)
    cov = (yt >= lo) & (yt <= hi)
    pred = {"lo": lo, "hi": hi, "cov": cov}
    orc = interval_methods(D)["mondrian_oracle_class"]
    pre = T.fail[:, None] & (T.t < T.tf[:, None])
    allm = np.ones_like(yt, bool)
    res = {"predicted_class_operational": {}, "oracle_class_diagnostic": {}}
    for c in range(4):
        name = C.CLASSES[c]
        res["predicted_class_operational"][f"bin_pred_{name}"] = summarize(T, pred, pt == c)
        res["predicted_class_operational"][f"true_{name}"] = summarize(T, pred, (T.cls == c)[:, None] & allm)
        res["oracle_class_diagnostic"][f"true_{name}"] = summarize(T, orc, (T.cls == c)[:, None] & allm)
    for tag, m in (("predicted_class_operational", pred), ("oracle_class_diagnostic", orc)):
        res[tag]["overall"] = summarize(T, m, allm)
        res[tag]["failing_prefailure"] = summarize(T, m, pre)
    conf = np.zeros((4, 4), int)
    np.add.at(conf, (np.repeat(T.cls, T_LEN), pt.ravel()), 1)
    acc_v = float((pv == V.cls[:, None]).mean())
    save("eg", {"item": "E-G Mondrian without oracle class",
                "classifier": "new RF failure-type classifier (150 trees, "
                    "depth 12, min leaf 4, seed 0 — [1]'s RF hyper-"
                    "parameters; [1] itself has no failure-type classifier), "
                    "trained on the training partition, features only",
                "bins": "per-sample predicted class (argmax); per bin, one "
                    "calibration trajectory per validation lightpath among "
                    "siblings with >= 1 sample in the bin (seeded pick), "
                    "score = max over that trajectory's in-bin samples",
                "guarantee": "per predicted bin, P(all in-bin samples of a "
                    "test trajectory covered) >= 0.90 under lightpath "
                    "exchangeability; the bin is a function of features only",
                "qhat_by_predicted_bin": qs, "n_cal_by_bin": ncal,
                "qhat_oracle": orc["qhat"],
                "confusion_test_samples_rows_true_cols_pred": conf,
                "class_order": list(C.CLASSES),
                "val_sample_accuracy": acc_v,
                "test_sample_accuracy": float(np.trace(conf) / conf.sum()),
                **res}, [42], "seed 42; all-sample CQR heads; alpha 0.10")


# ============================ E-I ===========================================
def heuristic_predictions(osnr_by_tid, tau=TAU, thr=C.HARD_THRESHOLD_DB):
    """[1] Sec. III-F heuristic baselines, implemented literally from the
    prose (no tuning; parameters not stated in [1] fixed here a priori):
      simple threshold : rate = (x_t - x_{t-5})/5; if x_t < 20 dB and
                         rate < 0, TTF = (x_t - 15)/(-rate), else tau
      linear extrap.   : least-squares slope over x_{t-10..t}; TTF to 15 dB
                         from the fitted value at t if slope < 0, else tau
      moving average   : EWMA (span 10, adjust=False) of inter-sample
                         differences; TTF = (x_t - 15)/(-ewma) if ewma < 0
    All clipped to [0, tau]; x_t < 15 dB -> 0. Returned for t >= 10, the
    same rows the regression target uses."""
    import pandas as pd
    out = {}
    k = np.arange(11) - 10.0
    for tid, x in osnr_by_tid.items():
        x = np.asarray(x, float)
        t = np.arange(10, len(x))
        cur = x[t]
        r5 = (x[t] - x[t - 5]) / 5.0
        st = np.where((cur < 20) & (r5 < 0), (cur - thr) / np.where(r5 < 0, -r5, 1), tau)
        W = np.lib.stride_tricks.sliding_window_view(x, 11)[: len(t)]
        slope = ((W - W.mean(1, keepdims=True)) * (k - k.mean())).sum(1) / ((k - k.mean()) ** 2).sum()
        fit_t = W.mean(1) + slope * (k[-1] - k.mean())
        le = np.where(slope < 0, (fit_t - thr) / np.where(slope < 0, -slope, 1), tau)
        d = np.diff(x, prepend=x[0])
        ew = pd.Series(d).ewm(span=10, adjust=False).mean().to_numpy()[t]
        ma = np.where(ew < 0, (cur - thr) / np.where(ew < 0, -ew, 1), tau)
        res = {}
        for name, p in (("simple_threshold", st), ("linear_extrapolation", le),
                        ("moving_average_ewma", ma)):
            p = np.clip(p, 0, tau)
            p[cur < thr] = 0.0
            res[name] = p
        out[tid] = res
    return out


def run_ei(splits=(42,)):
    from common.data_loader import load as load_raw
    from common.splits import load_or_make
    import pandas as pd
    df, is_real = load_raw(prefer_real=True)
    assert is_real
    osnr = {int(t): g.sort_values("t")["osnr"].to_numpy()
            for t, g in df.groupby("trajectory_id")}
    pred = heuristic_predictions(osnr)
    from . import experiments as E
    res = {}
    published = {"moving_average_ewma": 436.84, "linear_extrapolation": 438.11,
                 "simple_threshold": 441.70}
    rf_mae = {"old": frozen("e1.1_oldsplit")["mae_mean"], "grouped": frozen("e1.1")["mae_mean"]}
    for tag, old in (("old_split_bridge", True), ("grouped", False)):
        env = E.prepare(oldsplit=old)
        te = env["test"]
        y = te["y"].to_numpy(float)
        tids = te["trajectory_id"].to_numpy(); ts = te["t"].to_numpy()
        r = {}
        for name in published:
            p = np.array([pred[int(a)][name][int(b) - 10] for a, b in zip(tids, ts)])
            mae = float(np.abs(p - y).mean())
            appr = y < TAU                      # approaching failure (label below the cap)
            r[name] = {"mae": mae, "mae_approaching": float(np.abs(p - y)[appr].mean()),
                       "n_samples": int(len(y)), "n_approaching": int(appr.sum())}
        res[tag] = r
    gate = {n: {"reproduced_old_split": res["old_split_bridge"][n]["mae"],
                "published": v,
                "rel_diff": res["old_split_bridge"][n]["mae"] / v - 1,
                "within_10pct": abs(res["old_split_bridge"][n]["mae"] / v - 1) <= 0.10}
            for n, v in published.items()}
    ratios = {n: {"grouped_mae": res["grouped"][n]["mae"],
                  "rf_grouped_mae": rf_mae["grouped"],
                  "ratio_measured": res["grouped"][n]["mae"] / rf_mae["grouped"],
                  "ratio_old_split_measured": res["old_split_bridge"][n]["mae"] / rf_mae["old"]}
              for n in published}
    save("ei", {"item": "E-I heuristic baselines on the grouped test split",
                "spec": heuristic_predictions.__doc__,
                "comparability_gate": gate,
                "gate_passed_all": all(g["within_10pct"] for g in gate.values()),
                "measured": res, "ratios": ratios,
                "decision_rule": "ratio is reported only for baselines whose "
                                 "old-split re-implementation lands within "
                                 "+-10% of [1]'s published MAE; otherwise the "
                                 "inherited ratio is removed"},
         [42], "training-free; old split = comparability bridge only")


# ============================ E-D paired (derived) ===========================
def run_ed_paired(splits):
    """Paired policy-vs-fixed-rule differences over the resplits, and the
    LTT(alpha=0.10) == tuned-uncertified(FMR<=0.05) identity check, derived
    from results/r1_ed per-split rows (no refit, no recalibration)."""
    d = json.loads((RES / "r1_ed" / "result.json").read_text())
    ps = [p for p in d["per_split"] if p["split_seed"] in splits]
    fx = "routed_mid|fixed60|-"

    def val(p, k, m):
        r = p["policies"][k]
        r = r.get("test", r)
        v = r.get(m)
        return np.nan if v is None else float(v)
    keys = [k for k in ps[0]["policies"] if k != fx]
    paired = {}
    for k in keys:
        out = {}
        for m, better_low in (("miss_rate", True), ("fmr_lp", True),
                              ("lead_mean", False), ("frac_lead_gt_budget", False)):
            a = np.array([val(p, k, m) for p in ps]); b = np.array([val(p, fx, m) for p in ps])
            dd = a - b; ok = np.isfinite(dd)
            out[m] = {"diff": pcts(dd[ok]),
                      "n_policy_better": int(np.sum(dd[ok] < 0) if better_low else np.sum(dd[ok] > 0)),
                      "n_policy_worse": int(np.sum(dd[ok] > 0) if better_low else np.sum(dd[ok] < 0)),
                      "n_tied": int(np.sum(dd[ok] == 0)), "n": int(ok.sum())}
        paired[k] = out
    ident = {}
    for sc in ("rf", "routed_mid", "q25", "q50", "q75"):
        same = []
        for p in ps:
            a, b = p["policies"][f"{sc}|ltt|0.1"], p["policies"][f"{sc}|tuned|0.05"]
            same.append(a.get("lambda") == b.get("lambda"))
        ident[sc] = {"n_splits_identical_lambda": int(sum(same)), "n": len(same)}
    # routed midpoint (tuned, FMR<=0.05) vs raw q50 head (LTT 0.10): the routed
    # score equals the q50 head except where p_cens >= 0.90 (set to tau, no alarm)
    cmp_keys = ("lambda", "fmr_lp", "miss_rate", "n_caught", "lead_mean")
    rm = {"n": len(ps), "n_identical": {}, "differences": []}
    for k in cmp_keys:
        rm["n_identical"][k] = int(sum(
            p["policies"]["routed_mid|tuned|0.05"].get(k) == p["policies"]["q50|ltt|0.1"].get(k)
            for p in ps))
    for p in ps:
        a, b = p["policies"]["routed_mid|tuned|0.05"], p["policies"]["q50|ltt|0.1"]
        dk = {k: [a.get(k), b.get(k)] for k in cmp_keys if a.get(k) != b.get(k)}
        if dk:
            rm["differences"].append({"split_seed": p["split_seed"], **dk})
    save("ed_paired", {
        "routed_mid_tuned005_vs_q50_ltt010": rm,
        "item": "E-D paired comparisons vs the fixed 60-s rule",
        "reference_policy": fx,
        "difference": "policy minus fixed rule, per resplit; summaries over resplits",
        "paired": paired,
        "ltt010_equals_tuned005": ident,
        "ltt010_equals_tuned005_reason": "at n = 113 validation lightpaths the "
            "Clopper-Pearson 95% upper bound is <= 0.10 iff k <= 5, and k/n <= "
            "0.05 iff k <= 5; both walks use the same ascending grid and stop "
            "rule, so they select the same lambda",
        "cp_bound_n113": {str(k): float(stats.beta.ppf(0.95, k + 1, 113 - k)) for k in range(0, 8)},
        "cp_bound_n57": {str(k): float(stats.beta.ppf(0.95, k + 1, 57 - k)) for k in range(0, 4)},
    }, splits, "derived from results/r1_ed per-split rows")


# ======================= E-A follow-up: Mondrian LPB =========================
FAIL_CODES = (CLASS_CODE["edfa"], CLASS_CODE["nli"])


def run_lpb_mondrian(splits):
    """Checkpoint-2 request (2026-11-13): Mondrian version of the T2 lower
    bound. PRESPECIFIED before computing: bins per SAMPLE from the E-G random
    forest's predicted class (argmax of cls_proba; EDFA/NLI -> 'pred_failing',
    no-failure/ECL -> 'pred_stable'); same head, window, alpha, calibration
    draw (one trajectory per lightpath) as the pooled LPB; per bin the
    calibration score of a drawn trajectory is the max over its window samples
    in that bin, and trajectories with no window sample in the bin do not
    contribute. Guarantee per bin b (split conformal, bin membership a function
    of x): a test trajectory with >= 1 window sample in b has all of them
    covered with probability >= 1 - alpha. Split 42 only (the classifier is
    cached for split 42)."""
    D = load(42)
    V, T = D["val"], D["test"]
    cm = cal_mask(V)
    pooled = interval_methods(D)
    binv = np.isin(V["cls_proba"].argmax(-1), FAIL_CODES)
    bint = np.isin(T["cls_proba"].argmax(-1), FAIL_CODES)
    cen_t = T.y >= TAU
    out = {}
    for c0 in LPB_C0S:
        wv, wt = V.t <= TAU - c0, T.t <= TAU - c0
        s = V[f"lpb_{c0}"] - np.minimum(V.y, c0)
        q, ncal = {}, {}
        for name, b in (("pred_failing", binv), ("pred_stable", ~binv)):
            m = wv & b
            has = m[cm].any(1)
            sc = np.where(m, s, -np.inf)[cm].max(1)[has]
            q[name], _, ncal[name] = conformal_q(sc)
        qs = np.where(bint, q["pred_failing"], q["pred_stable"])
        L = np.clip(T[f"lpb_{c0}"] - qs, 0, c0)
        cov = np.where(cen_t, True, T.y >= L)
        mres = dict(lo=L, hi=np.full_like(L, np.inf), cov=cov, window=wt)
        pops = populations(T, wt)
        res = {"qhat": q, "n_calibration_trajectories": ncal,
               "ii_failing_prefailure": summarize(T, mres, pops["ii_failing_prefailure"]),
               "i_all_samples": summarize(T, mres, pops["i_all_samples"])}
        # guaranteed event per bin, with lightpath-clustered CI
        for name, b in (("pred_failing", bint), ("pred_stable", ~bint)):
            m = wt & b
            has = m.any(1)
            ok = (~m | cov).all(1)
            num = np.zeros(T.n_lp); den = np.zeros(T.n_lp)
            np.add.at(num, T.lp_idx[has], ok[has]); np.add.at(den, T.lp_idx[has], 1)
            res[f"guaranteed_event_{name}"] = {
                "event": f"all window samples of the trajectory in bin {name} covered",
                "n_trajectories": int(has.sum()),
                "n_true_failing_among_them": int((has & T.fail).sum()),
                "coverage": float(ok[has].mean()),
                "coverage_ci95_lightpath_clustered": cluster_boot(num, den),
                "coverage_true_failing_only": float(ok[has & T.fail].mean())}
        # pooled LPB on the same events, for comparison
        P = pooled[f"lpb_T2_c0_{c0}"]
        res["pooled_lpb_same_split"] = {
            "ii_failing_prefailure": summarize(T, P, pops["ii_failing_prefailure"]),
            "trajectory_event_all_test": summarize(T, P, pops["i_all_samples"])["all_timestep_traj_coverage"]}
        for name, b in (("pred_failing", bint),):
            m = wt & b; has = m.any(1); ok = (~m | P["cov"]).all(1)
            res["pooled_lpb_same_split"][f"event_{name}"] = float(ok[has].mean())
        out[f"c0_{c0}"] = res
    save("lpb_mondrian", {
        "item": "Mondrian (predicted-failing vs predicted-stable) T2 lower bound",
        "bins": "per sample, E-G random-forest predicted class; EDFA/NLI = pred_failing",
        "classifier_test_sample_accuracy": float(
            (T["cls_proba"].argmax(-1) == T.cls[:, None]).mean()),
        "alpha": ALPHA, "results": out}, [42],
        "one trajectory per calibration lightpath; per-bin trajectory-max "
        "score over window samples in the bin; alpha = 0.10")


ITEMS = {"ea": run_ea, "eb": run_eb, "ec": run_ec, "ed": run_ed,
         "ee": run_ee, "ef": run_ef, "eg": run_eg, "ei": run_ei,
         "ed_paired": run_ed_paired, "lpb_mondrian": run_lpb_mondrian}


def main():
    args = sys.argv[1:]
    only = [a for a in args if a.startswith("--splits=")]
    todo = [a for a in args if not a.startswith("--")] or ["all"]
    if todo == ["all"]:
        todo = list(ITEMS)
    sp = available_splits()
    if only:
        want = [int(x) for x in only[0].split("=")[1].split(",")]
        sp = [s for s in sp if s in want]
    print(f"[r1] caches available for {len(sp)} splits: {sp}")
    for it in todo:
        ITEMS[it](sp)


if __name__ == "__main__":
    main()
