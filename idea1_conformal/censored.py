"""Censoring-aware conformal treatments (plan §3.3) + risk-controlled actuation.

Treatment A — two-stage cap-aware CQR:
    Stage 1: binary RF classifier censored-vs-approaching.
    Stage 2: CQR fitted & calibrated on approaching samples only.
    Censored-predicted samples get the degenerate interval [τ, τ].
    Guarantee: coverage conditional on correct stage-1 routing; stage-1 error
    is reported alongside (it is near-zero for tree models on this benchmark —
    predecessor Table III shows ECL/no-failure MAE ≈ 0).

Treatment B — conservative interval-censored conformal:
    Censored calibration labels are the interval [τ, ∞). A prediction interval
    "covers" an interval-censored label iff hi >= τ. Scores for censored points
    use s = lo_pred - τ clipped at 0 (violation only if the interval sits wholly
    below τ). This is a conservative one-sided treatment; positioning against
    conformalized-survival literature happens in the paper's Related Work.

Actuation — CRC/LTT-style calibration of the gate λ (plan §3.3):
    Rule A_λ: migrate at first t where UPPER bound of C(x_t) < λ for
    `PERSISTENCE` consecutive polls. λ̂ = largest λ whose empirical false-
    migration rate on validation trajectories, with a binomial upper confidence
    bound, stays ≤ α_risk (Learn-then-Test over a 1-D monotone λ grid).
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from scipy import stats
from common.config import PERSISTENCE, RISK_ALPHA
from .conformal import CQR, _conformal_quantile


class TwoStageCQR:
    def __init__(self, tau: float, alpha: float, seed: int = 0,
                 level: str = "trajectory", **cqr_kw):
        self.tau, self.alpha = tau, alpha
        self.clf = RandomForestClassifier(n_estimators=150, max_depth=12,
                                          min_samples_leaf=4, random_state=seed,
                                          n_jobs=-1)
        self.cqr = CQR(alpha=alpha, seed=seed, level=level, **cqr_kw)

    def fit(self, X, y, censored):
        censored = np.asarray(censored, bool)
        self.clf.fit(X, censored)
        m = ~censored
        self.cqr.fit(np.asarray(X)[m], np.asarray(y, float)[m])
        return self

    def calibrate(self, X_cal, y_cal, censored_cal, tids_cal=None):
        censored_cal = np.asarray(censored_cal, bool)
        m = ~censored_cal
        self.cqr.calibrate(np.asarray(X_cal)[m], np.asarray(y_cal, float)[m],
                           None if tids_cal is None else np.asarray(tids_cal)[m])
        self.stage1_val_err_ = float(
            (self.clf.predict(X_cal) != censored_cal).mean())
        return self

    HI_THRESH = 0.90   # confident-censored  -> [tau, tau]
    LO_THRESH = 0.10   # confident-approaching -> CQR interval (clipped to tau)
    # ambiguous          -> [cqr_lo, tau]  (upper end inflated to the cap, so a
    #                       censored truth y=tau remains covered)

    def predict_interval(self, X):
        X = np.asarray(X)
        p_cens = self.clf.predict_proba(X)[:, list(self.clf.classes_).index(True)]
        lo = np.full(len(X), float(self.tau))
        hi = np.full(len(X), float(self.tau))
        mid = np.full(len(X), float(self.tau))
        m = p_cens < self.HI_THRESH          # everything not confidently censored
        if m.any():
            l, h, mm = self.cqr.predict_interval(X[m])
            lo[m] = np.clip(l, 0, self.tau)
            mid[m] = np.clip(mm, 0, self.tau)
            conf_appr = p_cens[m] <= self.LO_THRESH
            h = np.clip(h, 0, self.tau)
            h[~conf_appr] = self.tau         # ambiguous: cap upper at tau
            hi[m] = h
        return lo, hi, mid, p_cens >= self.HI_THRESH, p_cens


class IntervalCensoredCQR(CQR):
    """Treatment B: overrides calibration scores for censored points."""

    def calibrate(self, X_cal, y_cal, censored_cal, tau, tids_cal=None):
        y_cal = np.asarray(y_cal, float)
        censored_cal = np.asarray(censored_cal, bool)
        lo_p = self.lo_m.predict(X_cal)
        hi_p = self.hi_m.predict(X_cal)
        s = np.maximum(lo_p - y_cal, y_cal - hi_p)
        # censored: label is [tau, inf); violation only if hi < tau
        s[censored_cal] = np.maximum(tau - hi_p[censored_cal], 0.0)
        if self.level == "trajectory":
            tids_cal = np.asarray(tids_cal)
            s = np.array([s[tids_cal == t].max() for t in np.unique(tids_cal)])
        self.qhat_ = _conformal_quantile(s, self.alpha)
        return self


# --------------------------- actuation ---------------------------------------
def simulate_alarms(upper_by_traj: dict, lam: float,
                    persistence: int = PERSISTENCE) -> dict:
    """upper_by_traj: tid -> (t_array, upper_bound_array), pre-failure samples
    only. Returns tid -> alarm timestep (first of the persistent run) or None."""
    alarms = {}
    for tid, (ts, ub) in upper_by_traj.items():
        run = 0; alarm = None
        for t, u in zip(ts, ub):
            run = run + 1 if u < lam else 0
            if run >= persistence:
                alarm = t
                break
        alarms[tid] = alarm
    return alarms


def fm_counts(alarms: dict, t_fail: dict, lightpath_of: dict | None = None
              ) -> tuple[int, int]:
    """False-migration count k and Bernoulli count n.

    lightpath_of None (legacy, pre-remediation): one Bernoulli per STABLE
    trajectory. With lightpath_of (tid -> lightpath id; concern-3 fix): one
    Bernoulli per LIGHTPATH, loss = 1{alarm fired on ANY of its stable-class
    sibling trajectories} — sibling trajectories share plant and are not
    independent Bernoullis, so n is the number of lightpaths. Lightpaths with
    no stable sibling contribute a structural 0 (their loss cannot fire),
    keeping the certified quantity 'P(false migration per lightpath)'."""
    if lightpath_of is None:
        stable = [t for t, tf in t_fail.items() if np.isnan(tf)]
        k = sum(alarms.get(t) is not None for t in stable)
        return k, len(stable)
    groups: dict = {}
    for t in t_fail:
        groups.setdefault(lightpath_of[t], []).append(t)
    k = sum(
        any(np.isnan(t_fail[t]) and alarms.get(t) is not None for t in ts)
        for ts in groups.values())
    return k, len(groups)


def calibrate_lambda(upper_by_traj_val: dict, t_fail_val: dict,
                     lam_grid: np.ndarray, alpha_risk: float = RISK_ALPHA,
                     delta: float = 0.05, lightpath_of: dict | None = None) -> dict:
    """LTT over monotone 1-D grid: pick the largest λ whose false-migration
    rate on validation has a Clopper–Pearson upper bound ≤ alpha_risk at
    confidence 1-delta. Counting unit per `fm_counts`: stable trajectories
    (legacy) or lightpaths (concern-3 primary protocol)."""
    best = None
    n = None
    for lam in np.sort(lam_grid):          # ascending; FMR monotone ↑ in λ
        alarms = simulate_alarms(upper_by_traj_val, lam)
        k, n = fm_counts(alarms, t_fail_val, lightpath_of)
        ucb = stats.beta.ppf(1 - delta, k + 1, n - k) if k < n else 1.0
        if ucb <= alpha_risk:
            best = {"lambda": float(lam), "fmr_val": k / max(n, 1),
                    "fmr_ucb": float(ucb), "certified": True}
        else:
            break
    if best is None:   # even the smallest λ violates — no fabricated pick
        best = {"lambda": None, "fmr_val": None, "fmr_ucb": None,
                "certified": False}
    best["n_bernoulli"] = n
    best["level"] = "lightpath" if lightpath_of is not None else "trajectory"
    return best
