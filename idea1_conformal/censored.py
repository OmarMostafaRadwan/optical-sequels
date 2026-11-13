"""Censoring-aware conformal treatments (plan §3.3) + risk-controlled actuation.

Treatment A — two-stage cap-aware routing (EMPIRICAL HEURISTIC; R1):
    Stage 1: binary RF classifier, p = P(censored).
    Stage 2: CQR fitted & calibrated on approaching (uncensored) samples only.
    Routing: p >= 0.90 -> [τ, τ]; p <= 0.10 -> CQR interval; otherwise
    [CQR lo, τ].
    No proved coverage: the conformal correction is computed on uncensored
    calibration samples only, and a truly failing sample routed to [τ, τ] is
    never covered (stage-1 validation error 0.1167, results/e1.5). R1 reports
    per-branch coverage (results/r1_eb) and a conformally calibrated routed rule
    A* (idea1_conformal/_r1_analyses.interval_methods), which is covered by the
    split-conformal guarantee.

Treatment B — interval-censored conformal:
    As implemented here, censored calibration labels are the interval [τ, ∞);
    the censored score is max(τ - hi, 0). R1 uses the corrected interval
    [τ - t, ∞) (score max(τ - t - hi, 0)); on this benchmark both give the same
    conformal quantile and coverage (results/r1_ea).

Actuation — gate λ calibration:
    The gate alarms when a score g(x_t) < λ for `PERSISTENCE` consecutive
    polls. λ̂ is chosen by an ascending fixed-sequence walk over a λ grid that
    stops at the first λ failing the criterion (LTT: Clopper–Pearson upper
    bound ≤ α_risk; CRC: (k+1)/(n+1) ≤ α_risk), with false migrations counted
    once per lightpath in the R1/E1.15 pipeline (_stageb.grid_from_fit).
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
def crc_lambda(upper_by_traj_val: dict, t_fail_val: dict,
               lam_grid: np.ndarray, alpha_risk: float = RISK_ALPHA,
               lightpath_of: dict | None = None, B: float = 1.0) -> dict:
    """Conformal Risk Control (CRC) threshold for the false-migration risk
    (E1.14 recovery experiment, v4).

    GUARANTEE SEMANTICS — state precisely, this is the entire point:
    CRC certifies the risk IN EXPECTATION,

        E[ L_{n+1}(lambda_hat) ] <= alpha_risk,

    where the expectation is over the JOINT draw of the n calibration
    lightpaths AND the test lightpath (all exchangeable), and lambda_hat is
    the data-dependent threshold below. It is NOT a high-probability bound:
    for any single calibration realization the deployed gate's true FMR may
    exceed alpha_risk; only the average over calibration+test draws is
    controlled. Contrast LTT (`calibrate_lambda`), which gives
    P(FMR(lambda_hat) <= alpha_risk) >= 1-delta via Clopper-Pearson — a
    strictly stronger per-deployment statement that needs far more
    calibration data (the v3 finding: n=113 lightpaths force lambda to
    10-40 and the gate is useless).

    DERIVATION (Conformal Risk Control, Angelopoulos, Bates, Fisch, Lei,
    Schuster — ICLR 2024; our ref angelopoulos2022crc — Theorem 1, adapted
    to a non-DEcreasing loss): let L_i(lambda) in [0, B] be the
    per-lightpath false-migration indicator (B = 1), monotone
    non-decreasing in lambda (a larger lambda makes the gate fire more
    easily; alarm occurrence is monotone in lambda under the persistence
    filter, hence so is the any-stable-sibling union). With
    R_hat_n(lambda) = (1/n) sum_i L_i(lambda), choose

        lambda_hat = max{ lambda in grid :
                          (n * R_hat_n(lambda) + B) / (n + 1) <= alpha_risk }
                   = max{ lambda in grid : (k + B) / (n + 1) <= alpha_risk },

    k = number of false-migration lightpaths at lambda. Exchangeability of
    L_1..L_{n+1} plus the worst-case bound L_{n+1} <= B on the held-out unit
    gives E[L_{n+1}(lambda_hat)] <= alpha_risk (the +B/(n+1) term IS the
    finite-sample correction). Rearranged with B = 1 this is the

        R_hat_n(lambda) <= alpha_risk - (1 - alpha_risk)/n

    form. Feasibility requires alpha_risk >= (1-alpha_risk)/n, i.e.
    n >= (1-alpha_risk)/alpha_risk — equivalently (k+B)/(n+1) <= alpha_risk
    at k = 0, i.e. n >= 1/alpha_risk - 1. For alpha_risk = 0.01 that is
    n >= 99 (NOT n > 99: at n = 99, 1/(99+1) = 0.01 <= 0.01 exactly, and
    floor(0.01*(99+1)) - 1 = 0 tolerated violations — verified numerically,
    2026-08-25 cosmetic pass). So the 113 validation lightpaths CAN in
    principle certify 0.01 under CRC (needs k = 0), where LTT's floor
    1-delta^(1/n) = 0.026 never could (that needs n >= 299, not 298:
    1-0.05^(1/298) = 0.010002 > 0.01).
    Tolerated false migrations at n = 113: k <= 10 (alpha 0.10),
    k <= 4 (0.05), k = 0 (0.01) — versus LTT's k <= ~5 / ~1 / infeasible.

    The empirical risk is monotone in lambda, so the ascending
    stop-at-first-violation walk returns the grid maximum. If even the
    smallest grid lambda violates, certified=False — operationally CRC
    degenerates to the never-alarm gate (FMR 0, misses everything);
    reported plainly, never a fabricated pick.

    Counting unit per `fm_counts`: with `lightpath_of`, one Bernoulli per
    validation lightpath (alarm on ANY stable sibling) — the v3 protocol.
    """
    best, n = None, None
    for lam in np.sort(lam_grid):          # ascending; FMR monotone ↑ in λ
        alarms = simulate_alarms(upper_by_traj_val, lam)
        k, n = fm_counts(alarms, t_fail_val, lightpath_of)
        if (k + B) / (n + 1) <= alpha_risk:
            best = {"lambda": float(lam), "fmr_val": k / n,
                    "k_val": int(k), "certified": True,
                    "crc_lhs": (k + B) / (n + 1)}
        else:
            break
    if best is None:
        best = {"lambda": None, "fmr_val": None, "k_val": None,
                "certified": False}
    best["n_units"] = n
    best["crc_empirical_threshold"] = (
        alpha_risk - (B - alpha_risk) / n if n else None)
    best["guarantee"] = ("E[FMR] <= alpha_risk, expectation over joint "
                         "calibration+test draw; NOT high-probability")
    best["level"] = "lightpath" if lightpath_of is not None else "trajectory"
    return best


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
