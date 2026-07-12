"""Metrics for Idea 1 (plan §3.4): point-prediction, conformal, and actuation."""
from __future__ import annotations
import numpy as np
from scipy import stats


# ---------- point ----------
def point_metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = yhat - y
    ss = np.sum((y - y.mean()) ** 2)
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "r2": float(1 - np.sum(err ** 2) / ss) if ss > 0 else float("nan"),
        "n": int(len(y)),
    }


def ci95(values) -> tuple[float, float, float]:
    """mean, lo, hi across seeds (t-distribution), matching predecessor protocol."""
    v = np.asarray(values, float)
    m = v.mean()
    if len(v) < 2:
        return float(m), float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(m), float(m - h), float(m + h)


# ---------- conformal ----------
def coverage_width(y, lo, hi) -> dict:
    y, lo, hi = map(lambda a: np.asarray(a, float), (y, lo, hi))
    inside = (y >= lo) & (y <= hi)
    return {
        "coverage": float(inside.mean()),
        "mean_width": float((hi - lo).mean()),
        "median_width": float(np.median(hi - lo)),
        "n": int(len(y)),
    }


def coverage_by_group(y, lo, hi, groups) -> dict:
    out = {}
    groups = np.asarray(groups)
    for g in np.unique(groups):
        m = groups == g
        out[str(g)] = coverage_width(np.asarray(y)[m], np.asarray(lo)[m],
                                     np.asarray(hi)[m])
    return out


# ---------- actuation (trajectory level) ----------
def actuation_metrics(alarm_t: dict, t_fail: dict, iac_budget_s: float = 6.7) -> dict:
    """alarm_t: tid -> alarm timestep or None. t_fail: tid -> failure timestep
    or NaN. Returns FMR, miss rate, lead-time stats, and the fraction of caught
    failures whose lead time exceeds the IaC budget."""
    fm = miss = caught = 0
    leads = []
    n_fail = n_stable = 0
    for tid, tf in t_fail.items():
        a = alarm_t.get(tid)
        if np.isnan(tf):
            n_stable += 1
            if a is not None:
                fm += 1
        else:
            n_fail += 1
            if a is None or a >= tf:
                miss += 1
            else:
                caught += 1
                leads.append(tf - a)
    leads = np.asarray(leads, float)
    return {
        "false_migration_rate": fm / max(n_stable, 1),
        "miss_rate": miss / max(n_fail, 1),
        "n_caught": caught,
        "lead_mean": float(leads.mean()) if len(leads) else float("nan"),
        "lead_p5": float(np.percentile(leads, 5)) if len(leads) else float("nan"),
        "frac_lead_gt_budget": float((leads > iac_budget_s).mean()) if len(leads) else float("nan"),
    }
