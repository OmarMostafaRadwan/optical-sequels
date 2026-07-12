"""Conformal machinery (plan §3.3). Hand-rolled by design — ~150 lines we can
defend line-by-line beats a black-box dependency (plan §3.8, week 2 note).
MAPIE can be added later as a cross-check on Omar's machine.

Implements:
  * SplitConformal        — absolute-residual scores, sample- OR trajectory-level
                            calibration (E1.2 vs E1.3)
  * CQR                   — conformalized quantile regression (E1.4), XGBoost
                            (objective='reg:quantileerror', CUDA) learners
  * MondrianWrapper       — per-class calibration on top of any of the above (E1.6)

CQR's quantile learners were swapped from sklearn GradientBoostingRegressor to
XGBoost/CUDA on 2026-07-11 for speed (~313x on this dataset; see HANDOFF_STATE.md)
— same quantile levels, same trajectory-level calibration, same seeds. Conformal
coverage validity is engine-agnostic (the guarantee comes from calibration, not
the learner); learner quality only affects interval WIDTH (efficiency), which
is why this swap doesn't touch anything downstream of `fit`.
"""
from __future__ import annotations
import numpy as np
from xgboost import XGBRegressor


CAL_DRAW_SEED = 42


def one_per_lightpath_mask(tids, lightpath_ids, seed: int = CAL_DRAW_SEED):
    """Sample-level boolean mask keeping ONE trajectory per lightpath (seeded).

    Concern-3 remediation (2026-07-12): sibling trajectories within a
    lightpath quadruple share static plant, so trajectory-level calibration
    scores are dependent within quadruples even under the grouped split.
    Drawing one trajectory per calibration lightpath restores i.i.d. scores
    across lightpaths — the PRIMARY calibration protocol. (All-trajectory
    calibration is reported alongside as a robustness variant.)

    Deterministic: groups are visited in sorted order with a fixed-seed
    generator, so the draw is identical across runs and model seeds. When
    lightpath_ids == tids (synthetic data: no recurrence), the mask keeps
    everything and the protocol reduces to plain trajectory-level scoring.
    """
    tids = np.asarray(tids)
    lightpath_ids = np.asarray(lightpath_ids)
    ut, first = np.unique(tids, return_index=True)
    ug = lightpath_ids[first]
    rng = np.random.default_rng(seed)
    keep = [ut[ug == g][rng.integers((ug == g).sum())] for g in np.unique(ug)]
    return np.isin(tids, np.asarray(keep))


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1-alpha) quantile: ceil((n+1)(1-alpha))/n."""
    n = len(scores)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


class SplitConformal:
    """Symmetric interval around a fitted point model f̂."""

    def __init__(self, model, alpha: float, level: str = "trajectory"):
        assert level in ("sample", "trajectory")
        self.model, self.alpha, self.level = model, alpha, level
        self.qhat_ = None

    def calibrate(self, X_cal, y_cal, tids_cal=None):
        s = np.abs(np.asarray(y_cal, float) - self.model.predict(X_cal))
        if self.level == "trajectory":
            assert tids_cal is not None
            tids_cal = np.asarray(tids_cal)
            # one score per trajectory: the max residual (conservative choice;
            # guarantees exchangeability across i.i.d. trajectories and implies
            # per-timestep validity within covered trajectories)
            s = np.array([s[tids_cal == t].max() for t in np.unique(tids_cal)])
        self.qhat_ = _conformal_quantile(s, self.alpha)
        return self

    def predict_interval(self, X):
        p = self.model.predict(X)
        return p - self.qhat_, p + self.qhat_, p


class CQR:
    """Conformalized Quantile Regression (Romano et al. 2019)."""

    def __init__(self, alpha: float, seed: int = 0, level: str = "trajectory",
                 n_estimators: int = 200, max_depth: int = 4):
        self.alpha, self.level = alpha, level
        kw = dict(n_estimators=n_estimators, max_depth=max_depth,
                  learning_rate=0.05, subsample=0.9, random_state=seed,
                  tree_method="hist", device="cuda")
        self.lo_m = XGBRegressor(objective="reg:quantileerror",
                                 quantile_alpha=alpha / 2, **kw)
        self.hi_m = XGBRegressor(objective="reg:quantileerror",
                                 quantile_alpha=1 - alpha / 2, **kw)
        self.mid_m = XGBRegressor(objective="reg:quantileerror",
                                  quantile_alpha=0.5, **kw)
        self.qhat_ = None

    def fit(self, X, y):
        for m in (self.lo_m, self.hi_m, self.mid_m):
            m.fit(X, y)
        return self

    def calibrate(self, X_cal, y_cal, tids_cal=None):
        y_cal = np.asarray(y_cal, float)
        s = np.maximum(self.lo_m.predict(X_cal) - y_cal,
                       y_cal - self.hi_m.predict(X_cal))
        if self.level == "trajectory":
            tids_cal = np.asarray(tids_cal)
            s = np.array([s[tids_cal == t].max() for t in np.unique(tids_cal)])
        self.qhat_ = _conformal_quantile(s, self.alpha)
        return self

    def predict_interval(self, X):
        lo = self.lo_m.predict(X) - self.qhat_
        hi = self.hi_m.predict(X) + self.qhat_
        return lo, hi, self.mid_m.predict(X)


class MondrianWrapper:
    """Per-class calibration: clones a fitted conformal object per class label.
    Guarantee becomes class-conditional (plan §3.3 treatment C)."""

    def __init__(self, base_factory):
        self.base_factory = base_factory   # () -> calibratable object w/ shared fit
        self.per_class = {}

    def calibrate(self, X_cal, y_cal, classes_cal, tids_cal=None):
        classes_cal = np.asarray(classes_cal)
        for c in np.unique(classes_cal):
            m = classes_cal == c
            obj = self.base_factory()
            obj.calibrate(np.asarray(X_cal)[m], np.asarray(y_cal)[m],
                          None if tids_cal is None else np.asarray(tids_cal)[m])
            self.per_class[c] = obj
        return self

    def predict_interval(self, X, classes):
        classes = np.asarray(classes)
        n = len(classes)
        lo = np.empty(n); hi = np.empty(n); mid = np.empty(n)
        for c, obj in self.per_class.items():
            m = classes == c
            if m.any():
                lo[m], hi[m], mid[m] = obj.predict_interval(np.asarray(X)[m])
        return lo, hi, mid
