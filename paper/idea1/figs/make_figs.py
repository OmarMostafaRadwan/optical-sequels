"""Generate paper figures F1-F7 (plan §3.5, updated set) as vector PDFs.

Every cited number is read from the FROZEN results/ JSONs (results-freeze-v1).
The only computed artifact is F2's per-trajectory illustration data
(deterministic: seed 0, frozen split, gate λ and q̂_side READ from
results/e1.8b/result.json) — stored under figs/data/ and contributing no
cited numbers. Run from repo root: python paper/idea1/figs/make_figs.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
FIGS = Path(__file__).resolve().parent
DATA = FIGS / "data"
DATA.mkdir(exist_ok=True)

# ---- consistent style (Okabe-Ito, spare axes) --------------------------------
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "figure.constrained_layout.use": True,
})
CLS = {"edfa": "#0072B2", "nli": "#D55E00", "ecl": "#009E73",
       "no_failure": "#999999"}
ACCENT, NEUTRAL = "#CC79A7", "#56B4E9"


def load(exp):
    return json.loads((RES / exp / "result.json").read_text())


# ---- F1: coverage calibration diagonal ---------------------------------------
def f1():
    e2, e3, e4 = load("e1.2"), load("e1.3"), load("e1.4")
    pts = [("sample-level SC (E1.2)", e2["coverage_mean_ci"][0], ACCENT, "v"),
           ("trajectory-level SC (E1.3)", e3["coverage_mean_ci"][0], NEUTRAL, "^"),
           ("CQR (E1.4)", e4["coverage_mean_ci"][0], CLS["edfa"], "o")]
    fig, ax = plt.subplots(figsize=(3.5, 3.3))
    ax.plot([0.85, 1.0], [0.85, 1.0], "k--", lw=0.8, label="ideal (nominal = empirical)")
    for name, cov, c, m in pts:
        ax.scatter(0.90, cov, s=45, color=c, marker=m, zorder=3, label=f"{name}: {cov:.4f}")
    ax.axvline(0.90, color="k", lw=0.5, alpha=0.3)
    ax.annotate("under-coverage\n(no guarantee under dependence)",
                xy=(0.902, pts[0][1]), xytext=(0.935, 0.873),
                arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=7.5)
    ax.set_xlabel("nominal coverage 1−α")
    ax.set_ylabel("empirical test coverage")
    ax.set_xlim(0.85, 1.005); ax.set_ylim(0.85, 1.005)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(FIGS / "F1_calibration_diagonal.pdf")
    plt.close(fig)


# ---- F3: width / bounds vs TTF (restyle of width_by_ttf) ---------------------
def f3():
    w = load("width_by_ttf")
    edges = np.asarray(w["curves"]["edfa"]["bin_edges"])
    centers = (edges[:-1] + edges[1:]) / 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for cls in ("edfa", "nli"):
        cv = w["curves"][cls]
        ax1.plot(centers, cv["mean_width"], marker="o", ms=4, color=CLS[cls], label=cls.upper())
        ax2.plot(centers, cv["mean_lo"], marker="v", ms=4, ls="--", color=CLS[cls],
                 label=f"{cls.upper()} lower bound")
        ax2.plot(centers, cv["mean_hi"], marker="^", ms=4, color=CLS[cls],
                 label=f"{cls.upper()} upper bound", alpha=0.55)
    for ax in (ax1, ax2):
        ax.set_xscale("log"); ax.grid(alpha=0.3, lw=0.5)
        ax.set_xlabel("true time-until-failure (s)")
    ax1.set_ylabel("mean clipped CQR width (s)")
    ax2.set_ylabel("mean clipped bound (s)")
    ax2.annotate("upper bound pinned at τ = 900 s", xy=(centers[3], 900),
                 xytext=(centers[1], 640), fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", lw=0.7))
    ax1.legend(frameon=False); ax2.legend(frameon=False, loc="center right")
    fig.savefig(FIGS / "F3_width_bounds_vs_ttf.pdf")
    plt.close(fig)


# ---- F4: Mondrian per-class coverage + clipped width bars --------------------
def f4():
    e6 = load("e1.6")
    classes = ["no_failure", "ecl", "edfa", "nli"]
    cov = [e6["by_class"][c]["coverage"] for c in classes]
    wid = [e6["by_class_clipped"][c]["mean_width"] for c in classes]
    x = np.arange(len(classes))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax1.bar(x, cov, color=[CLS[c] for c in classes], width=0.62)
    ax1.axhline(0.90, color="k", ls="--", lw=0.8)
    ax1.text(2.98, 0.905, "target 1−α = 0.90", fontsize=7.5, ha="right")
    ax1.set_ylim(0.85, 1.01); ax1.set_ylabel("per-class coverage")
    ax2.bar(x, wid, color=[CLS[c] for c in classes], width=0.62)
    ax2.set_ylabel("mean clipped width (s)")
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", "-") for c in classes], fontsize=8)
    for xi, v in zip(x, cov):
        ax1.text(xi, v + 0.002, f"{v:.3f}", ha="center", fontsize=7)
    for xi, v in zip(x, wid):
        ax2.text(xi, v + 8, f"{v:.0f}", ha="center", fontsize=7)
    fig.savefig(FIGS / "F4_mondrian_by_class.pdf")
    plt.close(fig)


# ---- F5: the conservatism frontier (broken x-axis + swept fixed-rule curve) --
def f5():
    e10, e13 = load("e1.10"), load("e1.13")
    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(4.9, 3.4), sharey=True,
        gridspec_kw={"width_ratios": [4, 1], "wspace": 0.06})
    curve = [c for c in e13["curve"] if c["n_caught"] > 0]
    cm = [c["miss"] for c in curve]; cl = [c["lead_mean"] for c in curve]
    for ax in (axL, axR):
        ax.plot(cm, cl, color=ACCENT, lw=0.9, alpha=0.75, zorder=1,
                marker=".", ms=2.5,
                label="fixed rule, swept threshold (uncertified)")
    seen_alpha = {0.01: "s", 0.05: "o", 0.10: "D"}
    offsets = {(0.25, 0.10): (-8, 8, "right"), (0.50, 0.10): (6, -13, "left"),
               (0.75, 0.10): (7, 1, "left"), (0.25, 0.05): (5, 5, "left"),
               (0.50, 0.05): (4, -13, "left"), (0.75, 0.05): (-4, 9, "right"),
               (0.75, 0.01): (-2, 10, "right")}
    for r in e10["rows"]:
        if not r.get("certifiable"):
            continue
        outlier = r["miss_rate"] > 0.3
        ax = axR if outlier else axL
        ax.scatter(r["miss_rate"], r["lead_mean"], s=52, zorder=3,
                   marker=seen_alpha[r["alpha_risk"]], color=CLS["edfa"],
                   edgecolor="white", lw=0.5)
        dx, dy, ha = offsets[(r["gate_q"], r["alpha_risk"])]
        ax.annotate(f"q={r['gate_q']:.2f}, α={r['alpha_risk']:.2f}",
                    (r["miss_rate"], r["lead_mean"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=6.6, ha=ha)
    fr = e10["fixed_rule_reference"]
    axL.scatter(fr["miss_rate"], fr["lead_mean"], s=80, marker="X",
                color=ACCENT, zorder=4)
    axL.annotate("fixed 60-s rule", (fr["miss_rate"], fr["lead_mean"]),
                 textcoords="offset points", xytext=(9, 7), fontsize=7,
                 color=ACCENT)
    # broken-axis cosmetics; y capped to the operationally relevant region
    # (the sweep continues to ~525 s lead at uncertified FMR >0.2, off-plot)
    axL.set_ylim(0, 145)
    axL.set_xlim(0.05, 0.24); axR.set_xlim(0.62, 0.78)
    axL.spines.right.set_visible(False)
    axR.spines.left.set_visible(False)
    axR.tick_params(left=False)
    d = 0.6
    kw = dict(marker=[(-1, -d), (1, d)], markersize=9, linestyle="none",
              color="k", mec="k", mew=1, clip_on=False)
    axL.plot([1, 1], [0, 1], transform=axL.transAxes, **kw)
    axR.plot([0, 0], [0, 1], transform=axR.transAxes, **kw)
    axL.set_xlabel("miss rate (test)")
    axL.xaxis.set_label_coords(0.62, -0.12)
    axL.set_ylabel("mean lead time (s, test)")
    axL.grid(alpha=0.3, lw=0.5); axR.grid(alpha=0.3, lw=0.5)
    axL.legend(loc="upper right", fontsize=6.6, frameon=False)
    fig.savefig(FIGS / "F5_frontier.pdf")
    plt.close(fig)


# ---- F6: guaranteed lead-time distributions (summary-stat rendering) ---------
def f6():
    e8, e8b = load("e1.8"), load("e1.8b")
    rows = [("naive symmetric bound\n(E1.8, q=0.50, α_risk=0.05)",
             dict(p5=0.0, median=0.0, mean=0.0, p95=0.0), 0.0)]
    for c in e8b["cells"]:
        if not c.get("certifiable"):
            continue                        # lightpath-level LTT: thin cells
        lb = c["test_alarm_moment"]["LB"]
        rows.append((f"alarm-moment LB\nq={c['gate_q']:.2f}, α_risk={c['alpha_risk']:.2f}",
                     lb, c["test_alarm_moment"]["frac_LB_gt_budget_caught_only"]))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, (name, lb, frac) in enumerate(rows):
        y = len(rows) - 1 - i
        color = ACCENT if i == 0 else CLS["edfa"]
        ax.plot([lb["p5"], lb["p95"]], [y, y], lw=3, color=color, alpha=0.45,
                solid_capstyle="butt")
        ax.scatter(lb["median"], y, s=42, color=color, zorder=3, marker="|", lw=2.4)
        ax.scatter(lb["mean"], y, s=30, color=color, zorder=3, marker="o")
        txt = "all mass at 0 s" if i == 0 else f"{frac*100:.1f}% of caught > budget"
        ax.text(28.6, y, txt, va="center", fontsize=7.4)
    ax.axvline(6.7, color="k", ls="--", lw=0.9)
    ax.text(6.7, len(rows) - 0.45, " 6.7 s IaC budget", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=7.3)
    ax.set_xlabel("guaranteed minimum remaining time at alarm (s)\n"
                  "[band p5–p95, | median, ● mean]")
    ax.set_xlim(-0.8, 40)
    fig.savefig(FIGS / "F6_guaranteed_lead.pdf")
    plt.close(fig)


# ---- F7: shift degradation bars ----------------------------------------------
def f7():
    e9 = load("e1.9")
    cells = [("benchmark\nin-domain", "real_in_domain"), ("benchmark → synth", "real_to_synth"),
             ("synth\nin-domain", "synth_in_domain"), ("synth → benchmark", "synth_to_real")]
    layers = [("raw", "raw", CLS["edfa"]),
              ("clipped to τ_eval", "clipped_to_tau_eval", NEUTRAL),
              ("approaching-only", "approaching_only_raw", "#E69F00")]
    x = np.arange(len(cells)); wdt = 0.26
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    for j, (lab, key, col) in enumerate(layers):
        vals = [e9[k][key]["coverage"] for _, k in cells]
        ax.bar(x + (j - 1) * wdt, vals, wdt, color=col, label=lab)
        for xi, v in zip(x + (j - 1) * wdt, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.4)
    ax.axhline(0.90, color="k", ls="--", lw=0.8)
    ax.text(3.35, 0.915, "target 0.90", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels([c for c, _ in cells], fontsize=8)
    ax.set_ylabel("empirical coverage"); ax.set_ylim(0, 1.09)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    fig.savefig(FIGS / "F7_shift_degradation.pdf")
    plt.close(fig)


# ---- F2: interval fan on one real EDFA test trajectory -----------------------
def f2():
    """Deterministic regeneration (seed 0, frozen split); λ and q̂_side are READ
    from the frozen e1.8b JSON (recommended cell q=0.25, α_risk=0.10)."""
    cache = DATA / "fan_edfa_trajectory.json"
    if not cache.exists():
        from xgboost import XGBRegressor
        from idea1_conformal.experiments import prepare, Xy
        from idea1_conformal.censored import simulate_alarms
        from common.data_loader import load_real

        e8b = load("e1.8b")
        cell = next((c for c in e8b["cells"] if c["gate_q"] == 0.25
                     and c["alpha_risk"] == 0.10 and c.get("certifiable")), None)
        if cell is None:
            # concern-3 grouped split: the recommended cell is no longer
            # certifiable and every certifiable cell's alarm-moment lower
            # bound is vacuous (frac caught > budget = 0). The fan plot's
            # premise (a guaranteed region clearing the 6.7 s budget) no
            # longer holds, so regenerating it would misrepresent the result.
            # Skip until the actuation section is rescoped (see
            # FROZEN_NUMBERS_v3.md / SESSION_v3_TRAINING_OUTPUTS.md).
            print("[figs] F2 SKIPPED — recommended cell (q=0.25, a_risk=0.10) "
                  "not certifiable on the grouped split; alarm-moment bound "
                  "vacuous. Superseded pending actuation rescope.",
                  file=sys.stderr)
            return
        lam, qhat_side = cell["lambda_V1"], cell["qhat_side"]

        env = prepare()
        assert env["is_real"]
        tau = env["tau"]
        Xtr, ytr = Xy(env["train"])
        appr = ~env["train"]["censored"].to_numpy()
        kw = dict(n_estimators=200, max_depth=4, learning_rate=0.05,
                  subsample=0.9, random_state=0, tree_method="hist", device="cuda")
        heads = {}
        for name, qa in (("lo", 0.05), ("gate25", 0.25), ("med", 0.50)):
            m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=qa, **kw)
            m.fit(np.asarray(Xtr)[appr], np.asarray(ytr, float)[appr])
            heads[name] = m

        test = env["test"]
        Xte, yte = Xy(test)
        gate = np.clip(heads["gate25"].predict(Xte), 0, tau)
        tids = test["trajectory_id"].to_numpy(); ts = test["t"].to_numpy()
        series = {int(t): (ts[tids == t], gate[tids == t]) for t in np.unique(tids)}
        alarms = simulate_alarms(series, lam)
        tfm = test.groupby("trajectory_id")["t_fail"].first().to_dict()
        cls = test.groupby("trajectory_id")["class"].first().to_dict()
        caught = {t: a for t, a in alarms.items()
                  if cls[t] == "edfa" and not np.isnan(tfm[t]) and a is not None
                  and a < tfm[t]}
        leads = {t: tfm[t] - a for t, a in caught.items()}
        med = float(np.median(list(leads.values())))
        tid = min(sorted(leads), key=lambda t: (abs(leads[t] - med), t))

        m = tids == tid
        lo = heads["lo"].predict(Xte[m])
        lb = np.maximum(lo - qhat_side, 0.0)
        osnr = (load_real().query("trajectory_id == @tid")
                .set_index("t")["osnr"].reindex(ts[m]).to_numpy())
        cache.write_text(json.dumps({
            "tid": int(tid), "lambda_V1": lam, "qhat_side": qhat_side,
            "alarm_t": int(caught[tid]), "t_fail": float(tfm[tid]),
            "t": ts[m].tolist(), "osnr": osnr.tolist(),
            "y_true": yte[m].tolist(),
            "median_pred": np.clip(heads["med"].predict(Xte[m]), 0, tau).tolist(),
            "gate25": gate[m].tolist(), "lb": lb.tolist(), "tau": tau}))

    d = json.loads(cache.read_text())
    t = np.asarray(d["t"]); tau = d["tau"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 4.4), sharex=True)
    ax1.plot(t, d["osnr"], color=CLS["edfa"], lw=0.9)
    ax1.axhline(15.0, color="k", ls="--", lw=0.8)
    ax1.text(t[8], 15.35, "15 dB hard threshold", fontsize=7.3)
    ax1.set_ylabel("OSNR (dB)")
    ax2.fill_between(t, d["lb"], tau, color=CLS["edfa"], alpha=0.14,
                     label="guaranteed region [LB, τ)")
    ax2.plot(t, d["y_true"], "k", lw=1.0, label="true TTF")
    ax2.plot(t, d["median_pred"], color=NEUTRAL, lw=1.0, label="median prediction")
    ax2.plot(t, d["lb"], color=ACCENT, lw=1.2,
             label="one-sided conformal LB (E1.8b)")
    for ax in (ax1, ax2):
        ax.axvline(d["alarm_t"], color=ACCENT, ls=":", lw=1.1)
        ax.axvline(d["t_fail"], color="k", ls=":", lw=0.9)
    ia = int(np.where(t == d["alarm_t"])[0][0])
    ax2.annotate(f"alarm (λ={d['lambda_V1']:.0f} gate)\nLB = {d['lb'][ia]:.1f} s "
                 f"> 6.7 s budget\ntrue lead = {d['t_fail'] - d['alarm_t']:.0f} s",
                 xy=(d["alarm_t"], d["lb"][ia]), xytext=(t[12], tau * 0.55),
                 fontsize=7.3, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax1.text(d["t_fail"] + 6, ax1.get_ylim()[1] * 0.93, "failure", fontsize=7.3)
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("time-to-failure (s)")
    ax2.set_ylim(0, tau * 1.03)
    ax2.legend(frameon=False, fontsize=7, loc="upper right")
    fig.savefig(FIGS / "F2_fan_edfa_trajectory.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (f1, f3, f4, f5, f6, f7, f2):   # F2 last (slow: env + GPU fits)
        print(f"[figs] {fn.__name__}", file=sys.stderr, flush=True)
        fn()
    print("[figs] done", file=sys.stderr)
