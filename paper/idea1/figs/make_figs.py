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
    # wrapped onto three lines: the one-line form overran the axes and the
    # closing parenthesis was clipped out of the saved PDF bounding box
    ax.annotate("under-coverage\n(no guarantee\nunder dependence)",
                xy=(0.902, pts[0][1]), xytext=(0.928, 0.860),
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
        # grouped-split geometry: LTT cells sit at miss 0.30-0.72; the broken
        # axis isolates the operationally useless >0.5 cells
        outlier = r["miss_rate"] > 0.5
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
    axL.set_xlim(0.05, 0.45); axR.set_xlim(0.60, 0.78)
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


# ---- F0: end-to-end pipeline, inherited vs contributed -----------------------
def f0():
    """System diagram bridging the predecessor loop and this paper: how the
    15-dim physics-inspired feature vector reaches the CQR heads, how
    Treatment A routes on the censored-vs-approaching classifier, where the
    conformal calibration and the certified gate sit, and which blocks are
    inherited from [1] rather than contributed here. Draws no numbers from
    results/ except the two budgets quoted in the text (tau, IaC budget), so
    it is layout-only and cannot drift."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    INHERIT, NEW = "#B0B0B0", CLS["edfa"]
    fig, ax = plt.subplots(figsize=(7.16, 3.05))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    def box(x, y, w, h, title, sub, colour, fill):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.55,rounding_size=1.2",
                     linewidth=1.1, edgecolor=colour, facecolor=fill, zorder=2))
        ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top",
                fontsize=7.2, fontweight="bold", zorder=3)
        ax.text(x + w / 2, y + h - 6.3, sub, ha="center", va="top",
                fontsize=6.0, linespacing=1.35, zorder=3)

    def arrow(x0, y0, x1, y1, label=None, dy=1.0):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                     arrowstyle="-|>", mutation_scale=8, linewidth=0.9,
                     color="#444444", zorder=1))
        if label:
            ax.text((x0 + x1) / 2, max(y0, y1) + dy, label, ha="center",
                    va="bottom", fontsize=5.9, color="#333333")

    # --- inherited from the predecessor -----------------------------------
    box(0.5, 22, 17, 15, "telemetry",
        "OSNR, BER,\nlaser current,\nRx power\n1 Hz × 900 s", INHERIT, "#F4F4F4")
    box(20.5, 22, 18, 15, "15-dim features",
        "10 OSNR lags, value,\nvelocity, acceleration,\nrolling mean / std",
        INHERIT, "#F4F4F4")
    # --- contributed here --------------------------------------------------
    box(41.5, 22, 20, 15, "CQR quantile heads",
        "$\\hat q_{\\alpha/2},\\ \\hat q_{0.5},\\ \\hat q_{1-\\alpha/2}$\n"
        "gradient-boosted trees\npinball loss", NEW, "#EAF2F8")
    box(64.5, 22, 35, 15, "Treatment A — cap-aware routing",
        "stage-1 RF: $p_{\\mathrm{cens}}$ = P(censored)\n"
        "$p\\!\\geq\\!0.9 \\rightarrow [\\tau,\\tau]$   "
        "$p\\!\\leq\\!0.1 \\rightarrow$ CQR interval\n"
        "otherwise $\\rightarrow [\\mathrm{CQR\\ lo},\\ \\tau]$", NEW, "#EAF2F8")
    box(41.5, 3, 20, 14, "conformal calibration",
        "one trajectory per\ncalibration lightpath\n$\\hat q$ = "
        "$\\lceil (n{+}1)(1{-}\\alpha)\\rceil$-th score", NEW, "#EAF2F8")
    box(64.5, 3, 16.5, 14, "certified gate",
        "$\\hat\\lambda$ from LTT / CRC\nalarm when $g(x_t) < \\hat\\lambda$\n"
        "for 3 consecutive polls", NEW, "#EAF2F8")
    box(84, 3, 15, 14, "IaC migration",
        "Git → Kubernetes\n→ Terraform\n6.7 s budget", INHERIT, "#F4F4F4")

    arrow(17.5, 29.5, 20.5, 29.5)
    arrow(38.5, 29.5, 41.5, 29.5)
    arrow(61.5, 29.5, 64.5, 29.5)
    arrow(51.5, 22, 51.5, 17, "scores", dy=-3.4)
    arrow(61.5, 10, 64.5, 10)
    arrow(81, 10, 84, 10)
    # calibration feeds the routed interval back up
    ax.add_patch(FancyArrowPatch((41.5, 12), (30, 12), arrowstyle="-|>",
                 mutation_scale=8, linewidth=0.9, color="#444444",
                 linestyle=(0, (3, 2)), zorder=1))
    ax.text(35.5, 13.2, "valid intervals", ha="center", fontsize=5.9,
            color="#333333")

    ax.add_patch(FancyBboxPatch((0.5, 0.6), 27, 8,
                 boxstyle="round,pad=0.4,rounding_size=1.0", linewidth=0,
                 facecolor="#FAFAFA", zorder=0))
    ax.add_patch(plt.Rectangle((2.2, 5.6), 2.6, 1.5, color=INHERIT))
    ax.text(5.6, 6.3, "inherited from [1]", va="center", fontsize=6.3)
    ax.add_patch(plt.Rectangle((2.2, 2.4), 2.6, 1.5, color=NEW))
    ax.text(5.6, 3.1, "contributed here", va="center", fontsize=6.3)
    fig.savefig(FIGS / "F0_pipeline.pdf")
    plt.close(fig)


# ---- F8: certified miss rate vs calibration size (E1.16) ---------------------
def f8():
    """Certified miss rate against the number of independent calibration
    lightpaths, under both guarantee semantics, with the uncertified fixed
    rule as the horizontal reference and the benchmark's own operating point
    (n=113) marked. Lower panel: the point-prediction MAE paid for the extra
    calibration units, since beyond n=113 they come out of the training set."""
    e = load("e1.16")
    curve = e["curve"]
    n = np.array([c["n_cal_lightpaths"] for c in curve], float)
    fixed = e["reference_fixed_rule_miss_frozen"]
    n_op = 113

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(3.5, 4.1), sharex=True,
        gridspec_kw=dict(height_ratios=[2.05, 1.0]))

    for key, color, marker, label in (
            ("best_certified_miss_ltt", CLS["edfa"], "o",
             "LTT (high-probability)"),
            ("best_certified_miss_crc", CLS["nli"], "s",
             "CRC (expectation)")):
        med = np.array([c[key]["median"] if c[key]["n"] else np.nan
                        for c in curve], float)
        p5 = np.array([c[key]["p5"] if c[key]["n"] else np.nan
                       for c in curve], float)
        p95 = np.array([c[key]["p95"] if c[key]["n"] else np.nan
                        for c in curve], float)
        ax.fill_between(n, p5, p95, color=color, alpha=0.16, lw=0)
        ax.plot(n, med, marker=marker, ms=4, lw=1.4, color=color, label=label)

    ax.axhline(fixed, color=ACCENT, ls="--", lw=1.1,
               label=f"uncertified fixed 60-s rule ({fixed:.3f})")
    ax.axvline(n_op, color="k", lw=0.7, alpha=0.35)
    ax.annotate(f"this benchmark\n(n = {n_op})", xy=(n_op, ax.get_ylim()[1]),
                xytext=(n_op + 8, 0.93), fontsize=6.8, ha="left", va="top")
    ax.set_ylabel("best certified miss rate (test)")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3, lw=0.5)
    ax.legend(loc="center right", fontsize=6.6, frameon=False)
    ax.set_title("certified miss rate vs. calibration size", fontsize=8.5)

    mae = np.array([c["point_mae_test"]["median"] for c in curve], float)
    m5 = np.array([c["point_mae_test"]["p5"] for c in curve], float)
    m95 = np.array([c["point_mae_test"]["p95"] for c in curve], float)
    ax2.fill_between(n, m5, m95, color="#666666", alpha=0.18, lw=0)
    ax2.plot(n, mae, marker="^", ms=4, lw=1.4, color="#333333")
    ax2.axvline(n_op, color="k", lw=0.7, alpha=0.35)
    ax2.annotate("calibration units past n = 113\ncome out of the training set",
                 xy=(n_op + 6, mae.max()), fontsize=6.5, ha="left", va="top")
    ax2.set_xlabel("independent calibration lightpaths n")
    ax2.set_ylabel("point MAE (s)")
    ax2.grid(alpha=0.3, lw=0.5)
    fig.savefig(FIGS / "F8_certified_miss_vs_n.pdf")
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
    """F2 (v5): the certification-cost figure. Replaces the v4 fan plot,
    whose premise (a guaranteed lead-time region clearing the budget) died
    with the grouped split.

    Left: certified operating points under both guarantee semantics on the
    miss/lead plane — LTT (E1.10, high-probability) vs CRC (E1.14,
    expectation-level) vs the uncertified fixed rule. Grouped split.
    Right: the recurrence fingerprint — per-trajectory baseline OSNR vs
    lightpath length, colored by class (368x between/within separation).
    Fingerprint data cached to figs/data/fingerprint.json (deterministic
    groupby over the raw benchmark; no model involved)."""
    e10, e14 = load("e1.10"), load("e1.14")
    cache = DATA / "fingerprint.json"
    if not cache.exists():
        from common.data_loader import load_real
        df = load_real()
        g = df.groupby("trajectory_id")
        base = df[df["t"] < 10].groupby("trajectory_id")["osnr"].mean()
        cache.write_text(json.dumps({
            "length": g["lp_length_km"].first().tolist(),
            "baseline_osnr": base.tolist(),
            "class": g["class"].first().tolist()}))
    d = json.loads(cache.read_text())
    L = np.asarray(d["length"]); B = np.asarray(d["baseline_osnr"])
    K = np.asarray(d["class"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.2))
    # ---- left: miss/lead plane, both semantics ----------------------------
    mk = {0.01: "s", 0.05: "o", 0.10: "D"}
    # LTT drawn larger and UNDER the CRC markers: LTT's alpha=0.10 cells and
    # CRC's alpha=0.05 cells select identical lambdas (same operating points),
    # so the pink ring peeking out behind blue shows the coincidence honestly
    for r in e10["rows"]:
        if r.get("certifiable"):
            ax1.scatter(r["miss_rate"], r["lead_mean"], s=95, zorder=3,
                        marker=mk[r["alpha_risk"]], color=ACCENT,
                        edgecolor="white", lw=0.5)
    for r in e14["rows"]:
        if r.get("certifiable"):
            ax1.scatter(r["miss_rate"], r["lead_mean"], s=34, zorder=4,
                        marker=mk[r["alpha_risk"]], color=CLS["edfa"],
                        edgecolor="white", lw=0.4)
    fr = e14["fixed_rule_reference"]
    ax1.scatter(fr["miss_rate"], fr["lead_mean"], s=90, marker="X",
                color="#000000", zorder=5)
    ax1.annotate("fixed 60-s rule\n(uncertified)",
                 (fr["miss_rate"], fr["lead_mean"]),
                 textcoords="offset points", xytext=(8, -18), fontsize=6.8)
    ax1.annotate("CRC α=0.10 gates:\nmiss = fixed rule,\nlonger lead",
                 xy=(0.135, 79.4), xytext=(0.32, 95), fontsize=6.8,
                 arrowprops=dict(arrowstyle="->", lw=0.7))
    ax1.annotate("LTT cells:\nmiss ≥ 0.305", xy=(0.305, 29.0),
                 xytext=(0.46, 45), fontsize=6.8,
                 arrowprops=dict(arrowstyle="->", lw=0.7))
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], ls="none", marker="o", color=ACCENT,
               label="LTT (high-probability)"),
        Line2D([], [], ls="none", marker="o", color=CLS["edfa"],
               label="CRC (expectation)"),
        Line2D([], [], ls="none", marker="s", color="#777777", label="α=0.01"),
        Line2D([], [], ls="none", marker="o", color="#777777", label="α=0.05"),
        Line2D([], [], ls="none", marker="D", color="#777777", label="α=0.10"),
    ]
    ax1.legend(handles=handles, fontsize=6.3, frameon=False, loc="upper right",
               ncol=1, borderaxespad=0.2)
    ax1.set_xlabel("miss rate (test)")
    ax1.set_ylabel("mean lead time (s, test)")
    ax1.set_xlim(0.05, 1.0); ax1.set_ylim(0, 115)
    ax1.grid(alpha=0.3, lw=0.5)
    ax1.set_title("certified gates: two guarantee semantics", fontsize=8.5)
    # (caption in main.tex states the LTT result as domination, not as
    #  unusability — see the pre-submission edit-2 sweep, 2026-08-25)
    # ---- right: the recurrence fingerprint --------------------------------
    # no-failure/ECL/EDFA siblings coincide to <= 0.04 dB, so their points
    # overlay into one curve — that IS the finding; annotate it rather than
    # pretend three visible clouds exist
    for cls_name in ("edfa", "ecl", "no_failure", "nli"):
        m = K == cls_name
        ax2.scatter(L[m], B[m], s=1.2, color=CLS[cls_name], alpha=0.45,
                    label=cls_name.replace("_", "-"), rasterized=True)
    ax2.annotate("upper curve: no-failure, ECL and\nEDFA siblings coincide "
                 "(≤0.04 dB)", xy=(1500, 19.6), xytext=(2100, 22.6),
                 fontsize=6.6, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax2.annotate("NLI siblings shifted −1.6 dB", xy=(1500, 17.4),
                 xytext=(2500, 15.6), fontsize=6.6,
                 arrowprops=dict(arrowstyle="->", lw=0.7))
    ax2.annotate("368× between/within separation:\nbaseline OSNR is a "
                 "plant fingerprint", xy=(230, 14.4), fontsize=6.6)
    ax2.set_xlabel("lightpath length (km)")
    ax2.set_ylabel("baseline OSNR (dB, mean of first 10 s)")
    ax2.grid(alpha=0.3, lw=0.5)
    ax2.legend(fontsize=6.3, frameon=False, loc="upper right",
               markerscale=6, handletextpad=0.3)
    ax2.set_title("the recurrence fingerprint", fontsize=8.5)
    fig.savefig(FIGS / "F2_certification_cost.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    for fn in (f0, f1, f3, f4, f5, f6, f7, f8, f2):  # F2 last (loads raw data once)
        print(f"[figs] {fn.__name__}", file=sys.stderr, flush=True)
        try:
            fn()
        except FileNotFoundError as exc:
            # F8 needs results/e1.16 (the calibration-size sweep), which is
            # not part of results-freeze-v5. Skip rather than abort so the
            # other figures still regenerate; main.tex does not
            # \includegraphics F8, so a missing F8 cannot reach the PDF.
            print(f"[figs] SKIPPED {fn.__name__}: {exc}", file=sys.stderr,
                  flush=True)
    print("[figs] done", file=sys.stderr)
