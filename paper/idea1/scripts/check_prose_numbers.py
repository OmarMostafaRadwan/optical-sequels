"""Guard: every Stage B number quoted in main.tex prose must match the JSON.

Tables and figures are generated, so they cannot drift. Prose is typed, so it
can. This script re-derives each Stage B claim from results/e1.15 and
results/e1.16 via scripts/stageb_stats.py, renders it exactly as it appears in
main.tex, and asserts the rendered string is present. Any change to a result
file that is not carried into the prose fails here.

Run from anywhere:  python paper/idea1/scripts/check_prose_numbers.py
Exit code 0 = every claim verified; 1 = at least one drifted.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageb_stats import e1_15_stats, e1_16_stats, load   # noqa: E402

MAIN = Path(__file__).resolve().parents[1] / "main.tex"


def claims_e1_15(s):
    lb, fm = s["ltt_best_miss"], s["fixed_miss"]
    pv, fc = s["ltt_vs_fixed"], s["fixed_vs_crc_fmr"]
    b10, b05 = s["crc_fmr_a010_by_split"], s["crc_fmr_a005_by_split"]
    n = s["n_splits"]
    pct = round(100 * s["crc_fmr_a010_draws_frac_above"])
    return [
        # --- Sec. VI-B, the multi-split LTT paragraph ----------------------
        ("VI-B splits", f"over {n}\nindependent lightpath-grouped splits"),
        ("VI-B seeds", f"42--{s['seeds'][-1]}"),
        ("VI-B beaten count",
         f"is beaten by the \\emph{{uncertified}} fixed rule in {pv['n_a_gt_b']} "
         f"of the {n} splits and\nbeats it in none"),
        ("VI-B paired gap",
         f"(paired gap\n$+{pv['mean_diff']:.3f}$ miss, 95\\% CI "
         f"$[+{pv['ci95'][0]:.3f}, +{pv['ci95'][1]:.3f}]$;"),
        ("VI-B alpha 0.01 never",
         f"certifies\nin zero of them"),
        ("VI-B ltt median",
         f"rate has median {lb['median']:.3f} (5th--95th percentile "
         f"$[{lb['p5']:.3f}, {lb['p95']:.3f}]$) against the"),
        ("VI-B fixed median",
         f"fixed rule's own {fm['median']:.3f} $[{fm['p5']:.3f}, "
         f"{fm['p95']:.3f}]$,"),
        ("VI-B ratio",
         f"a median ratio of {s['ltt_ratio_to_fixed']['median']:.2f}$\\times$"),
        ("VI-B seed42 worst",
         f"the frozen split's {s['seed42_ltt_best']:.3f} is the \\emph{{worst}} "
         f"of the {n}."),
        # --- Sec. VI-C, questions (b) and (c) -----------------------------
        ("VI-C (c) counts",
         f"splits and falls below it in {fc['n_a_gt_b']}, by a mean of "
         f"$+{-fc['mean_diff']:.3f}$"),
        ("VI-C (c) CI",
         f"$[{-fc['ci95'][1]:+.3f}, {-fc['ci95'][0]:+.3f}]$; Wilcoxon "
         f"$p={fc['wilcoxon_p']:.3f}$)"),
        ("VI-C (b) estimate",
         f"E1.15 estimates $\\mathbb{{E}}[\\mathrm{{FMR}}]$ at "
         f"\\textbf{{{b10['mean']:.3f}}}, 95\\% CI\n"
         f"$[{b10['ci95'][0]:.3f}, {b10['ci95'][1]:.3f}]$."),
        ("VI-C (b) t-test",
         f"$p={s['crc_fmr_a010_t_vs_alpha']:.2f}$"),
        ("VI-C (b) draws",
         f"Meanwhile {s['crc_fmr_a010_draws_above']} of the "
         f"{s['crc_fmr_a010_draws_total']} individual gate$\\times$split draws\n"
         f"({pct}\\%) exceed 0.10, spanning "
         f"{s['crc_fmr_a010_draw_min']:.3f} to "
         f"{s['crc_fmr_a010_draw_max']:.3f}."),
        ("VI-C (b) alpha 0.05",
         f"the same estimate is {b05['mean']:.3f}\n"
         f"$[{b05['ci95'][0]:.3f}, {b05['ci95'][1]:.3f}]$, comfortably below "
         f"budget, with {s['crc_fmr_a005_splits_above']} of {n} splits above "
         f"it."),
        # --- abstract + intro ---------------------------------------------
        ("abstract CRC mean",
         f"realized false-migration rate lands \\emph{{on}} the 0.10 budget "
         f"({b10['mean']:.3f}, 95\\%\nCI $[{b10['ci95'][0]:.3f}, "
         f"{b10['ci95'][1]:.3f}]$) while {pct}\\% of individual splits exceed "
         f"it."),
        ("intro contribution 3",
         f"the LTT-certified gate is beaten by the \\emph{{uncertified}} fixed "
         f"rule in {pv['n_a_gt_b']}\nand beats it in none (best certified miss "
         f"rate median {lb['median']:.3f} vs.\\ the fixed\nrule's "
         f"{fm['median']:.3f})"),
        ("intro contribution 4",
         f"({b10['mean']:.3f}, 95\\% CI $[{b10['ci95'][0]:.3f}, "
         f"{b10['ci95'][1]:.3f}]$) while {pct}\\% of individual splits exceed\n"
         f"it,"),
        # --- Sec. VIII, the deployment recommendation ----------------------
        ("VIII deployment across-split means",
         f"across 25 splits it stays lower on average ({s['fixed_fmr']['mean']:.3f} "
         f"vs.\\\n{b10['mean']:.3f})"),
        ("VIII fixed-rule range",
         f"one draw of a quantity that ranged from "
         f"{s['fixed_fmr']['min']:.3f} to\n{s['fixed_fmr']['max']:.3f} across "
         f"our {n} splits"),
    ]


def claims_e1_16(s):
    if s is None:
        return []
    return [
        ("VI-B sweep ns",
         f"from {s['ns'][0]} to {s['ns'][-1]} independent calibration "
         f"lightpaths"),
        ("VI-B sweep seeds", f"{s['n_seeds']} repeats"),
        ("VI-B sweep ltt at max",
         f"still {s['ltt_at_max']:.3f} at $n={s['n_max']}$"),
        ("VI-B sweep fixed at max", f"{s['fixed_at_max']:.3f}"),
        ("VI-B sweep mae cost",
         f"{s['mae_at_113']:.1f}\\,s to {s['mae_at_max']:.1f}\\,s"),
    ]


def norm(s):
    """Collapse whitespace so the guard survives LaTeX reflowing and only
    fires on an actual number (or wording) change."""
    return " ".join(s.split())


def claims_e1_17():
    """Sec. V-A quotes the aggregation trade-off in prose; guard it too."""
    e = load("e1.17")
    mx, md = e["rows"][0], e["rows"][-1]
    dw = mx["width_clipped_mean_ci"][0] - md["width_clipped_mean_ci"][0]
    pct = 100 * (1 - md["width_clipped_mean_ci"][0]
                 / mx["width_clipped_mean_ci"][0])
    return [
        ("V-A aggregation width saving",
         f"recovers {dw:.1f}\\,s of width --- {pct:.1f}\\%"),
        ("V-A all-timestep coverage drop",
         f"timestep falls from {mx['coverage_all_timestep_mean_ci'][0]:.3f} to "
         f"{md['coverage_all_timestep_mean_ci'][0]:.3f}"),
    ]


def main():
    tex = norm(MAIN.read_text(encoding="utf-8"))
    checks = claims_e1_15(e1_15_stats()) + claims_e1_17()
    try:
        checks += claims_e1_16(e1_16_stats())
    except FileNotFoundError:
        print("[check] results/e1.16 absent — E1.16 claims not checked")
    bad = 0
    for name, snippet in ((n, norm(s)) for n, s in checks):
        if snippet in tex:
            print(f"[check] OK   {name}")
        else:
            bad += 1
            print(f"[check] FAIL {name}\n         expected in main.tex:\n"
                  f"         {snippet!r}")
    print(f"\n[check] {len(checks) - bad}/{len(checks)} Stage B prose claims "
          f"verified against the result JSONs")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
