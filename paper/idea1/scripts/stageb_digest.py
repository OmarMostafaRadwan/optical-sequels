"""Write paper/idea1/FROZEN_NUMBERS_v5.md — the Stage B provenance digest.

Every number the paper quotes from E1.15/E1.16 appears here with the JSON path
or derivation it came from, in the style of FROZEN_NUMBERS_v3.md. Generated,
never hand-edited: run `python paper/idea1/scripts/stageb_digest.py`.
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stageb_stats import e1_15_stats, e1_16_stats, load   # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "FROZEN_NUMBERS_v5.md"


def sect_e1_15(ms, s) -> str:
    lb, fm, cb = s["ltt_best_miss"], s["fixed_miss"], s["crc_best_miss"]
    pv, fc = s["ltt_vs_fixed"], s["fixed_vs_crc_fmr"]
    b10, b05 = s["crc_fmr_a010_by_split"], s["crc_fmr_a005_by_split"]
    rep = ms["reproduces_frozen_seed42"]
    L = []
    A = L.append
    A("## §S1 — E1.15, multi-split certification [results/e1.15/result.json]\n")
    A(f"{s['n_splits']} independent lightpath-grouped splits, split seeds "
      f"{s['seeds'][0]}–{s['seeds'][-1]}, model seed "
      f"{ms['model_seed']} throughout (only the split varies; the fitted "
      "models still differ because the training partition does).\n")
    A("**Provenance gate.** `reproduces_frozen_seed42.all_cells_reproduced = "
      f"{rep['all_cells_reproduced']}`: at split seed 42 every LTT cell "
      "matches `results/e1.10/result.json` rows, every CRC cell matches "
      "`results/e1.14/result.json` rows, and the fixed rule matches "
      "`results/e1.7/result.json` `fixed_60s_point_rule_test`, on λ̂, "
      "miss_rate, n_caught, lead_mean, lightpath FMR and frac>6.7 s. The "
      "generated split is byte-identical to `splits/split_grouped_seed42.json`.\n")
    A("**Split invariants, asserted every seed** (`per_seed[i].split_check`): "
      "492/113/151 lightpaths; each partition holds an equal number of "
      "trajectories of all four classes; zero cross-partition lightpath "
      "overlap.\n")
    A("### (a) Is the LTT collapse stable?\n")
    A("| quantity | value | source |")
    A("|---|---|---|")
    A(f"| best certified miss, LTT | median **{lb['median']:.4f}**, p5–p95 "
      f"[{lb['p5']:.4f}, {lb['p95']:.4f}], mean {lb['mean']:.4f}, range "
      f"{lb['min']:.4f}–{lb['max']:.4f} | min miss over certifiable "
      "`per_seed[i].ltt_rows` |")
    A(f"| best certified miss, CRC | median {cb['median']:.4f}, p5–p95 "
      f"[{cb['p5']:.4f}, {cb['p95']:.4f}] | same over `crc_rows` |")
    A(f"| fixed 60-s rule miss | median {fm['median']:.4f}, p5–p95 "
      f"[{fm['p5']:.4f}, {fm['p95']:.4f}] | "
      "`per_seed[i].fixed_60s_point_rule_test.miss_rate` |")
    A(f"| paired LTT − fixed | **+{pv['mean_diff']:.4f}** "
      f"[{pv['ci95'][0]:+.4f}, {pv['ci95'][1]:+.4f}], Wilcoxon p = "
      f"{pv['wilcoxon_p']:.2e} | within-split difference |")
    A(f"| splits where LTT is worse / better / tied | "
      f"**{pv['n_a_gt_b']} / {pv['n_b_gt_a']} / {pv['n_tied']}** | same |")
    A(f"| LTT/fixed miss ratio | median {s['ltt_ratio_to_fixed']['median']:.3f}, "
      f"p5–p95 [{s['ltt_ratio_to_fixed']['p5']:.3f}, "
      f"{s['ltt_ratio_to_fixed']['p95']:.3f}] | same |")
    A(f"| seed-42 LTT best miss | {s['seed42_ltt_best']:.4f}, rank "
      f"{s['seed42_ltt_rank']}/{s['n_splits']} (worst: "
      f"{s['seed42_ltt_is_worst']}) | matches frozen E1.10 |")
    A(f"| α_risk = 0.01 certifiable | **{s['n_splits_alpha001_certifiable']} "
      f"of {s['n_splits']} splits** | arithmetic, not luck: "
      "1−0.05^(1/113) = 0.0262 > 0.01 |")
    A(f"| best certified miss at α_risk = 0.05 | median "
      f"{s['ltt_best_miss_alpha005']['median']:.4f}, p5–p95 "
      f"[{s['ltt_best_miss_alpha005']['p5']:.4f}, "
      f"{s['ltt_best_miss_alpha005']['p95']:.4f}] | operationally useless in "
      "every split |")
    A("\n**Verdict (a).** The *direction* is stable — LTT-certified gates are "
      f"dominated by the uncertified fixed rule in {pv['n_a_gt_b']}/"
      f"{s['n_splits']} splits, never beaten. The *magnitude* at seed 42 is "
      f"not: 0.305 is the worst of the {s['n_splits']}, and the typical "
      f"penalty is {s['ltt_ratio_to_fixed']['median']:.2f}×, not 2.3×. The "
      "paper reports both.\n")
    A("### (b) Does the mean realized FMR at the CRC α=0.10 cells sit ≤ 0.10?\n")
    A("Estimator note: the three gate quantiles share a split, a trained "
      "model and a test partition, so they are averaged WITHIN each split "
      "before averaging across splits. Pooling all 75 gate×split draws as if "
      "independent gives a CI roughly √3 too narrow.\n")
    A("| quantity | value | source |")
    A("|---|---|---|")
    A(f"| E[FMR] estimate, α_risk = 0.10 | **{b10['mean']:.4f}**, 95% CI "
      f"[{b10['ci95'][0]:.4f}, {b10['ci95'][1]:.4f}] | split-level mean of "
      "`crc_rows[α=0.10].false_migration_rate_lightpath` |")
    A(f"| t-test vs. 0.10 | p = {s['crc_fmr_a010_t_vs_alpha']:.4f} | "
      "one-sample, 25 splits |")
    A(f"| splits above 0.10 | {s['crc_fmr_a010_splits_above']} of "
      f"{s['n_splits']} | same |")
    A(f"| individual gate×split draws above 0.10 | "
      f"**{s['crc_fmr_a010_draws_above']} of "
      f"{s['crc_fmr_a010_draws_total']}** "
      f"({100 * s['crc_fmr_a010_draws_frac_above']:.1f}%), spanning "
      f"{s['crc_fmr_a010_draw_min']:.4f}–{s['crc_fmr_a010_draw_max']:.4f} | "
      "same |")
    A(f"| E[FMR] estimate, α_risk = 0.05 | {b05['mean']:.4f}, 95% CI "
      f"[{b05['ci95'][0]:.4f}, {b05['ci95'][1]:.4f}] | below its budget |")
    A(f"| splits above 0.05 at α_risk = 0.05 | "
      f"{s['crc_fmr_a005_splits_above']} of {b05['n']} | same |")
    A("\n**Verdict (b) — NOT the hoped-for clean result.** The estimate lands "
      f"**on** the budget ({b10['mean']:.3f}), not below it; its 95% CI "
      f"[{b10['ci95'][0]:.3f}, {b10['ci95'][1]:.3f}] contains 0.10 and a "
      f"t-test cannot separate them (p = {s['crc_fmr_a010_t_vs_alpha']:.2f}). "
      "That is what a nearly tight certificate looks like: CRC picks the "
      "largest λ the budget funds, so the bound is spent. The demonstration "
      "of the expectation-vs-high-probability distinction survives intact and "
      "is arguably sharper — the average is controlled at the budget while "
      f"{100 * s['crc_fmr_a010_draws_frac_above']:.0f}% of individual draws "
      "exceed it. At α_risk = 0.05, where the gate does not exhaust the "
      f"budget, the estimate does sit below it ({b05['mean']:.3f}).\n")
    A("### (c) How often does the fixed rule's realized FMR exceed the CRC "
      "gates'?\n")
    A("| quantity | value | source |")
    A("|---|---|---|")
    A(f"| fixed rule FMR | mean {s['fixed_fmr']['mean']:.4f}, median "
      f"{s['fixed_fmr']['median']:.4f}, p5–p95 [{s['fixed_fmr']['p5']:.4f}, "
      f"{s['fixed_fmr']['p95']:.4f}] | "
      "`fixed_60s_point_rule_test.false_migration_rate_lightpath` |")
    A(f"| CRC gates FMR (α=0.10, split-level) | mean {b10['mean']:.4f} | "
      "as above |")
    A(f"| paired fixed − CRC | {fc['mean_diff']:+.4f} "
      f"[{fc['ci95'][0]:+.4f}, {fc['ci95'][1]:+.4f}], Wilcoxon p = "
      f"{fc['wilcoxon_p']:.4f} | within-split |")
    A(f"| splits where fixed > CRC / CRC > fixed / tied | "
      f"**{fc['n_a_gt_b']} / {fc['n_b_gt_a']} / {fc['n_tied']}** | same |")
    A(f"| seed 42 | fixed {s['seed42_fixed_fmr']:.4f} vs. CRC "
      f"{s['seed42_crc_fmr']:.4f} (gap "
      f"{s['seed42_fixed_fmr'] - s['seed42_crc_fmr']:+.4f}) | the 0.113 vs. "
      "0.139 of Table VI |")
    A("\n**Verdict (c).** Not noise in direction, but much smaller than seed "
      f"42 suggests. CRC gates realize a HIGHER FMR than the fixed rule in "
      f"{fc['n_b_gt_a']}/{s['n_splits']} splits, by "
      f"{-fc['mean_diff']:.3f} on average (Wilcoxon p = "
      f"{fc['wilcoxon_p']:.3f}); seed 42's gap of "
      f"{s['seed42_fixed_fmr'] - s['seed42_crc_fmr']:+.4f} is about "
      f"{abs(s['seed42_fixed_fmr'] - s['seed42_crc_fmr']) / abs(fc['mean_diff']):.1f}× "
      "the typical one. Looser λ does buy more false migrations; the "
      "certificate buys a stated expectation, not fewer of them. **This "
      "corrected the Stage A sentence in §VI-C, which had claimed the "
      "difference was not that CRC gates err more.**\n")
    return "\n".join(L)


def sect_e1_16(s) -> str:
    L = []
    A = L.append
    A("## §S2 — E1.16, calibration-size sweep [results/e1.16/result.json]\n")
    A(f"Test partition held fixed (the frozen grouped seed-42 test, 151 "
      f"lightpaths). n ≤ 113 subsamples validation with train untouched at "
      f"492 lightpaths; n > 113 moves n−113 lightpaths OUT of train, so "
      f"train = 605−n. {s['n_seeds']} repeats per n; the model seed is the "
      "repeat seed. Point predictor: the E1.1 RandomForest.\n")
    A("| n (cal. lightpaths) | train lightpaths | LTT best certified miss "
      "(median) | CRC best certified miss (median) | fixed-rule miss "
      "(median) | point MAE (s, median) |")
    A("|---|---|---|---|---|---|")
    for c, l, cr, fx, m in zip(s["curve"], s["ltt_median"], s["crc_median"],
                               s["fixed_median"], s["mae_median"]):
        lt = "never certifies" if c["ltt_certifiable_frac"] == 0 else f"{l:.4f}"
        A(f"| {c['n_cal_lightpaths']} | {c['n_train_lightpaths']} | {lt} | "
          f"{cr:.4f} | {fx:.4f} | {m:.2f} |")
    A(f"\nReference: the frozen fixed-rule miss rate at seed 42 is "
      f"{s['reference_fixed_miss']:.4f} (`results/e1.10` "
      "`fixed_rule_reference.miss_rate`) — the horizontal line in F8.\n")
    A("| quantity | value |")
    A("|---|---|")
    A(f"| LTT best certified miss at n = 113 | {s['ltt_at_113']:.4f} |")
    A(f"| LTT best certified miss at n = {s['n_max']} | "
      f"{s['ltt_at_max']:.4f} |")
    A(f"| fixed-rule miss at n = {s['n_max']} (train reduced) | "
      f"{s['fixed_at_max']:.4f} |")
    A(f"| LTT − fixed gap at n = 113 | {s['ltt_gap_at_113']:+.4f} |")
    A(f"| LTT − fixed gap at n = {s['n_max']} | {s['ltt_gap_at_max']:+.4f} "
      f"(ratio {s['ltt_ratio_at_max']:.2f}×) |")
    A(f"| CRC − fixed gap at n = {s['n_max']} | {s['crc_gap_at_max']:+.4f} |")
    A(f"| point MAE at n = 113 → n = {s['n_max']} | {s['mae_at_113']:.2f} s → "
      f"{s['mae_at_max']:.2f} s ({s['mae_cost_pct_at_max']:+.1f}%) |")
    return "\n".join(L)


def main():
    ms = load("e1.15")
    s15 = e1_15_stats(ms)
    parts = [
        "# FROZEN_NUMBERS_v5 — Stage B (E1.15 multi-split, E1.16 "
        "calibration-size sweep)\n",
        "Generated by `paper/idea1/scripts/stageb_digest.py` from the result "
        "JSONs. Do not hand-edit. Every number the paper quotes from Stage B "
        "is listed here with its source; `scripts/check_prose_numbers.py` "
        "additionally asserts each of them is present verbatim in `main.tex`.\n",
        "Stage B is ADDITIVE: `results/e1.15/` and `results/e1.16/` are new "
        "files. No `results-freeze-v3`/`v4` JSON changed, and E1.15's seed-42 "
        "cells reproduce E1.7/E1.10/E1.14 exactly (see the provenance gate "
        "below).\n",
        sect_e1_15(ms, s15),
    ]
    try:
        parts.append(sect_e1_16(e1_16_stats()))
    except FileNotFoundError:
        parts.append("## §S2 — E1.16\n\n[PLACEHOLDER] results/e1.16 not "
                     "present at generation time.\n")
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"[digest] wrote {OUT}")


if __name__ == "__main__":
    main()
