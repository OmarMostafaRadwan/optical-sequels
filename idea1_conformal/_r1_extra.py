"""Revision R1, final text additions computed from existing result files
(no refitting):

  * Nadeau-Bengio mean for the RF-score CRC gate (alpha_risk = 0.10), so that
    the corrected mean is reported for every CRC score family, not only for
    the quantile-head gates (results/r1_ee).
  * Where split 42 sits among the 25 lightpath-grouped resplits (RF test MAE
    from results/r1_leakage; fixed-rule lightpath FMR from results/r1_ed).

Writes results/r1_extra/result.json.  Run: python -m idea1_conformal._r1_extra
"""
import json

import numpy as np

from ._r1_analyses import ROOT, resplit_mean_interval, save, pcts

SPLITS = list(range(42, 67))


def rank_of(values: dict, key: int):
    v = np.array([values[s] for s in SPLITS], float)
    x = values[key]
    return {"value": float(x), "rank_ascending": int((v < x).sum() + 1), "of": len(v),
            "percentile": float((v < x).mean() * 100), "median_over_resplits": float(np.median(v))}


def main():
    ed = json.loads((ROOT / "results" / "r1_ed" / "result.json").read_text())
    leak = json.loads((ROOT / "results" / "r1_leakage" / "result.json").read_text())
    per = {p["split_seed"]: p["policies"] for p in ed["per_split"]}
    assert sorted(per) == SPLITS
    out = {}
    for key in ("rf|crc|0.1", "rf|crc|0.05"):
        fmr = [per[s][key]["fmr_lp"] for s in SPLITS]
        out[key] = {"fmr_lp": pcts(fmr), **resplit_mean_interval(fmr)}
    fmr_rf = np.array([per[s]["rf|crc|0.1"]["fmr_lp"] for s in SPLITS])
    fmr_fx = np.array([per[s]["routed_mid|fixed60|-"]["fmr_lp"] for s in SPLITS])
    out["rf|crc|0.1"]["n_resplits_fmr_above_fixed_rule"] = int((fmr_rf > fmr_fx).sum())
    grp = {int(k): v for k, v in leak["grouped_mae"]["per_seed"].items()}
    out["split42_position"] = {
        "rf_mae_grouped_s": rank_of(grp, 42),
        "fixed_rule_fmr_lp": rank_of({s: per[s]["routed_mid|fixed60|-"]["fmr_lp"] for s in SPLITS}, 42),
    }
    save("extra", {"item": "R1 final additions from existing result files",
                   "sources": ["results/r1_ed/result.json", "results/r1_leakage/result.json"],
                   **out}, SPLITS, "recomputed from stored per-resplit values; no refitting")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
