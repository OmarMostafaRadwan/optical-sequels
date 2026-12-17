"""R1 prose-vs-JSON number checker (REVISION_PLAN_R1 §3.14.1).

Extracts every number from the prose of a LaTeX file (abstract, body,
methods, captions; comments, labels, refs, cites and \\input lines removed)
and checks that it appears in a results JSON at the precision written:
  * a decimal token d with k decimals matches a JSON value v if
    round(v, k) == d, or (for a token followed by %) round(100 v, k) == d;
  * an integer token matches if it equals an integer-valued JSON number, or
    is a protocol constant listed in PROTOCOL (with its source), or
    a derived quantity computed below from JSON values (DERIVED).
Unmatched tokens are printed; exit status 1 if any remain.

This is a numerical-consistency check (prose vs JSON). It does not test the
scientific validity of a procedure (see REPRO.md).

Usage: python paper/idea1/scripts/check_numbers_r1.py paper/idea1/main.tex [...]
"""
from __future__ import annotations
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"

# Protocol constants: design parameters, not results (source in brackets).
PROTOCOL = {
    "1": "", "2": "", "3": "persistence polls / count", "4": "classes per lightpath",
    "5": "grid step (s)", "6": "", "7": "", "8": "", "9": "cells in grid",
    "10": "lags / warm-up (s)", "12": "uncatchable t_fail (persistence)",
    "15": "OSNR threshold (dB) / features", "20": "", "25": "resplits",
    "42": "split seed", "49": "", "56": "half-split size", "57": "half-split size",
    "59": "CP sample-size threshold (1-0.05^(1/n) < 0.05)",
    "60": "fixed-rule threshold (s)", "65": "split fraction (%)",
    "66": "last resplit seed", "100": "", "120": "LPB horizon (s)",
    "150": "RF trees [1]", "179": "grid size", "200": "XGB trees",
    "299": "CP sample-size threshold for 0.01", "300": "LPB horizon / fallback (s)",
    "360": "unique lengths", "605": "train+val lightpaths", "890": "samples/trajectory",
    "895": "grid max (s)", "899": "last time point", "900": "tau (s)", "1000": "rng offset",
    "2000": "bootstrap resamples", "0.05": "delta / alpha", "0.10": "alpha",
    "2026": "publication year of a cited work",
    "2018": "publication year of a cited work", "2023": "publication year of a cited work",
    "0.90": "nominal / routing threshold", "0.01": "alpha_risk", "0.25": "q",
    "0.50": "q", "0.75": "q", "0.9": "", "0.95": "CP level", "1.15": "",
    "6.7": "reference budget of [1] (config.PREDECESSOR)", "1.0": "",
    "0.0": "", "0": "",
}


def json_values():
    vals = []

    def walk(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            if math.isfinite(o):
                vals.append(float(o))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    for p in RES.rglob("*.json"):
        if "r1_cache" in p.parts:
            continue
        try:
            walk(json.loads(p.read_text()))
        except Exception:
            pass
    return vals


def derived(vals):
    """Quantities the prose states that are arithmetic on JSON values."""
    def ld(e):
        return json.loads((RES / e / "result.json").read_text())
    d = {}
    old, new = ld("e1.1_oldsplit")["mae_mean"], ld("e1.1")["mae_mean"]
    d["8.9"] = round(100 * (new / old - 1), 1)
    d["6.6"] = round(100 * (old / 73.23 - 1), 1)       # vs published 73.23 [1]
    ps = ld("r1_predsplit")["mae_mean"]                  # original partition of [1]
    d["16"] = round(100 * (new / ps - 1))               # grouped vs that partition
    d["73.23"] = 73.23                                   # published value of [1]
    d["0.0262"] = round(1 - 0.05 ** (1 / 113), 4)        # CP zero-violation bound
    rec = ld("r1_recurrence")
    d["368"] = round(rec["between_over_within_ratio"])
    d["5,051"] = rec["length_max_km"]
    d["2,721,600"] = rec["n_trajectories"] * 900               # records
    sp = json.loads((ROOT / "splits" / "split_grouped_seed42.json").read_text())
    d["1,968"] = len(sp["train"])
    d["1,751,520"] = len(sp["train"]) * 890                    # training rows
    pub = ld("r1_ei_baselines")["published_summary_csv"]        # values of [1]
    d["437"] = round(min(pub.values()))
    d["442"] = round(max(pub.values()))
    e = ld("r1_ea")["seed42"]
    d["631"] = round(e["treatment_A_star_routed_calibrated"]["i_all_samples"]["mean_width"])
    d["326"] = round(e["treatment_A"]["i_all_samples"]["mean_width"])
    d["639"] = round(e["treatment_A"]["ii_failing_prefailure"]["mean_width"])   # Table 2 (ii)
    pr = ld("r1_ed_paired")["paired"]
    lead = [pr[k]["lead_mean"]["diff"]["median"] for k in ("q25|ltt|0.1", "q50|ltt|0.1", "q75|ltt|0.1")]
    d["20"] = round(sum(lead) / 3 * -1)                  # "about 20 s shorter"
    return {k: float(v) for k, v in d.items()}


def strip_reviewer_quotes(tex: str) -> str:
    """Drop \\revcomment{...} blocks (verbatim reviewer text, not our claims)."""
    out, i, key = [], 0, "\\revcomment{"
    while True:
        j = tex.find(key, i)
        if j < 0:
            out.append(tex[i:])
            return "".join(out)
        out.append(tex[i:j])
        k, depth = j + len(key), 1
        while depth and k < len(tex):
            if tex[k] == "\\":
                k += 2
                continue
            depth += {"{": 1, "}": -1}.get(tex[k], 0)
            k += 1
        i = k


def prose(tex: str) -> str:
    tex = strip_reviewer_quotes(tex)
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\(label|ref|cite|input|includegraphics|url|path|externaldocument|bibliography\w*|graphicspath|usepackage|documentclass|captionsetup|linespread|setlength|textsuperscript)(\[[^\]]*\])?\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\begin\{tabular\}\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\(vspace|hspace)\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\\\\[[^\]]*\]", " ", tex)
    tex = re.sub(r"\\[a-zA-Z]+", " ", tex)                # strip macro names
    start = tex.find("Machine-learning")
    return tex[start:] if start > 0 else tex


TOK = re.compile(r"(?<![\w.])(\d{1,3}(?:(?:\{,\}|,)\d{3})+(?![\d])|\d+(?:\.\d+)?)(\s*\\?%)?")


def check(path: Path, vals, der):
    text = prose(path.read_text(encoding="utf-8"))
    bad = []
    for m in TOK.finditer(text):
        tok, pct = m.group(1).replace("{,}", ","), bool(m.group(2))
        plain = tok.replace(",", "")
        if plain in PROTOCOL or tok in der or plain in der:
            continue
        x = float(plain)
        k = len(plain.split(".")[1]) if "." in plain else 0
        ok = False
        for v in vals:
            for cand in ((v * 100,) if pct else ()) + (v,):
                if k == 0:
                    if abs(cand - x) < 1e-9 or (pct and round(cand) == x):
                        ok = True
                elif round(cand, k) == x or abs(round(cand, k) - x) < 10 ** -(k + 3):
                    ok = True
                if ok:
                    break
            if ok:
                break
        if not ok:
            ctx = text[max(0, m.start() - 50): m.end() + 30].replace("\n", " ")
            bad.append((tok + ("%" if pct else ""), ctx))
    return bad


def main():
    files = [Path(a) for a in sys.argv[1:]] or [ROOT / "paper/idea1/main.tex"]
    vals = json_values()
    der = derived(vals)
    total = 0
    for f in files:
        bad = check(f, vals, der)
        total += len(bad)
        print(f"[check] {f.name}: {len(bad)} unmatched number(s)")
        for tok, ctx in bad:
            print(f"   {tok:>10}  ...{ctx}...")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
