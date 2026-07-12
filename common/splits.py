"""Train/val/test splitters.

Two modes:
  * make_split         — trajectory-level, stratified by class (predecessor
                         §III-C protocol; persisted as split_seed42.json).
                         SUPERSEDED for calibration/evaluation by the grouped
                         mode after the 2026-07-12 lightpath-recurrence
                         finding; retained ONLY as the comparability bridge
                         to the predecessor (old-split E1.1).
  * make_split_grouped — lightpath-quadruple-level (concern-3 remediation).
                         The raw benchmark instantiates the SAME 756
                         lightpaths once per class, interleaved with period 4
                         (class = trajectory_id mod 4; verified in
                         HANDOFF_STATE.md, 2026-07-12). The sampling unit is
                         therefore the quadruple 4k..4k+3: all four sibling
                         trajectories land in the same partition. Persisted
                         as split_grouped_seed42.json, frozen after first
                         generation.

Both persist their assignment to splits/ so reviewers (and future sessions)
get byte-identical partitions.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import SPLIT_SEED, TRAIN_FRAC, VAL_FRAC, TEST_FRAC

SPLIT_DIR = Path(__file__).resolve().parents[1] / "splits"


def make_split(df: pd.DataFrame, seed: int = SPLIT_SEED,
               persist_name: str | None = None) -> dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    assign = {"train": [], "val": [], "test": []}
    meta = df[["trajectory_id", "class"]].drop_duplicates()
    for cls, g in meta.groupby("class"):
        tids = g["trajectory_id"].to_numpy().copy()
        rng.shuffle(tids)
        n = len(tids)
        # val/test rounded directly; train takes the remainder (not the other
        # way around) so partitions land on exactly 1968/452/604 of 3024
        # rather than 1964/452/608 — verified 2026-07-11, frozen after this.
        n_va, n_te = int(round(VAL_FRAC * n)), int(round(TEST_FRAC * n))
        n_tr = n - n_va - n_te
        assign["train"] += tids[:n_tr].tolist()
        assign["val"] += tids[n_tr:n_tr + n_va].tolist()
        assign["test"] += tids[n_tr + n_va:].tolist()
    if persist_name:
        SPLIT_DIR.mkdir(exist_ok=True)
        (SPLIT_DIR / persist_name).write_text(json.dumps(assign))
    return assign


GROUP_SIZE = 4   # trajectories per lightpath quadruple (verified layout)


def make_split_grouped(df: pd.DataFrame, seed: int = SPLIT_SEED,
                       persist_name: str | None = None) -> dict[str, list[int]]:
    """Lightpath-grouped split: shuffle the 756 quadruples, cut 65/15/20.

    No class stratification is needed — each quadruple contributes exactly
    one trajectory of each class to its partition, so partitions are
    perfectly class-balanced by construction. With the same rounding
    convention as make_split (val/test rounded, train = remainder), 756
    lightpaths land on 492/113/151 → 1968/452/604 trajectories: identical
    partition SIZES to the predecessor protocol (because 3024 = 756×4 and
    the old per-class counts were 492/113/151), though of course a different
    ASSIGNMENT — the protocol change is the point, not the sizes.
    """
    meta = df[["trajectory_id", "class"]].drop_duplicates().sort_values("trajectory_id")
    tids = meta["trajectory_id"].to_numpy()
    # verify the quadruple layout before trusting it: contiguous ids, and
    # every quadruple holds 4 distinct classes
    assert len(tids) % GROUP_SIZE == 0, "trajectory count not divisible by 4"
    assert (tids == np.arange(len(tids))).all(), "trajectory ids not contiguous"
    cls = meta["class"].to_numpy().reshape(-1, GROUP_SIZE)
    assert all(len(set(row)) == GROUP_SIZE for row in cls), \
        "a quadruple does not hold 4 distinct classes — layout assumption broken"
    groups = np.arange(len(tids) // GROUP_SIZE)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_va, n_te = int(round(VAL_FRAC * n)), int(round(TEST_FRAC * n))
    n_tr = n - n_va - n_te
    expand = lambda gs: np.sort(np.concatenate(
        [gs * GROUP_SIZE + j for j in range(GROUP_SIZE)])).tolist()
    assign = {"train": expand(groups[:n_tr]),
              "val": expand(groups[n_tr:n_tr + n_va]),
              "test": expand(groups[n_tr + n_va:])}
    if persist_name:
        SPLIT_DIR.mkdir(exist_ok=True)
        (SPLIT_DIR / persist_name).write_text(json.dumps(assign))
    return assign


def load_or_make(df: pd.DataFrame, persist_name: str = "split_seed42.json",
                 grouped: bool = False):
    p = SPLIT_DIR / persist_name
    if p.exists():
        return json.loads(p.read_text())
    maker = make_split_grouped if grouped else make_split
    return maker(df, persist_name=persist_name)


def partition(feat: pd.DataFrame, assign: dict[str, list[int]]):
    parts = {}
    for k, tids in assign.items():
        parts[k] = feat[feat["trajectory_id"].isin(set(tids))].reset_index(drop=True)
    return parts["train"], parts["val"], parts["test"]
