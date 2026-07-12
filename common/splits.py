"""Trajectory-level stratified train/val/test split (predecessor §III-C).

Frozen: seed=42, stratified by class, no trajectory spans two partitions.
The assignment is persisted to splits/split_seed42.json so reviewers (and
future sessions) get byte-identical partitions.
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


def load_or_make(df: pd.DataFrame, persist_name: str = "split_seed42.json"):
    p = SPLIT_DIR / persist_name
    if p.exists():
        return json.loads(p.read_text())
    return make_split(df, persist_name=persist_name)


def partition(feat: pd.DataFrame, assign: dict[str, list[int]]):
    parts = {}
    for k, tids in assign.items():
        parts[k] = feat[feat["trajectory_id"].isin(set(tids))].reset_index(drop=True)
    return parts["train"], parts["val"], parts["test"]
