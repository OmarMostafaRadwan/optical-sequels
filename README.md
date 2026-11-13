# optical-sequels — Idea 1: conformal time-to-failure prediction

Code and results for *Conformal Uncertainty Quantification for Optical
Soft-Failure Prediction: Entity Recurrence in a Public Benchmark and the Data
Cost of Certified Actuation*. It is a sequel to *Proactive soft-failure
prediction in optical transport networks via physics-inspired features and
Infrastructure-as-Code orchestration* (Sci. Rep. 16, 16139, 2026).

## Protocol

All results use the **lightpath-grouped split**,
`splits/split_grouped_seed42.json`: 492/113/151 lightpaths (1,968/452/604
trajectories) for training, validation and test, with no lightpath in two
partitions. The 25 repeated resplits regenerate from seeds 42–66. The
trajectory-level split of the earlier paper (`--oldsplit`) is kept only as a
comparability bridge.

## Quick start

```sh
pip install -r requirements.txt
# dataset: Ghosh & Adhya, Mendeley Data, DOI 10.17632/y3pspy7j83.1 -> data/mendeley/
python -m common.data_loader --check
python -m idea1_conformal.experiments e1.1     # grouped split: RF MAE 84.95 s
```

`REPRO.md` gives the environment, the full command sequence for every table
and figure of the revised manuscript, and the mapping from experiment IDs to
manuscript items.

## History

- Experiments E1.1–E1.7 originally targeted the trajectory-level split, where
  the RF reached 73.2 s MAE (78.04 s in this re-implementation).
- The lightpath-grouped protocol replaced that split on 2026-07-12; see
  `HANDOFF_STATE.md`.
- Release tags: `results-freeze-v1` … `v5` (submitted version), and
  `results-freeze-v7` / `paper-revision-r1` (revision R1).

The synthetic smoke test (`--synthetic --fast`) checks the code path only. Its
numbers are never paper results.
