# optical-sequels — Idea 1: Conformal TTF Prediction (Q1 sequel programme)

Sequel to *Proactive Soft-Failure Prediction in Optical Transport Networks...*
(Sci Rep s41598-026-52186-3). Read `Q1_SEQUEL_MASTER_PLAN.md` (§3, kept local and not published here) for the full
research plan and `HANDOFF_STATE.md` for current status.

## Quick start
```
pip install -r requirements.txt
# put the Ghosh–Adhya dataset (DOI 10.17632/y3pspy7j83.1) under data/mendeley/
python -m common.data_loader --check          # fill COLUMN_MAP/CLASS_MAP first
python -m idea1_conformal.experiments e1.1    # must reproduce ~73.2 s MAE
python -m idea1_conformal.experiments all     # E1.1–E1.7, results/ JSONs
```
No dataset yet? Smoke test: `python -m idea1_conformal.experiments all --synthetic --fast`
