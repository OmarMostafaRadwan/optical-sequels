"""Frozen experimental conventions (master plan §2.2). DO NOT MODIFY.

Changing any value here breaks comparability with the published predecessor
(Scientific Reports s41598-026-52186-3).
"""

# --- thresholds (dB) ---
HARD_THRESHOLD_DB = 15.0     # failure definition: first OSNR < 15 dB
SOFT_ALARM_DB = 18.0

# --- trajectory / target ---
TAU_REAL = 900               # censoring cap, real benchmark
TAU_SYNTH = 300              # censoring cap, synthetic
N_LAGS = 10                  # lag features SNR_{t-1..t-10}
ROLL_WIN = 5                 # rolling mean/std window

# --- alarm rule (predecessor baseline) ---
TTF_ALERT_S = 60.0           # fixed-threshold rule: TTF < 60 s
PERSISTENCE = 3              # consecutive polls required

# --- splitting ---
SPLIT_SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.65, 0.15, 0.20  # ≈1968/452/604 of 3024

# --- seeds for CI reporting ---
TREE_SEEDS = list(range(10))        # RF / XGBoost / GBR: 10 seeds
DEEP_SEEDS = list(range(3))         # LSTM / CNN: 3 seeds

# --- conformal ---
ALPHAS = [0.05, 0.10, 0.20]         # miscoverage levels for E1.10
DEFAULT_ALPHA = 0.10
RISK_ALPHA = 0.05                    # certified false-migration bound (E1.7)

# --- classes ---
CLASSES = ["no_failure", "ecl", "edfa", "nli"]

# --- predecessor published numbers (verbatim; for sanity checks only) ---
PREDECESSOR = {
    "rf_mae_real": 73.23, "xgb_mae_real": 72.75,
    "rf_mae_synth": 17.9, "censored_test_frac": 0.64,
    "iac_budget_s": 6.7,
}
