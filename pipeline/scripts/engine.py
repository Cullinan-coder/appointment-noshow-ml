"""
Pipeline Orchestrator — Stage 6: Final Inference & Ensemble

Runs the full prediction pipeline end-to-end or individual stages on demand.

Usage:
    # Full pipeline (all 6 stages):
    python scripts/engine.py

    # Single stage:
    python scripts/engine.py --stage 3

    # From a specific stage onward:
    python scripts/engine.py --from-stage 5
"""
import sys
import os
import json
import argparse
import warnings
import logging
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath("."))

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
import catboost as cb
import xgboost as xgb
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from scripts.config import (
    RAW_DATA_DIR, STAGE4_OUT, STAGE5_OUT, STAGE6_OUT,
    MODELS_DIR, TARGET_COL, RANDOM_STATE
)

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Ensemble constants ─────────────────────────────────────────────────────────
SEEDS = [42, 123, 456, 789, 2026]
ENSEMBLE_WEIGHTS = {"lgb": 0.50, "cb": 0.45, "xgb": 0.05}


# ══════════════════════════════════════════════════════════════════════════════
# Stage helpers
# ══════════════════════════════════════════════════════════════════════════════

def _load_best_params() -> dict:
    """Load Optuna-tuned hyperparameters from Stage 5 JSON files."""
    params = {}
    for model_key, fname in [
        ("lgb", "best_params_lgbm.json"),
        ("cb",  "best_params_catboost.json"),
        ("xgb", "best_params_xgboost.json"),
    ]:
        path = STAGE5_OUT / fname
        if path.exists():
            with open(path, encoding="utf-8") as f:
                params[model_key] = json.load(f)
            log.info("Loaded %s params from %s", model_key.upper(), fname)
        else:
            log.warning("%s not found — %s will use defaults", fname, model_key.upper())
            params[model_key] = {}
    return params


def _prep_lgb(X: pd.DataFrame) -> pd.DataFrame:
    """Convert non-numeric columns to category dtype for LightGBM/XGBoost."""
    X = X.copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category")
    return X


def _rank_average(preds_list: list, weights: list = None) -> np.ndarray:
    """Weighted rank averaging across a list of prediction arrays."""
    n = len(preds_list[0])
    if weights is None:
        weights = [1.0 / len(preds_list)] * len(preds_list)
    ranked = [rankdata(p) / n for p in preds_list]
    return sum(w * r for w, r in zip(weights, ranked))


# ══════════════════════════════════════════════════════════════════════════════
# Stage 6 — Final Ensemble Training & Inference
# ══════════════════════════════════════════════════════════════════════════════

def run_stage6() -> Path:
    """
    Train LGB + CB + XGB on the full dataset (train + val) using
    Optuna-tuned parameters, then produce the final submission via
    weighted rank-averaging ensemble.

    Returns
    -------
    Path
        Path to the written submission CSV.
    """
    log.info("=" * 60)
    log.info("STAGE 6 — Final Ensemble Inference")
    log.info("=" * 60)

    # ── Load feature-engineered data ─────────────────────────────────────────
    log.info("Loading Stage 4 data...")
    train = pd.read_parquet(STAGE4_OUT / "train_v2.parquet")
    val   = pd.read_parquet(STAGE4_OUT / "val_v2.parquet")
    test  = pd.read_parquet(STAGE4_OUT / "test_v2.parquet")

    with open(STAGE4_OUT / "final_feature_list_v2.json", encoding="utf-8") as f:
        all_features = json.load(f)
    all_features = [c for c in all_features if c in train.columns]

    full   = pd.concat([train, val], ignore_index=True)
    y_full = full[TARGET_COL]

    log.info("Train: %s | Val: %s | Test: %s | Features: %d",
             train.shape, val.shape, test.shape, len(all_features))

    # ── Feature sets per model ───────────────────────────────────────────────
    lgb_drop = ["appointment_type", "booking_channel", "specialty",
                "specialty_clinic", "sex", "sms_sent", "has_phone", "sms_x_new"]
    lgb_features = [f for f in all_features if f not in lgb_drop]

    cb_drop = ["sex", "sms_x_new", "specialty_clinic"]
    cb_features  = [f for f in all_features if f not in cb_drop]
    cb_cat_cols  = [c for c in cb_features
                    if not pd.api.types.is_numeric_dtype(full[c])]

    X_full_lgb = _prep_lgb(full[lgb_features])
    X_test_lgb = _prep_lgb(test[[c for c in lgb_features if c in test.columns]])

    X_full_cb  = full[cb_features].copy()
    X_test_cb  = test[[c for c in cb_features if c in test.columns]].copy()
    for df in [X_full_cb, X_test_cb]:
        for c in cb_cat_cols:
            df[c] = df[c].astype(str)

    # ── Load best hyperparameters ────────────────────────────────────────────
    params = _load_best_params()

    # ── Multi-seed training ──────────────────────────────────────────────────
    log.info("Training LightGBM  (%d seeds)...", len(SEEDS))
    lgb_preds = []
    for seed in SEEDS:
        p = {**params["lgb"], "random_state": seed}
        m = lgb.LGBMClassifier(**p)
        m.fit(X_full_lgb, y_full, callbacks=[lgb.log_evaluation(-1)])
        lgb_preds.append(m.predict_proba(X_test_lgb)[:, 1])
        log.info("  LGB seed=%d done", seed)
    test_preds_lgb = np.mean(lgb_preds, axis=0)

    log.info("Training CatBoost  (%d seeds)...", len(SEEDS))
    cb_preds = []
    for seed in SEEDS:
        p = {**params["cb"], "random_seed": seed}
        m = cb.CatBoostClassifier(**p, cat_features=cb_cat_cols, verbose=0)
        m.fit(X_full_cb, y_full)
        cb_preds.append(m.predict_proba(X_test_cb)[:, 1])
        log.info("  CB  seed=%d done", seed)
    test_preds_cb = np.mean(cb_preds, axis=0)

    log.info("Training XGBoost   (%d seeds)...", len(SEEDS))
    xgb_preds = []
    for seed in SEEDS:
        p = {**params["xgb"], "random_state": seed}
        m = xgb.XGBClassifier(**p, verbosity=0)
        m.fit(X_full_lgb.copy(), y_full, verbose=False)
        xgb_preds.append(m.predict_proba(X_test_lgb.copy())[:, 1])
        log.info("  XGB seed=%d done", seed)
    test_preds_xgb = np.mean(xgb_preds, axis=0)

    # ── Rank averaging ensemble ──────────────────────────────────────────────
    log.info("Applying rank-averaging ensemble (weights: %s)...", ENSEMBLE_WEIGHTS)
    ensemble = _rank_average(
        [test_preds_lgb, test_preds_cb, test_preds_xgb],
        [ENSEMBLE_WEIGHTS["lgb"], ENSEMBLE_WEIGHTS["cb"], ENSEMBLE_WEIGHTS["xgb"]],
    )

    # ── Write submission ─────────────────────────────────────────────────────
    sample_sub = pd.read_csv(RAW_DATA_DIR / "sample_submission.csv")
    sample_sub[TARGET_COL] = ensemble

    # Validate
    assert len(sample_sub) == len(test), "Row count mismatch with test set."
    assert sample_sub[TARGET_COL].isna().sum() == 0, "NaN values in predictions."
    assert sample_sub[TARGET_COL].between(0, 1).all(), "Predictions out of [0, 1] range."

    STAGE6_OUT.mkdir(parents=True, exist_ok=True)
    out_path = STAGE6_OUT / "submission.csv"
    sample_sub.to_csv(out_path, index=False)

    log.info("Submission saved → %s", out_path)
    log.info("Prediction stats: mean=%.4f  std=%.4f  min=%.4f  max=%.4f",
             ensemble.mean(), ensemble.std(), ensemble.min(), ensemble.max())
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

STAGE_RUNNERS = {
    6: run_stage6,
    # Stages 1-5 are executed via their dedicated notebooks or run_*.py scripts.
    # See pipeline.txt for the full execution map.
}


def main():
    parser = argparse.ArgumentParser(
        description="Hospital No-Show ML Pipeline Orchestrator"
    )
    parser.add_argument(
        "--stage", type=int, default=None,
        help="Run a single stage (e.g. --stage 6). Omit to run all available stages."
    )
    parser.add_argument(
        "--from-stage", type=int, default=None,
        help="Run all stages from this stage onward (e.g. --from-stage 5)."
    )
    args = parser.parse_args()

    start = datetime.now()
    log.info("Pipeline started at %s", start.strftime("%Y-%m-%d %H:%M:%S"))

    if args.stage is not None:
        stages_to_run = [args.stage]
    elif args.from_stage is not None:
        stages_to_run = [s for s in sorted(STAGE_RUNNERS) if s >= args.from_stage]
    else:
        stages_to_run = sorted(STAGE_RUNNERS.keys())

    for stage_num in stages_to_run:
        if stage_num not in STAGE_RUNNERS:
            log.warning("Stage %d has no registered runner — skipping.", stage_num)
            continue
        log.info("Running Stage %d...", stage_num)
        STAGE_RUNNERS[stage_num]()

    elapsed = (datetime.now() - start).total_seconds()
    log.info("Pipeline completed in %.1f seconds.", elapsed)


if __name__ == "__main__":
    main()
