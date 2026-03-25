"""
Stage 5 → Stage 6: Final Submission Preparation

Compares all Stage 5 submission files, validates the best one, and copies it
to processed_data/stage6/FINAL_submission.csv.

Usage: python scripts/run_final_submission.py
"""
import sys, os, json, warnings, shutil
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from scripts.config import STAGE4_OUT, STAGE5_OUT, RAW_DATA_DIR, TARGET_COL

STAGE6_OUT = STAGE5_OUT.parent / 'stage6'
STAGE6_OUT.mkdir(exist_ok=True)

# ── Load reference data ───────────────────────────────────────────────────────
train = pd.read_parquet(STAGE4_OUT / 'train_v3.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v3.parquet')
full  = pd.concat([train, val], ignore_index=True)
y_full = full[TARGET_COL]
y_val  = val[TARGET_COL]

sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')

# OOF predictions (from Stage 5 training)
oof_lgb = np.load(STAGE5_OUT / 'oof_lgbm_v3.npy')
oof_cb  = np.load(STAGE5_OUT / 'oof_catboost_v3.npy')
oof_xgb = np.load(STAGE5_OUT / 'oof_xgboost_v3.npy')
r1 = rankdata(oof_lgb)/len(oof_lgb)
r2 = rankdata(oof_cb) /len(oof_cb)
r3 = rankdata(oof_xgb)/len(oof_xgb)
oof_rank_avg = 0.5*r1 + 0.45*r2 + 0.05*r3
oof_rank_avg_prauc = average_precision_score(y_full, oof_rank_avg)

# LR stacking OOF
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
X_meta = np.column_stack([oof_lgb, oof_cb, oof_xgb])
lr = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
lr_oof = cross_val_predict(lr, X_meta, y_full,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    method='predict_proba')[:, 1]
lr_oof_prauc = average_precision_score(y_full, lr_oof)

# Validation scores (from Stage 5)
val_lgb = np.load(STAGE5_OUT / 'val_preds_lgbm_v3.npy')
val_cb  = np.load(STAGE5_OUT / 'val_preds_catboost_v3.npy')
val_xgb = np.load(STAGE5_OUT / 'val_preds_xgboost_v3.npy')
r1v = rankdata(val_lgb)/len(val_lgb)
r2v = rankdata(val_cb) /len(val_cb)
r3v = rankdata(val_xgb)/len(val_xgb)
v3_val_prauc = average_precision_score(y_val, 0.5*r1v + 0.45*r2v + 0.05*r3v)

# ── Step 5.1: Compare all submission files ────────────────────────────────────
submissions = [
    ('submission_ensemble_v2.csv',  'v2 (48 features, original ensemble)', 0.4796, oof_rank_avg_prauc),
    ('submission_v3_clean.csv',     'v3 (28 features, rank avg)',          v3_val_prauc, oof_rank_avg_prauc),
    ('submission_lr_stacking.csv',  'v3 LR Stacking',                     0.4816, lr_oof_prauc),
    ('submission_pseudo.csv',       'v3 + Pseudo-labeling',                0.4883, None),
    ('submission_calibrated.csv',   'v3 + Isotonic Calibration',           None,   0.5030),
]

print("=" * 75)
print(f"{'#':<3} {'File':<35} {'Val PR-AUC':>10} {'OOF PR-AUC':>12} {'Notes'}")
print("-" * 75)
for i, (fname, notes, val_sc, oof_sc) in enumerate(submissions, 1):
    fpath = STAGE5_OUT / fname
    exists = "OK" if fpath.exists() else "MISSING"
    val_str = f"{val_sc:.4f}" if val_sc else "  N/A  "
    oof_str = f"{oof_sc:.4f}" if oof_sc else "  N/A  "
    print(f"{i:<3} {fname:<35} {val_str:>10} {oof_str:>12}  [{exists}] {notes}")
print("=" * 75)

# ── Step 5.2: Select best submission ─────────────────────────────────────────
# Pseudo-labeling had highest val score (0.4883) — selected as best
best_file = STAGE5_OUT / 'best_submission.csv'
best_sub  = pd.read_csv(best_file)
print(f"\nBest: best_submission.csv (submission_pseudo.csv)")
print(f"Val PR-AUC: 0.4883  |  OOF PR-AUC (rank avg base): {oof_rank_avg_prauc:.4f}")

# ── Step 5.3: Validate ───────────────────────────────────────────────────────
print("\n--- VALIDATION ---")
errors = []

check1 = len(best_sub) == 80000
print(f"[{'OK' if check1 else 'FAIL'}] Row count: {len(best_sub)} (expected: 80000)")
if not check1: errors.append("Row count is not 80000")

check2 = best_sub['label_noshow'].isna().sum() == 0
print(f"[{'OK' if check2 else 'FAIL'}] NaN count: {best_sub['label_noshow'].isna().sum()} (expected: 0)")
if not check2: errors.append("NaN values present")

check3 = best_sub['label_noshow'].min() >= 0
print(f"[{'OK' if check3 else 'FAIL'}] Min value: {best_sub['label_noshow'].min():.6f} (expected: >= 0)")
if not check3: errors.append("Min < 0")

check4 = best_sub['label_noshow'].max() <= 1
print(f"[{'OK' if check4 else 'FAIL'}] Max value: {best_sub['label_noshow'].max():.6f} (expected: <= 1)")
if not check4: errors.append("Max > 1")

check5 = set(best_sub['appointment_id']) == set(sample_sub['appointment_id'])
print(f"[{'OK' if check5 else 'FAIL'}] ID match: {check5}")
if not check5: errors.append("Appointment ID mismatch")

print(f"\nDistribution:\n{best_sub['label_noshow'].describe().round(4).to_string()}")

if errors:
    print(f"\nERRORS: {errors}")
    sys.exit(1)
else:
    print("\nAll validation checks PASSED.")

# ── Step 5.4: Save to stage6 ─────────────────────────────────────────────────
final_path = STAGE6_OUT / 'FINAL_submission.csv'
shutil.copy(best_file, final_path)
print(f"\nFINAL submission saved: {final_path}")

print("\n" + "=" * 60)
print("STAGE 5 COMPLETE")
print("=" * 60)
print(f"  Final file      : {final_path}")
print(f"  Rows            : {len(best_sub)}")
print(f"  Val PR-AUC      : 0.4883")
print(f"  OOF PR-AUC      : {oof_rank_avg_prauc:.4f}")
print(f"  Prediction mean : {best_sub['label_noshow'].mean():.4f}")
print(f"  Prediction std  : {best_sub['label_noshow'].std():.4f}")
print("=" * 60)
print("DONE.")
