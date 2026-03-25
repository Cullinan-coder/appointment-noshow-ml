"""
Stage 5 — Probability Calibration (Isotonic Regression)

Fits an isotonic calibration model on OOF predictions and applies it
to the test set to improve probability reliability (reliability curves).

Usage: python scripts/run_calibration_v3.py
"""
import sys, os, json, warnings, shutil
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata
from scripts.config import STAGE4_OUT, STAGE5_OUT, RAW_DATA_DIR, TARGET_COL

print("Veri yukleniyor...")
train = pd.read_parquet(STAGE4_OUT / 'train_v3.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v3.parquet')
full  = pd.concat([train, val], ignore_index=True)
y_full = full[TARGET_COL]
y_val  = val[TARGET_COL]

# ── OOF tahminleri yukle (Gorev 2'den) ────────────────────────────────────────
print("OOF tahminleri yukleniyor...")
oof_lgb = np.load(STAGE5_OUT / 'oof_lgbm_v3.npy')
oof_cb  = np.load(STAGE5_OUT / 'oof_catboost_v3.npy')
oof_xgb = np.load(STAGE5_OUT / 'oof_xgboost_v3.npy')

test_lgb = np.load(STAGE5_OUT / 'test_lgbm_oof_v3.npy')
test_cb  = np.load(STAGE5_OUT / 'test_cb_oof_v3.npy')
test_xgb = np.load(STAGE5_OUT / 'test_xgb_oof_v3.npy')

print(f"OOF shapes: LGB={oof_lgb.shape}, CB={oof_cb.shape}, XGB={oof_xgb.shape}")

# ── Rank avg ensemble OOF ─────────────────────────────────────────────────────
r1 = rankdata(oof_lgb)  / len(oof_lgb)
r2 = rankdata(oof_cb)   / len(oof_cb)
r3 = rankdata(oof_xgb)  / len(oof_xgb)
oof_ensemble = 0.5*r1 + 0.45*r2 + 0.05*r3

r1t = rankdata(test_lgb) / len(test_lgb)
r2t = rankdata(test_cb)  / len(test_cb)
r3t = rankdata(test_xgb) / len(test_xgb)
test_ensemble = 0.5*r1t + 0.45*r2t + 0.05*r3t

uncal_oof_prauc = average_precision_score(y_full, oof_ensemble)
print(f"\nUncalibrated OOF PR-AUC (rank avg): {uncal_oof_prauc:.4f}")

# ── ADIM 4.1: Isotonic Regression ─────────────────────────────────────────────
print("\n--- Isotonic Regression Calibration ---")

# Cross-val calibration (OOF uzerinde)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cal_oof = np.zeros(len(y_full))

for tr_idx, vl_idx in skf.split(oof_ensemble, y_full):
    iso = IsotonicRegression(out_of_bounds='clip')
    iso.fit(oof_ensemble[tr_idx], y_full.iloc[tr_idx])
    cal_oof[vl_idx] = iso.transform(oof_ensemble[vl_idx])

cal_oof_prauc = average_precision_score(y_full, cal_oof)
print(f"Calibrated OOF PR-AUC  : {cal_oof_prauc:.4f}")

# Test icin: tam OOF'ta egit, test'e uygula
iso_full = IsotonicRegression(out_of_bounds='clip')
iso_full.fit(oof_ensemble, y_full)
cal_test = iso_full.transform(test_ensemble)

# ── ADIM 4.2: Karsilastir ─────────────────────────────────────────────────────
delta = cal_oof_prauc - uncal_oof_prauc
print("\n" + "=" * 50)
print(f"{'Yontem':<28} {'OOF PR-AUC':>10}")
print("-" * 40)
print(f"{'Uncalibrated (rank avg)':<28} {uncal_oof_prauc:>10.4f}")
print(f"{'Isotonic Calibration':<28} {cal_oof_prauc:>10.4f}")
print(f"{'Delta':<28} {delta:>+10.4f}")
print("=" * 50)

sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')

if cal_oof_prauc > uncal_oof_prauc:
    sample_sub['label_noshow'] = cal_test
    sub_path = STAGE5_OUT / 'submission_calibrated.csv'
    sample_sub.to_csv(sub_path, index=False)
    # best_submission guncelle
    shutil.copy(sub_path, STAGE5_OUT / 'best_submission.csv')
    print(f">>> KALIBRASYON KAZANDI -> best_submission.csv = calibrated")
    print(f"    Submission: {sub_path}")
else:
    print(f">>> Kalibrasyon kazanamadi (delta={delta:+.4f}) — atlaniliyor.")
    print(f"    best_submission.csv degismedi.")

    # Yine de dosyayi kaydet (Gorev 5 tablosu icin)
    sample_sub['label_noshow'] = cal_test
    sub_path = STAGE5_OUT / 'submission_calibrated.csv'
    sample_sub.to_csv(sub_path, index=False)

print("\nTAMAM.")
