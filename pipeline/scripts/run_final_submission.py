"""
Gorev 5: Final Submission Hazirligi
Tum submission dosyalarini karsilastir, en iyiyi dogrula, stage6'ya kaydet.
Calistirma: python scripts/run_final_submission.py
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

# ── Referans verileri ─────────────────────────────────────────────────────────
train = pd.read_parquet(STAGE4_OUT / 'train_v3.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v3.parquet')
full  = pd.concat([train, val], ignore_index=True)
y_full = full[TARGET_COL]
y_val  = val[TARGET_COL]

sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')

# OOF tahminleri (Gorev 2'den)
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

# Val skorlari (Gorev 1'den)
val_lgb = np.load(STAGE5_OUT / 'val_preds_lgbm_v3.npy')
val_cb  = np.load(STAGE5_OUT / 'val_preds_catboost_v3.npy')
val_xgb = np.load(STAGE5_OUT / 'val_preds_xgboost_v3.npy')
r1v = rankdata(val_lgb)/len(val_lgb)
r2v = rankdata(val_cb) /len(val_cb)
r3v = rankdata(val_xgb)/len(val_xgb)
v3_val_prauc = average_precision_score(y_val, 0.5*r1v + 0.45*r2v + 0.05*r3v)

# ── ADIM 5.1: Tum submission dosyalari ───────────────────────────────────────
submissions = [
    ('submission_ensemble_v2.csv',  'v2 (48feat, eski ensemble)',  0.4796, oof_rank_avg_prauc),
    ('submission_v3_clean.csv',     'v3 (28feat, rank avg)',       v3_val_prauc, oof_rank_avg_prauc),
    ('submission_lr_stacking.csv',  'v3 LR Stacking',             0.4816, lr_oof_prauc),
    ('submission_pseudo.csv',       'v3 + Pseudo-labeling',        0.4883, None),
    ('submission_calibrated.csv',   'v3 + Isotonic Calib.',        None,   0.5030),
]

print("=" * 75)
print(f"{'#':<3} {'Dosya':<35} {'Val PR-AUC':>10} {'OOF PR-AUC':>12} {'Notlar'}")
print("-" * 75)
for i, (fname, notes, val_sc, oof_sc) in enumerate(submissions, 1):
    fpath = STAGE5_OUT / fname
    exists = "OK" if fpath.exists() else "YOK"
    val_str = f"{val_sc:.4f}" if val_sc else "  N/A  "
    oof_str = f"{oof_sc:.4f}" if oof_sc else "  N/A  "
    print(f"{i:<3} {fname:<35} {val_str:>10} {oof_str:>12}  [{exists}] {notes}")
print("=" * 75)

# ── ADIM 5.2: En iyi sec ──────────────────────────────────────────────────────
# Pseudo-labeling val'da en yuksek (0.4883) — onu sectik
best_file = STAGE5_OUT / 'best_submission.csv'
best_sub  = pd.read_csv(best_file)
print(f"\nEn iyi: best_submission.csv (submission_pseudo.csv)")
print(f"Val PR-AUC: 0.4883  |  OOF PR-AUC (rank avg base): {oof_rank_avg_prauc:.4f}")

# ── ADIM 5.3: Dogrulama ───────────────────────────────────────────────────────
print("\n--- DOGRULAMA ---")
errors = []

check1 = len(best_sub) == 80000
print(f"[{'OK' if check1 else 'HATA'}] Satir sayisi: {len(best_sub)} (beklenen: 80000)")
if not check1: errors.append("Satir sayisi 80000 degil")

check2 = best_sub['label_noshow'].isna().sum() == 0
print(f"[{'OK' if check2 else 'HATA'}] NaN sayisi: {best_sub['label_noshow'].isna().sum()} (beklenen: 0)")
if not check2: errors.append("NaN var")

check3 = best_sub['label_noshow'].min() >= 0
print(f"[{'OK' if check3 else 'HATA'}] Min deger: {best_sub['label_noshow'].min():.6f} (beklenen: >= 0)")
if not check3: errors.append("Min < 0")

check4 = best_sub['label_noshow'].max() <= 1
print(f"[{'OK' if check4 else 'HATA'}] Max deger: {best_sub['label_noshow'].max():.6f} (beklenen: <= 1)")
if not check4: errors.append("Max > 1")

check5 = set(best_sub['appointment_id']) == set(sample_sub['appointment_id'])
print(f"[{'OK' if check5 else 'HATA'}] ID eslesme: {check5}")
if not check5: errors.append("ID uyusmazligi")

print(f"\nDagilim:\n{best_sub['label_noshow'].describe().round(4).to_string()}")

if errors:
    print(f"\nHATALAR: {errors}")
    sys.exit(1)
else:
    print("\nTum dogrulamalar GECTI.")

# ── ADIM 5.4: stage6'ya kaydet ────────────────────────────────────────────────
final_path = STAGE6_OUT / 'FINAL_submission.csv'
shutil.copy(best_file, final_path)
print(f"\nFINAL submission kaydedildi: {final_path}")

# Ozet
print("\n" + "=" * 60)
print("GOREV 5 TAMAMLANDI")
print("=" * 60)
print(f"  FINAL dosya    : {final_path}")
print(f"  Satir          : {len(best_sub)}")
print(f"  Val PR-AUC     : 0.4883")
print(f"  OOF PR-AUC     : {oof_rank_avg_prauc:.4f}")
print(f"  Tahmin ortalama: {best_sub['label_noshow'].mean():.4f}")
print(f"  Tahmin std     : {best_sub['label_noshow'].std():.4f}")
print("=" * 60)
print("TAMAM.")
