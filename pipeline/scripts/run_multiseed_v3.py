"""
Multi-seed Training v3 — loads pre-saved Optuna parameters, runs multi-seed
training and rank-averaging ensemble on the v3 feature set.

NOTE: Experimental iteration script. Requires Stage 5 Optuna output
      (best_params_*.json) to be present in processed_data/stage5/.

Usage: python scripts/run_multiseed_v3.py
"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
import lightgbm as lgb
import catboost as cb
import xgboost as xgb

from scipy.stats import rankdata, spearmanr
from sklearn.metrics import average_precision_score
from scripts.config import STAGE4_OUT, STAGE5_OUT, RAW_DATA_DIR, TARGET_COL

SEEDS = [42, 123, 456, 789, 2026]

# ── Veri ──────────────────────────────────────────────────────────────────────
print("Veri yukleniyor...")
train = pd.read_parquet(STAGE4_OUT / 'train_v3.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v3.parquet')
test  = pd.read_parquet(STAGE4_OUT / 'test_v3.parquet')

with open(STAGE4_OUT / 'feature_list_v3.json') as f:
    all_features = json.load(f)
all_features = [c for c in all_features if c in train.columns]

full   = pd.concat([train, val], ignore_index=True)
y_full = full[TARGET_COL]
y_train = train[TARGET_COL]
y_val   = val[TARGET_COL]

print(f"Features: {len(all_features)}")

# ── Prep ──────────────────────────────────────────────────────────────────────
def prep_lgb(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype('category')
    return X

X_full_lgb  = prep_lgb(full[all_features])
X_train_lgb = prep_lgb(train[all_features])
X_val_lgb   = prep_lgb(val[all_features])
X_test_lgb  = prep_lgb(test[[c for c in all_features if c in test.columns]])

cb_cat_cols = []  # v3'te ham kategorik yok
X_full_cb   = full[all_features].copy()
X_train_cb  = train[all_features].copy()
X_val_cb    = val[all_features].copy()
X_test_cb   = test[[c for c in all_features if c in test.columns]].copy()

# ── Params yukle ──────────────────────────────────────────────────────────────
with open(STAGE5_OUT / 'best_params_lgbm.json') as f:
    lgb_best = json.load(f)
with open(STAGE5_OUT / 'best_params_catboost_v3.json') as f:
    cb_best = json.load(f)
with open(STAGE5_OUT / 'best_params_xgboost_v3.json') as f:
    xgb_best = json.load(f)

print(f"LGB best: {lgb_best}")
print(f"CB  best: {cb_best}")
print(f"XGB best: {xgb_best}")

# Optuna CV skorlarini ekranda goster
print("\n--- Optuna CV Sonuclari ---")
print("LGB CV (onceden): 0.5049  (params degismedi)")

# ── Multi-seed ────────────────────────────────────────────────────────────────
print(f"\n--- Multi-seed training ({len(SEEDS)} seed x 3 model) ---")

val_preds_lgb  = np.zeros(len(val))
val_preds_cb   = np.zeros(len(val))
val_preds_xgb  = np.zeros(len(val))
test_preds_lgb = np.zeros(len(test))
test_preds_cb  = np.zeros(len(test))
test_preds_xgb = np.zeros(len(test))

for i, seed in enumerate(SEEDS):
    print(f"  Seed {seed} ({i+1}/{len(SEEDS)})...", flush=True)

    # LGB
    p = {**lgb_best, 'random_state': seed}
    m = lgb.LGBMClassifier(**p)
    m.fit(X_train_lgb, y_train,
          eval_set=[(X_val_lgb, y_val)],
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    val_preds_lgb += m.predict_proba(X_val_lgb)[:, 1]
    best_n_lgb = m.best_iteration_ if m.best_iteration_ else 300
    m_full = lgb.LGBMClassifier(**{**p, 'n_estimators': best_n_lgb})
    m_full.fit(X_full_lgb, y_full, callbacks=[lgb.log_evaluation(-1)])
    test_preds_lgb += m_full.predict_proba(X_test_lgb)[:, 1]
    print(f"    LGB done  (best_iter={best_n_lgb})", flush=True)

    # CB
    p_cb = {**cb_best, 'random_seed': seed}
    m = cb.CatBoostClassifier(**p_cb)
    m.fit(X_train_cb, y_train, cat_features=cb_cat_cols, verbose=0)
    val_preds_cb += m.predict_proba(X_val_cb)[:, 1]
    m_full = cb.CatBoostClassifier(**p_cb)
    m_full.fit(X_full_cb, y_full, cat_features=cb_cat_cols, verbose=0)
    test_preds_cb += m_full.predict_proba(X_test_cb)[:, 1]
    print(f"    CB  done", flush=True)

    # XGB (early stopping YOK — n_estimators sabit)
    p_xgb = {**xgb_best, 'random_state': seed}
    p_xgb.pop('eval_metric', None)
    p_xgb['verbosity'] = 0
    m = xgb.XGBClassifier(**p_xgb)
    m.fit(X_train_lgb, y_train)
    val_preds_xgb += m.predict_proba(X_val_lgb)[:, 1]
    m_full = xgb.XGBClassifier(**p_xgb)
    m_full.fit(X_full_lgb, y_full)
    test_preds_xgb += m_full.predict_proba(X_test_lgb)[:, 1]
    print(f"    XGB done", flush=True)

val_preds_lgb  /= len(SEEDS)
val_preds_cb   /= len(SEEDS)
val_preds_xgb  /= len(SEEDS)
test_preds_lgb /= len(SEEDS)
test_preds_cb  /= len(SEEDS)
test_preds_xgb /= len(SEEDS)

val_lgb = average_precision_score(y_val, val_preds_lgb)
val_cb  = average_precision_score(y_val, val_preds_cb)
val_xgb = average_precision_score(y_val, val_preds_xgb)
print(f"\nVal PR-AUC  LGB: {val_lgb:.4f}  CB: {val_cb:.4f}  XGB: {val_xgb:.4f}")

# ── Agirlik optimizasyonu ─────────────────────────────────────────────────────
print("Agirlik optimizasyonu...")
best_score, best_w = 0, (0.33, 0.34, 0.33)
for w1 in np.arange(0.1, 0.7, 0.05):
    for w2 in np.arange(0.1, 0.7, 0.05):
        w3 = round(1.0 - w1 - w2, 4)
        if not (0.05 <= w3 <= 0.65):
            continue
        r1 = rankdata(val_preds_lgb) / len(val_preds_lgb)
        r2 = rankdata(val_preds_cb)  / len(val_preds_cb)
        r3 = rankdata(val_preds_xgb) / len(val_preds_xgb)
        sc = average_precision_score(y_val, w1*r1 + w2*r2 + w3*r3)
        if sc > best_score:
            best_score, best_w = sc, (round(w1,2), round(w2,2), round(w3,2))

print(f"En iyi agirliklar: LGB={best_w[0]}, CB={best_w[1]}, XGB={best_w[2]}")
print(f"Val Ensemble PR-AUC: {best_score:.4f}")

# ── Test submission ───────────────────────────────────────────────────────────
r1 = rankdata(test_preds_lgb) / len(test_preds_lgb)
r2 = rankdata(test_preds_cb)  / len(test_preds_cb)
r3 = rankdata(test_preds_xgb) / len(test_preds_xgb)
test_ensemble = best_w[0]*r1 + best_w[1]*r2 + best_w[2]*r3

np.save(STAGE5_OUT / 'val_preds_lgbm_v3.npy',     val_preds_lgb)
np.save(STAGE5_OUT / 'val_preds_catboost_v3.npy',  val_preds_cb)
np.save(STAGE5_OUT / 'val_preds_xgboost_v3.npy',   val_preds_xgb)
np.save(STAGE5_OUT / 'test_preds_lgbm_v3.npy',    test_preds_lgb)
np.save(STAGE5_OUT / 'test_preds_catboost_v3.npy', test_preds_cb)
np.save(STAGE5_OUT / 'test_preds_xgboost_v3.npy',  test_preds_xgb)

sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')
sample_sub['label_noshow'] = test_ensemble
sub_path = STAGE5_OUT / 'submission_v3_clean.csv'
sample_sub.to_csv(sub_path, index=False)

# Korelasyon
r_lgb_cb  = spearmanr(val_preds_lgb, val_preds_cb).correlation
r_lgb_xgb = spearmanr(val_preds_lgb, val_preds_xgb).correlation
r_cb_xgb  = spearmanr(val_preds_cb,  val_preds_xgb).correlation

# ── Rapor ─────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TAMAMLANDI")
print("=" * 60)
print(f"{'Metrik':<25} {'Eski v2':>10} {'Yeni v3':>10} {'Delta':>8}")
print("-" * 55)
print(f"{'Val LGB':<25} {'0.4768':>10} {val_lgb:>10.4f} {val_lgb-0.4768:>+8.4f}")
print(f"{'Val CB':<25} {'0.4793':>10} {val_cb:>10.4f} {val_cb-0.4793:>+8.4f}")
print(f"{'Val XGB':<25} {'0.4790':>10} {val_xgb:>10.4f} {val_xgb-0.4790:>+8.4f}")
print(f"{'Val Ensemble':<25} {'0.4796':>10} {best_score:>10.4f} {best_score-0.4796:>+8.4f}")
print(f"{'LGB-CB  Spearman':<25} {r_lgb_cb:>10.4f}")
print(f"{'LGB-XGB Spearman':<25} {r_lgb_xgb:>10.4f}")
print(f"{'CB-XGB  Spearman':<25} {r_cb_xgb:>10.4f}")
print(f"{'Ortalama r':<25} {(r_lgb_cb+r_lgb_xgb+r_cb_xgb)/3:>10.4f}")
print("=" * 60)
print(f"Agirliklar: LGB={best_w[0]}, CB={best_w[1]}, XGB={best_w[2]}")
print(f"Submission: {sub_path}")

import shutil
if best_score > 0.4796:
    shutil.copy(sub_path, STAGE5_OUT / 'best_submission.csv')
    print(">>> v3 KAZANDI -> best_submission.csv = v3")
else:
    shutil.copy(STAGE5_OUT / 'submission_ensemble_v2.csv', STAGE5_OUT / 'best_submission.csv')
    print(">>> v2 KORUNUYOR -> best_submission.csv = v2")
