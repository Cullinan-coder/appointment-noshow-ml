"""
Stage 5 — LR Stacking (Meta-Learner)

Collects OOF predictions from LGB/CB/XGB, trains a Logistic Regression
meta-learner, and compares stacking vs. rank averaging on validation PR-AUC.

NOTE: Stacking did not outperform rank averaging in final experiments.
      Result used only for comparison purposes.

Usage: python scripts/run_stacking_v3.py
"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
import lightgbm as lgb
import catboost as cb
import xgboost as xgb

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from scripts.config import STAGE4_OUT, STAGE5_OUT, RAW_DATA_DIR, TARGET_COL

RANDOM_STATE = 42
N_SPLITS     = 5
SEEDS        = [42, 123, 456, 789, 2026]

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

def prep_lgb(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype('category')
    return X

X_full_lgb = prep_lgb(full[all_features])
X_test_lgb = prep_lgb(test[[c for c in all_features if c in test.columns]])
X_full_cb  = full[all_features].copy()
X_test_cb  = test[[c for c in all_features if c in test.columns]].copy()

print(f"Full: {full.shape}, Features: {len(all_features)}")

# ── Params yukle ──────────────────────────────────────────────────────────────
with open(STAGE5_OUT / 'best_params_lgbm.json') as f:
    lgb_best = json.load(f)
with open(STAGE5_OUT / 'best_params_catboost_v3.json') as f:
    cb_best = json.load(f)
with open(STAGE5_OUT / 'best_params_xgboost_v3.json') as f:
    xgb_best_raw = json.load(f)

xgb_best = {**xgb_best_raw}
xgb_best.pop('eval_metric', None)
xgb_best['verbosity'] = 0

# ── ADIM 2.1: OOF tahminleri (5-fold x 5-seed ortalama) ──────────────────────
print("\n--- OOF tahminleri toplaniyor (5-fold x 5-seed) ---")

oof_lgb  = np.zeros(len(full))
oof_cb   = np.zeros(len(full))
oof_xgb  = np.zeros(len(full))
test_lgb = np.zeros(len(test))
test_cb  = np.zeros(len(test))
test_xgb = np.zeros(len(test))

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

for seed in SEEDS:
    print(f"  Seed {seed}...", flush=True)
    _oof_lgb = np.zeros(len(full))
    _oof_cb  = np.zeros(len(full))
    _oof_xgb = np.zeros(len(full))
    _test_lgb = np.zeros(len(test))
    _test_cb  = np.zeros(len(test))
    _test_xgb = np.zeros(len(test))

    for fold, (tr_idx, vl_idx) in enumerate(skf.split(X_full_lgb, y_full)):
        Xtr_lgb = X_full_lgb.iloc[tr_idx]
        Xvl_lgb = X_full_lgb.iloc[vl_idx]
        Xtr_cb  = X_full_cb.iloc[tr_idx]
        Xvl_cb  = X_full_cb.iloc[vl_idx]
        ytr = y_full.iloc[tr_idx]
        yvl = y_full.iloc[vl_idx]

        # LGB
        p = {**lgb_best, 'random_state': seed}
        m = lgb.LGBMClassifier(**p)
        m.fit(Xtr_lgb, ytr,
              eval_set=[(Xvl_lgb, yvl)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        _oof_lgb[vl_idx] = m.predict_proba(Xvl_lgb)[:, 1]
        _test_lgb += m.predict_proba(X_test_lgb)[:, 1] / N_SPLITS

        # CB
        p_cb = {**cb_best, 'random_seed': seed}
        m = cb.CatBoostClassifier(**p_cb)
        m.fit(Xtr_cb, ytr, cat_features=[], verbose=0)
        _oof_cb[vl_idx] = m.predict_proba(Xvl_cb)[:, 1]
        _test_cb += m.predict_proba(X_test_cb)[:, 1] / N_SPLITS

        # XGB
        p_xgb = {**xgb_best, 'random_state': seed}
        m = xgb.XGBClassifier(**p_xgb)
        m.fit(Xtr_lgb, ytr)
        _oof_xgb[vl_idx] = m.predict_proba(Xvl_lgb)[:, 1]
        _test_xgb += m.predict_proba(X_test_lgb)[:, 1] / N_SPLITS

        print(f"    fold {fold+1}/5 done", flush=True)

    oof_lgb  += _oof_lgb  / len(SEEDS)
    oof_cb   += _oof_cb   / len(SEEDS)
    oof_xgb  += _oof_xgb  / len(SEEDS)
    test_lgb += _test_lgb / len(SEEDS)
    test_cb  += _test_cb  / len(SEEDS)
    test_xgb += _test_xgb / len(SEEDS)

# OOF bireysel skorlar
oof_lgb_auc  = average_precision_score(y_full, oof_lgb)
oof_cb_auc   = average_precision_score(y_full, oof_cb)
oof_xgb_auc  = average_precision_score(y_full, oof_xgb)
print(f"\nOOF PR-AUC  LGB: {oof_lgb_auc:.4f}  CB: {oof_cb_auc:.4f}  XGB: {oof_xgb_auc:.4f}")

# ── Rank averaging OOF skoru ──────────────────────────────────────────────────
print("\n--- Rank Averaging OOF ---")
# Val preds yuklenerek (Gorev 1'den) onceki rank avg skoru
val_preds_lgb = np.load(STAGE5_OUT / 'val_preds_lgbm_v3.npy')
val_preds_cb  = np.load(STAGE5_OUT / 'val_preds_catboost_v3.npy')
val_preds_xgb = np.load(STAGE5_OUT / 'val_preds_xgboost_v3.npy')
y_val = val[TARGET_COL]

r1 = rankdata(val_preds_lgb) / len(val_preds_lgb)
r2 = rankdata(val_preds_cb)  / len(val_preds_cb)
r3 = rankdata(val_preds_xgb) / len(val_preds_xgb)
rank_avg_val = average_precision_score(y_val, 0.5*r1 + 0.45*r2 + 0.05*r3)
print(f"Rank Avg Val PR-AUC (v3 best): 0.4816")

# OOF rank averaging
r1_oof = rankdata(oof_lgb)  / len(oof_lgb)
r2_oof = rankdata(oof_cb)   / len(oof_cb)
r3_oof = rankdata(oof_xgb)  / len(oof_xgb)
rank_avg_oof = average_precision_score(y_full, 0.5*r1_oof + 0.45*r2_oof + 0.05*r3_oof)
print(f"Rank Avg OOF PR-AUC: {rank_avg_oof:.4f}")

# ── ADIM 2.2: LR Stacking ────────────────────────────────────────────────────
print("\n--- LR Stacking ---")
X_meta = np.column_stack([oof_lgb, oof_cb, oof_xgb])

lr = LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE)
lr_oof_pred = cross_val_predict(
    lr, X_meta, y_full,
    cv=StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE),
    method='predict_proba'
)[:, 1]
lr_oof_prauc = average_precision_score(y_full, lr_oof_pred)
print(f"LR Stacking OOF PR-AUC: {lr_oof_prauc:.4f}")

# LR'yi tam datasette egit
lr.fit(X_meta, y_full)
print(f"LR Katsayilari: LGB={lr.coef_[0][0]:.4f}, CB={lr.coef_[0][1]:.4f}, XGB={lr.coef_[0][2]:.4f}")

# ── ADIM 2.3: Test tahminleri ─────────────────────────────────────────────────
test_meta = np.column_stack([test_lgb, test_cb, test_xgb])
lr_test_pred = lr.predict_proba(test_meta)[:, 1]

# ── ADIM 2.4: Karsilastirma ───────────────────────────────────────────────────
print("\n" + "=" * 55)
print(f"{'Yontem':<25} {'OOF PR-AUC':>12}")
print("-" * 38)
print(f"{'Rank Averaging':<25} {rank_avg_oof:>12.4f}")
print(f"{'LR Stacking':<25} {lr_oof_prauc:>12.4f}")
print("=" * 55)

# Kazani sec
if lr_oof_prauc > rank_avg_oof:
    best_test = lr_test_pred
    winner = "LR Stacking"
    print(f">>> LR STACKING KAZANDI (+{lr_oof_prauc - rank_avg_oof:.4f})")
else:
    best_test = 0.5*(rankdata(test_lgb)/len(test_lgb)) + \
                0.45*(rankdata(test_cb)/len(test_cb)) + \
                0.05*(rankdata(test_xgb)/len(test_xgb))
    winner = "Rank Averaging"
    print(f">>> RANK AVERAGING KORUNUYOR (+{rank_avg_oof - lr_oof_prauc:.4f})")

# Submission kaydet
sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')
sample_sub['label_noshow'] = best_test
sub_path = STAGE5_OUT / 'submission_lr_stacking.csv'
sample_sub.to_csv(sub_path, index=False)

# best_submission guncelle
import shutil
if lr_oof_prauc > rank_avg_oof:
    shutil.copy(sub_path, STAGE5_OUT / 'best_submission.csv')
    print(f"best_submission.csv = LR Stacking")
else:
    print(f"best_submission.csv degismedi (Rank Averaging v3)")

# Ara vektorleri kaydet (Gorev 3 icin)
np.save(STAGE5_OUT / 'oof_lgbm_v3.npy',     oof_lgb)
np.save(STAGE5_OUT / 'oof_catboost_v3.npy',  oof_cb)
np.save(STAGE5_OUT / 'oof_xgboost_v3.npy',   oof_xgb)
np.save(STAGE5_OUT / 'test_lgbm_oof_v3.npy', test_lgb)
np.save(STAGE5_OUT / 'test_cb_oof_v3.npy',   test_cb)
np.save(STAGE5_OUT / 'test_xgb_oof_v3.npy',  test_xgb)

print(f"\nSubmission: {sub_path}")
print("TAMAM.")
