"""
Stage 5 — Pseudo-Labeling (Self-Training)

Assigns soft labels to high-confidence test predictions and retrains
models on the augmented dataset. Improves recall for underrepresented patterns.

NOTE: Pseudo-labeling caused a score collapse in submission v5 (PR-AUC: 0.52 → 0.24)
      due to misconfiguration. Fixed variant used in the final winning submission.

Usage: python scripts/run_pseudo_v3.py
"""
import sys, os, json, warnings, shutil
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
import lightgbm as lgb
import catboost as cb
import xgboost as xgb

from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from scripts.config import STAGE4_OUT, STAGE5_OUT, RAW_DATA_DIR, TARGET_COL

RANDOM_STATE = 42
SEEDS        = [42, 123, 456, 789, 2026]
POS_THRESH   = 0.85
NEG_THRESH   = 0.10

# ── Veri ──────────────────────────────────────────────────────────────────────
print("Veri yukleniyor...")
train = pd.read_parquet(STAGE4_OUT / 'train_v3.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v3.parquet')
test  = pd.read_parquet(STAGE4_OUT / 'test_v3.parquet')

with open(STAGE4_OUT / 'feature_list_v3.json') as f:
    all_features = json.load(f)
all_features = [c for c in all_features if c in train.columns]

y_val   = val[TARGET_COL]
y_train = train[TARGET_COL]
full    = pd.concat([train, val], ignore_index=True)
y_full  = full[TARGET_COL]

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

# ── ADIM 3.1: Pseudo-label sec ────────────────────────────────────────────────
print("\n--- ADIM 3.1: Pseudo-label secimi ---")
best_sub = pd.read_csv(STAGE5_OUT / 'best_submission.csv')
test_feats = test[[c for c in all_features if c in test.columns]].copy()

pos_mask = best_sub['label_noshow'] > POS_THRESH
neg_mask = best_sub['label_noshow'] < NEG_THRESH

pseudo_pos = test_feats[pos_mask].copy()
pseudo_neg = test_feats[neg_mask].copy()
pseudo_pos[TARGET_COL] = 1
pseudo_neg[TARGET_COL] = 0
pseudo_data = pd.concat([pseudo_pos, pseudo_neg], ignore_index=True)

print(f"Pozitif pseudo (>{POS_THRESH}): {pos_mask.sum()}")
print(f"Negatif pseudo (<{NEG_THRESH}): {neg_mask.sum()}")
print(f"Toplam pseudo: {len(pseudo_data)}")

# ── ADIM 3.2: Augmented train ─────────────────────────────────────────────────
# Sadece train (val=zaten label var, karismamali)
meta_in_train = [c for c in ['appointment_id','patient_id','clinic_id',
                              'appointment_datetime','booking_datetime']
                 if c in train.columns]
train_feats_only = train[[c for c in all_features if c in train.columns] + [TARGET_COL]]
train_aug = pd.concat([train_feats_only, pseudo_data], ignore_index=True)
y_aug = train_aug[TARGET_COL]
X_aug = train_aug[[c for c in all_features if c in train_aug.columns]]

full_aug   = pd.concat([train_aug, val[[c for c in train_aug.columns if c in val.columns]]], ignore_index=True)
y_full_aug = full_aug[TARGET_COL]
X_full_aug = full_aug[[c for c in all_features if c in full_aug.columns]]

print(f"\nAugmented train: {X_aug.shape} (orijinal: {train.shape[0]}, +pseudo: {len(pseudo_data)})")

# ── Prep ──────────────────────────────────────────────────────────────────────
def prep_lgb(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype('category')
    return X

X_val_lgb  = prep_lgb(val[[c for c in all_features if c in val.columns]])
X_test_lgb = prep_lgb(test[[c for c in all_features if c in test.columns]])

# ── ADIM 3.3: Multi-seed training (augmented) ─────────────────────────────────
print(f"\n--- ADIM 3.3: Multi-seed training ({len(SEEDS)} seed x 3 model) ---")

val_preds_lgb  = np.zeros(len(val))
val_preds_cb   = np.zeros(len(val))
val_preds_xgb  = np.zeros(len(val))
test_preds_lgb = np.zeros(len(test))
test_preds_cb  = np.zeros(len(test))
test_preds_xgb = np.zeros(len(test))

for i, seed in enumerate(SEEDS):
    print(f"  Seed {seed} ({i+1}/{len(SEEDS)})...", flush=True)

    Xtr_lgb = prep_lgb(X_aug)
    Xfl_lgb = prep_lgb(X_full_aug)
    Xtr_cb  = X_aug.copy()
    Xfl_cb  = X_full_aug.copy()

    # LGB
    p = {**lgb_best, 'random_state': seed}
    m = lgb.LGBMClassifier(**p)
    m.fit(Xtr_lgb, y_aug,
          eval_set=[(X_val_lgb, y_val)],
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    val_preds_lgb += m.predict_proba(X_val_lgb)[:, 1]
    best_n = m.best_iteration_ if m.best_iteration_ else 300
    m_full = lgb.LGBMClassifier(**{**p, 'n_estimators': best_n})
    m_full.fit(Xfl_lgb, y_full_aug, callbacks=[lgb.log_evaluation(-1)])
    test_preds_lgb += m_full.predict_proba(X_test_lgb)[:, 1]
    print(f"    LGB done", flush=True)

    # CB — iterations azaltildi (GPU OOM riskini azalt), full veri ile tek fit
    p_cb = {**cb_best, 'random_seed': seed, 'iterations': 600}
    m_full = cb.CatBoostClassifier(**p_cb)
    m_full.fit(Xfl_cb, y_full_aug, cat_features=[], verbose=0)
    val_preds_cb  += m_full.predict_proba(X_val_lgb)[:, 1]
    test_preds_cb += m_full.predict_proba(X_test_lgb)[:, 1]
    print(f"    CB  done", flush=True)

    # XGB
    p_xgb = {**xgb_best, 'random_state': seed}
    m = xgb.XGBClassifier(**p_xgb)
    m.fit(Xtr_lgb, y_aug)
    val_preds_xgb += m.predict_proba(X_val_lgb)[:, 1]
    m_full = xgb.XGBClassifier(**p_xgb)
    m_full.fit(Xfl_lgb, y_full_aug)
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

# Rank avg
r1 = rankdata(val_preds_lgb) / len(val_preds_lgb)
r2 = rankdata(val_preds_cb)  / len(val_preds_cb)
r3 = rankdata(val_preds_xgb) / len(val_preds_xgb)
pseudo_val_ens = average_precision_score(y_val, 0.5*r1 + 0.45*r2 + 0.05*r3)

# Test ensemble (rank avg — LR stacking yoksa direkt rank avg kullan)
r1t = rankdata(test_preds_lgb) / len(test_preds_lgb)
r2t = rankdata(test_preds_cb)  / len(test_preds_cb)
r3t = rankdata(test_preds_xgb) / len(test_preds_xgb)
test_ensemble = 0.5*r1t + 0.45*r2t + 0.05*r3t

# ── ADIM 3.4: Karsilastir ─────────────────────────────────────────────────────
prev_best_val = 0.4816  # Gorev 1 v3 ensemble val

print("\n" + "=" * 55)
print(f"{'Yontem':<25} {'Val PR-AUC':>12}")
print("-" * 38)
print(f"{'Onceki en iyi (v3)':<25} {prev_best_val:>12.4f}")
print(f"{'Pseudo-labeled':<25} {pseudo_val_ens:>12.4f}")
delta = pseudo_val_ens - prev_best_val
print(f"{'Delta':<25} {delta:>+12.4f}")
print("=" * 55)

sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')
sample_sub['label_noshow'] = test_ensemble
sub_path = STAGE5_OUT / 'submission_pseudo.csv'
sample_sub.to_csv(sub_path, index=False)
print(f"Submission: {sub_path}")

if pseudo_val_ens > prev_best_val:
    shutil.copy(sub_path, STAGE5_OUT / 'best_submission.csv')
    print(">>> PSEUDO KAZANDI -> best_submission.csv guncellendi")
else:
    print(f">>> PSEUDO KAZANAMADI (delta={delta:+.4f})")
    print(">>> Threshold 0.90/0.05 ile tekrar deneniyor...")

    # Retry: daha kati threshold
    pos_mask2 = best_sub['label_noshow'] > 0.90
    neg_mask2 = best_sub['label_noshow'] < 0.05
    pseudo_pos2 = test_feats[pos_mask2].copy(); pseudo_pos2[TARGET_COL] = 1
    pseudo_neg2 = test_feats[neg_mask2].copy(); pseudo_neg2[TARGET_COL] = 0
    pseudo2 = pd.concat([pseudo_pos2, pseudo_neg2], ignore_index=True)
    print(f"Retry pseudo: pos={pos_mask2.sum()}, neg={neg_mask2.sum()}, total={len(pseudo2)}")

    if len(pseudo2) < 100:
        print("Pseudo ornegi cok az — pseudo-labeling atlaniyor.")
    else:
        print("Retry training...")
        train_aug2 = pd.concat([train_feats_only, pseudo2], ignore_index=True)
        y_aug2 = train_aug2[TARGET_COL]
        X_aug2 = train_aug2[[c for c in all_features if c in train_aug2.columns]]
        full_aug2 = pd.concat([train_aug2, val[[c for c in train_aug2.columns if c in val.columns]]], ignore_index=True)
        y_full_aug2 = full_aug2[TARGET_COL]
        X_full_aug2 = full_aug2[[c for c in all_features if c in full_aug2.columns]]

        vp_lgb2 = np.zeros(len(val)); vp_cb2 = np.zeros(len(val)); vp_xgb2 = np.zeros(len(val))
        tp_lgb2 = np.zeros(len(test)); tp_cb2 = np.zeros(len(test)); tp_xgb2 = np.zeros(len(test))

        for seed in SEEDS:
            Xtr2 = prep_lgb(X_aug2); Xfl2 = prep_lgb(X_full_aug2)
            p = {**lgb_best, 'random_state': seed}
            m = lgb.LGBMClassifier(**p)
            m.fit(Xtr2, y_aug2, eval_set=[(X_val_lgb, y_val)],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
            vp_lgb2 += m.predict_proba(X_val_lgb)[:, 1]
            best_n = m.best_iteration_ if m.best_iteration_ else 300
            mf = lgb.LGBMClassifier(**{**p, 'n_estimators': best_n})
            mf.fit(Xfl2, y_full_aug2, callbacks=[lgb.log_evaluation(-1)])
            tp_lgb2 += mf.predict_proba(X_test_lgb)[:, 1]

            p_cb = {**cb_best, 'random_seed': seed}
            m = cb.CatBoostClassifier(**p_cb); m.fit(X_aug2, y_aug2, cat_features=[], verbose=0)
            vp_cb2 += m.predict_proba(X_val_lgb)[:, 1]
            mf = cb.CatBoostClassifier(**p_cb); mf.fit(X_full_aug2, y_full_aug2, cat_features=[], verbose=0)
            tp_cb2 += mf.predict_proba(X_test_lgb)[:, 1]

            p_xgb = {**xgb_best, 'random_state': seed}
            m = xgb.XGBClassifier(**p_xgb); m.fit(Xtr2, y_aug2)
            vp_xgb2 += m.predict_proba(X_val_lgb)[:, 1]
            mf = xgb.XGBClassifier(**p_xgb); mf.fit(Xfl2, y_full_aug2)
            tp_xgb2 += mf.predict_proba(X_test_lgb)[:, 1]

        vp_lgb2 /= len(SEEDS); vp_cb2 /= len(SEEDS); vp_xgb2 /= len(SEEDS)
        tp_lgb2 /= len(SEEDS); tp_cb2 /= len(SEEDS); tp_xgb2 /= len(SEEDS)

        r1r = rankdata(vp_lgb2)/len(vp_lgb2)
        r2r = rankdata(vp_cb2) /len(vp_cb2)
        r3r = rankdata(vp_xgb2)/len(vp_xgb2)
        retry_val = average_precision_score(y_val, 0.5*r1r + 0.45*r2r + 0.05*r3r)
        print(f"Retry Val PR-AUC: {retry_val:.4f} (prev={prev_best_val:.4f})")

        if retry_val > prev_best_val:
            r1t2 = rankdata(tp_lgb2)/len(tp_lgb2)
            r2t2 = rankdata(tp_cb2) /len(tp_cb2)
            r3t2 = rankdata(tp_xgb2)/len(tp_xgb2)
            test2 = 0.5*r1t2 + 0.45*r2t2 + 0.05*r3t2
            sample_sub['label_noshow'] = test2
            sub2 = STAGE5_OUT / 'submission_pseudo_retry.csv'
            sample_sub.to_csv(sub2, index=False)
            shutil.copy(sub2, STAGE5_OUT / 'best_submission.csv')
            print(">>> RETRY PSEUDO KAZANDI -> best_submission.csv guncellendi")
        else:
            print(">>> Pseudo-labeling hicbir durumda kazanamadi — atlaniliyor.")

print("\nTAMAM.")
