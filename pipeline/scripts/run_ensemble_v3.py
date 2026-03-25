"""
Ensemble v3 — LGB (pre-tuned) + CB (new Optuna) + XGB (new Optuna)
Operates on the v3 feature set (28 features) with full GPU utilization.

NOTE: This is an experimental iteration script. For the canonical pipeline,
      use run_ensemble.py or python scripts/engine.py

Usage: python scripts/run_ensemble_v3.py
"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
import joblib
import lightgbm as lgb
import catboost as cb
import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from scripts.config import STAGE4_OUT, STAGE5_OUT, MODELS_DIR, RAW_DATA_DIR, TARGET_COL

RANDOM_STATE = 42
N_SPLITS     = 5
N_TRIALS     = 30
SEEDS        = [42, 123, 456, 789, 2026]

# ── Veri yukle ────────────────────────────────────────────────────────────────
print("=" * 60)
print("ADIM 0: Veri yukleniyor (v3)...")
print("=" * 60)

train = pd.read_parquet(STAGE4_OUT / 'train_v3.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v3.parquet')
test  = pd.read_parquet(STAGE4_OUT / 'test_v3.parquet')

with open(STAGE4_OUT / 'feature_list_v3.json', encoding='utf-8') as f:
    all_features = json.load(f)
all_features = [c for c in all_features if c in train.columns]

# LGBM/XGBoost: sadece numerik (categorikler TE'lerde zaten temsil ediliyor)
lgb_drop = []
lgb_features = [f for f in all_features if f not in lgb_drop]

# CatBoost: ayni set (v3'te ham kategorik yok, hepsi numerik/encoded)
cb_features  = lgb_features
cb_cat_cols  = [c for c in cb_features if not pd.api.types.is_numeric_dtype(train[c])]

full = pd.concat([train, val], ignore_index=True)
y_full = full[TARGET_COL]
y_train = train[TARGET_COL]
y_val   = val[TARGET_COL]

print(f"Train     : {train.shape}")
print(f"Val       : {val.shape}")
print(f"Full      : {full.shape}")
print(f"Features  : {len(lgb_features)}")
print(f"CB cat_cols: {cb_cat_cols}")

# ── Prep fonksiyonlari ────────────────────────────────────────────────────────
def prep_lgb(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype('category')
    return X

X_full_lgb  = prep_lgb(full[lgb_features])
X_train_lgb = prep_lgb(train[lgb_features])
X_val_lgb   = prep_lgb(val[lgb_features])
X_test_lgb  = prep_lgb(test[[c for c in lgb_features if c in test.columns]])

X_full_cb   = full[cb_features].copy()
X_train_cb  = train[cb_features].copy()
X_val_cb    = val[cb_features].copy()
X_test_cb   = test[[c for c in cb_features if c in test.columns]].copy()
for df in [X_full_cb, X_train_cb, X_val_cb, X_test_cb]:
    for c in cb_cat_cols:
        df[c] = df[c].astype(str)

# ── ADIM 1: LGB — mevcut Optuna params yukle ──────────────────────────────────
print("\n" + "=" * 60)
print("ADIM 1: LightGBM — mevcut best params yukleniyor...")
print("=" * 60)

with open(STAGE5_OUT / 'best_params_lgbm.json') as f:
    lgb_best = json.load(f)
print(f"LGB best params: {lgb_best}")

# LGB val score (tek model, kontrol)
_lgb_check = lgb.LGBMClassifier(**lgb_best)
_lgb_check.fit(X_train_lgb, y_train,
               eval_set=[(X_val_lgb, y_val)],
               callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
lgb_val_check = average_precision_score(y_val, _lgb_check.predict_proba(X_val_lgb)[:, 1])
print(f"LGB val PR-AUC (v3 check): {lgb_val_check:.4f}")

# ── ADIM 2: CatBoost Optuna ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"ADIM 2: CatBoost Optuna ({N_TRIALS} trial, {N_SPLITS}-fold, GPU)...")
print("=" * 60)

def cb_objective(trial):
    params = dict(
        random_seed      = RANDOM_STATE,
        task_type        = 'GPU',
        bootstrap_type   = 'Bernoulli',
        verbose          = 0,
        iterations       = trial.suggest_int('iterations', 300, 1500),
        learning_rate    = trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        depth            = trial.suggest_int('depth', 4, 8),
        l2_leaf_reg      = trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
        subsample        = trial.suggest_float('subsample', 0.6, 1.0),
        scale_pos_weight = trial.suggest_float('scale_pos_weight', 1.0, 5.0),
    )
    scores = []
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for tr_idx, vl_idx in skf.split(X_full_cb, y_full):
        m = cb.CatBoostClassifier(**params)
        m.fit(X_full_cb.iloc[tr_idx], y_full.iloc[tr_idx],
              cat_features=cb_cat_cols, verbose=0)
        scores.append(average_precision_score(
            y_full.iloc[vl_idx],
            m.predict_proba(X_full_cb.iloc[vl_idx])[:, 1]))
    return np.mean(scores)

cb_study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
cb_study.optimize(cb_objective, n_trials=N_TRIALS, show_progress_bar=True)
cb_best = cb_study.best_params
cb_best_val = cb_study.best_value
print(f"CB Optuna CV PR-AUC: {cb_best_val:.4f}")
print(f"CB best params: {cb_best}")

cb_full_params = dict(random_seed=RANDOM_STATE, task_type='GPU',
                       bootstrap_type='Bernoulli', verbose=0, **cb_best)

# ── ADIM 3: XGBoost Optuna ────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"ADIM 3: XGBoost Optuna ({N_TRIALS} trial, {N_SPLITS}-fold, GPU)...")
print("=" * 60)

def xgb_objective(trial):
    params = dict(
        objective         = 'binary:logistic',
        random_state      = RANDOM_STATE,
        n_estimators      = 1000,
        device            = 'cuda',
        tree_method       = 'hist',
        eval_metric       = 'aucpr',
        verbosity         = 0,
        learning_rate     = trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
        max_depth         = trial.suggest_int('max_depth', 3, 7),
        min_child_weight  = trial.suggest_int('min_child_weight', 1, 100),
        subsample         = trial.suggest_float('subsample', 0.55, 0.95),
        colsample_bytree  = trial.suggest_float('colsample_bytree', 0.3, 0.85),
        reg_alpha         = trial.suggest_float('reg_alpha', 1e-4, 15.0, log=True),
        reg_lambda        = trial.suggest_float('reg_lambda', 1e-4, 15.0, log=True),
        scale_pos_weight  = trial.suggest_float('scale_pos_weight', 1.0, 5.0),
    )
    scores = []
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for tr_idx, vl_idx in skf.split(X_full_lgb, y_full):
        m = xgb.XGBClassifier(**params)
        m.fit(X_full_lgb.iloc[tr_idx], y_full.iloc[tr_idx],
              eval_set=[(X_full_lgb.iloc[vl_idx], y_full.iloc[vl_idx])],
              verbose=False)
        scores.append(average_precision_score(
            y_full.iloc[vl_idx],
            m.predict_proba(X_full_lgb.iloc[vl_idx])[:, 1]))
    return np.mean(scores)

xgb_study = optuna.create_study(direction='maximize',
                                  sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=True)
xgb_best = xgb_study.best_params
xgb_best_val = xgb_study.best_value
print(f"XGB Optuna CV PR-AUC: {xgb_best_val:.4f}")
print(f"XGB best params: {xgb_best}")

xgb_full_params = dict(objective='binary:logistic', random_state=RANDOM_STATE,
                        n_estimators=1000, device='cuda', tree_method='hist',
                        eval_metric='aucpr', verbosity=0, **xgb_best)

# ── ADIM 4: Best params kaydet ────────────────────────────────────────────────
def to_json_safe(d):
    return {k: (float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v)
            for k, v in d.items()}

with open(STAGE5_OUT / 'best_params_catboost_v3.json', 'w') as f:
    json.dump(to_json_safe(cb_full_params), f, indent=2)
with open(STAGE5_OUT / 'best_params_xgboost_v3.json', 'w') as f:
    json.dump(to_json_safe(xgb_full_params), f, indent=2)

# ── ADIM 5: Multi-seed training ────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"ADIM 4: Multi-seed training ({len(SEEDS)} seed x 3 model)...")
print("=" * 60)

val_preds_lgb  = np.zeros(len(val))
val_preds_cb   = np.zeros(len(val))
val_preds_xgb  = np.zeros(len(val))
test_preds_lgb = np.zeros(len(test))
test_preds_cb  = np.zeros(len(test))
test_preds_xgb = np.zeros(len(test))

for i, seed in enumerate(SEEDS):
    print(f"  Seed {seed} ({i+1}/{len(SEEDS)})...", end=' ', flush=True)

    # LGB
    p = {**lgb_best, 'random_state': seed}
    m = lgb.LGBMClassifier(**p)
    m.fit(X_train_lgb, y_train,
          eval_set=[(X_val_lgb, y_val)],
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    val_preds_lgb  += m.predict_proba(X_val_lgb)[:, 1]
    m_full = lgb.LGBMClassifier(**{**p, 'n_estimators': m.best_iteration_ or 300})
    m_full.fit(X_full_lgb, y_full, callbacks=[lgb.log_evaluation(-1)])
    test_preds_lgb += m_full.predict_proba(X_test_lgb)[:, 1]

    # CB
    p = {**cb_full_params, 'random_seed': seed}
    m = cb.CatBoostClassifier(**p)
    m.fit(X_train_cb, y_train, cat_features=cb_cat_cols, verbose=0)
    val_preds_cb   += m.predict_proba(X_val_cb)[:, 1]
    m_full = cb.CatBoostClassifier(**p)
    m_full.fit(X_full_cb, y_full, cat_features=cb_cat_cols, verbose=0)
    test_preds_cb  += m_full.predict_proba(X_test_cb)[:, 1]

    # XGB
    p = {**xgb_full_params, 'random_state': seed}
    m = xgb.XGBClassifier(**p)
    m.fit(X_train_lgb, y_train,
          eval_set=[(X_val_lgb, y_val)], verbose=False)
    val_preds_xgb  += m.predict_proba(X_val_lgb)[:, 1]
    try:
        best_n = m.best_iteration or 300
    except AttributeError:
        best_n = p.get('n_estimators', 300)
    m_full = xgb.XGBClassifier(**{**p, 'n_estimators': best_n})
    m_full.fit(X_full_lgb, y_full, verbose=False)
    test_preds_xgb += m_full.predict_proba(X_test_lgb)[:, 1]

    print(f"OK")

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

# ── ADIM 6: Agirlik optimizasyonu ─────────────────────────────────────────────
print("\nAGIRLIK OPTIMIZASYONU...")
best_score, best_w = 0, (0.33, 0.34, 0.33)
for w1 in np.arange(0.1, 0.7, 0.05):
    for w2 in np.arange(0.1, 0.7, 0.05):
        w3 = round(1.0 - w1 - w2, 4)
        if not (0.05 <= w3 <= 0.65):
            continue
        r1 = rankdata(val_preds_lgb) / len(val_preds_lgb)
        r2 = rankdata(val_preds_cb)  / len(val_preds_cb)
        r3 = rankdata(val_preds_xgb) / len(val_preds_xgb)
        ens = w1*r1 + w2*r2 + w3*r3
        sc = average_precision_score(y_val, ens)
        if sc > best_score:
            best_score, best_w = sc, (round(w1,2), round(w2,2), round(w3,2))

print(f"En iyi agirliklar: LGB={best_w[0]}, CB={best_w[1]}, XGB={best_w[2]}")
print(f"Val Ensemble PR-AUC: {best_score:.4f}")

# ── ADIM 7: Test ensemble + submission ────────────────────────────────────────
r1 = rankdata(test_preds_lgb) / len(test_preds_lgb)
r2 = rankdata(test_preds_cb)  / len(test_preds_cb)
r3 = rankdata(test_preds_xgb) / len(test_preds_xgb)
test_ensemble = best_w[0]*r1 + best_w[1]*r2 + best_w[2]*r3

# NPY kaydet (Gorev 2 icin)
np.save(STAGE5_OUT / 'test_preds_lgbm_v3.npy',  test_preds_lgb)
np.save(STAGE5_OUT / 'test_preds_catboost_v3.npy', test_preds_cb)
np.save(STAGE5_OUT / 'test_preds_xgboost_v3.npy', test_preds_xgb)
np.save(STAGE5_OUT / 'val_preds_lgbm_v3.npy',   val_preds_lgb)
np.save(STAGE5_OUT / 'val_preds_catboost_v3.npy',  val_preds_cb)
np.save(STAGE5_OUT / 'val_preds_xgboost_v3.npy',  val_preds_xgb)

sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')
sample_sub['label_noshow'] = test_ensemble
sub_path = STAGE5_OUT / 'submission_v3_clean.csv'
sample_sub.to_csv(sub_path, index=False)

# Korelasyon
r_lgb_cb  = spearmanr(val_preds_lgb, val_preds_cb).correlation
r_lgb_xgb = spearmanr(val_preds_lgb, val_preds_xgb).correlation
r_cb_xgb  = spearmanr(val_preds_cb,  val_preds_xgb).correlation

# ── FINAL RAPOR ───────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TAMAMLANDI")
print("=" * 60)
print(f"{'Metrik':<25} {'Eski v2':>10} {'Yeni v3':>10} {'Delta':>8}")
print("-" * 55)
print(f"{'LGB Optuna CV':<25} {'0.5049':>10} {'N/A(ayni)':>10} {'-':>8}")
print(f"{'CB  Optuna CV':<25} {'0.5053':>10} {cb_best_val:>10.4f} {cb_best_val-0.5053:>+8.4f}")
print(f"{'XGB Optuna CV':<25} {'0.5053':>10} {xgb_best_val:>10.4f} {xgb_best_val-0.5053:>+8.4f}")
print(f"{'Val LGB':<25} {'0.4768':>10} {val_lgb:>10.4f} {val_lgb-0.4768:>+8.4f}")
print(f"{'Val CB':<25} {'0.4793':>10} {val_cb:>10.4f} {val_cb-0.4793:>+8.4f}")
print(f"{'Val XGB':<25} {'0.4790':>10} {val_xgb:>10.4f} {val_xgb-0.4790:>+8.4f}")
print(f"{'Val Ensemble':<25} {'0.4796':>10} {best_score:>10.4f} {best_score-0.4796:>+8.4f}")
print(f"{'Model korelasyon':<25} {'0.994':>10} {(r_lgb_cb+r_lgb_xgb+r_cb_xgb)/3:>10.4f} {'-':>8}")
print("=" * 60)
print(f"Agirliklar: LGB={best_w[0]}, CB={best_w[1]}, XGB={best_w[2]}")
print(f"Submission: {sub_path}")

# Karar noktasi
if best_score > 0.4796:
    import shutil
    shutil.copy(sub_path, STAGE5_OUT / 'best_submission.csv')
    print(">>> v3 KAZANDI -> best_submission.csv guncellendi")
else:
    import shutil
    shutil.copy(STAGE5_OUT / 'submission_ensemble_v2.csv', STAGE5_OUT / 'best_submission.csv')
    print(">>> v2 KORUNUYOR -> best_submission.csv = v2")
