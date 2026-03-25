"""
Ensemble Pipeline: LightGBM + CatBoost + XGBoost
Optuna tuning (30 trials each) -> Multi-seed training (5 seeds) -> Rank Averaging

Usage: python scripts/run_ensemble.py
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

from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from scripts.config import STAGE4_OUT, STAGE5_OUT, MODELS_DIR, RAW_DATA_DIR, TARGET_COL

RANDOM_STATE = 42
N_SPLITS     = 5
N_TRIALS     = 30
SEEDS        = [42, 123, 456, 789, 2026]

# ── Load data ─────────────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 0: Loading data...")
print("=" * 60)

train = pd.read_parquet(STAGE4_OUT / 'train_v2.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v2.parquet')
test  = pd.read_parquet(STAGE4_OUT / 'test_v2.parquet')

with open(STAGE4_OUT / 'final_feature_list_v2.json', encoding='utf-8') as f:
    all_features = json.load(f)
all_features = [c for c in all_features if c in train.columns]

# LGB/XGB feature set: raw categoricals dropped (already captured via target encodings)
lgb_drop = ['appointment_type', 'booking_channel', 'specialty',
            'specialty_clinic', 'sex', 'sms_sent', 'has_phone', 'sms_x_new']
lgb_features = [f for f in all_features if f not in lgb_drop]

# CatBoost feature set: raw categoricals kept (CatBoost handles them natively)
cb_drop  = ['sex', 'sms_x_new', 'specialty_clinic']
cb_features = [f for f in all_features if f not in cb_drop]
cb_cat_cols = [c for c in cb_features
               if not pd.api.types.is_numeric_dtype(train[c])]

# Full dataset for final training (train + val combined)
full = pd.concat([train, val], ignore_index=True)

print(f"Train     : {train.shape}")
print(f"Val       : {val.shape}")
print(f"Full      : {full.shape}")
print(f"LGB feats : {len(lgb_features)}")
print(f"CB feats  : {len(cb_features)}  (cat_cols={len(cb_cat_cols)}: {cb_cat_cols})")

X_full_lgb = full[lgb_features].copy()
y_full      = full[TARGET_COL]
X_test_lgb  = test[[c for c in lgb_features if c in test.columns]].copy()

X_full_cb  = full[cb_features].copy()
X_test_cb  = test[[c for c in cb_features if c in test.columns]].copy()

# Convert categoricals to string (required by CatBoost)
for df in [X_full_cb, X_test_cb]:
    for c in cb_cat_cols:
        df[c] = df[c].astype(str)

# Prepare LGB/XGB inputs: encode non-numeric columns as category dtype
def prep_lgb(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype('category')
    return X

X_full_lgb_c = prep_lgb(X_full_lgb)
X_test_lgb_c = prep_lgb(X_test_lgb)
X_full_xgb   = X_full_lgb_c.copy()
X_test_xgb   = X_test_lgb_c.copy()

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


# ═══════════════════════════════════════════════════════════════
# ADIM 1: OPTUNA TUNING
# ═══════════════════════════════════════════════════════════════

def cv_score_lgb(params):
    scores = []
    for tr_idx, vl_idx in skf.split(X_full_lgb_c, y_full):
        m = lgb.LGBMClassifier(**params)
        m.fit(X_full_lgb_c.iloc[tr_idx], y_full.iloc[tr_idx],
              eval_set=[(X_full_lgb_c.iloc[vl_idx], y_full.iloc[vl_idx])],
              callbacks=[lgb.early_stopping(30, verbose=False),
                         lgb.log_evaluation(-1)])
        scores.append(average_precision_score(
            y_full.iloc[vl_idx],
            m.predict_proba(X_full_lgb_c.iloc[vl_idx])[:, 1]))
    return np.mean(scores)

def cv_score_cb(params):
    scores = []
    for tr_idx, vl_idx in skf.split(X_full_cb, y_full):
        Xtr = X_full_cb.iloc[tr_idx]; Xvl = X_full_cb.iloc[vl_idx]
        ytr = y_full.iloc[tr_idx];   yvl = y_full.iloc[vl_idx]
        m = cb.CatBoostClassifier(**params, cat_features=cb_cat_cols,
                                   verbose=0, eval_metric='PRAUC',
                                   early_stopping_rounds=30)
        m.fit(Xtr, ytr, eval_set=(Xvl, yvl))
        scores.append(average_precision_score(yvl, m.predict_proba(Xvl)[:, 1]))
    return np.mean(scores)

def cv_score_xgb(params):
    scores = []
    for tr_idx, vl_idx in skf.split(X_full_xgb, y_full):
        Xtr = X_full_xgb.iloc[tr_idx]; Xvl = X_full_xgb.iloc[vl_idx]
        ytr = y_full.iloc[tr_idx];     yvl = y_full.iloc[vl_idx]
        m = xgb.XGBClassifier(**params, enable_categorical=True,
                               eval_metric='aucpr', early_stopping_rounds=30,
                               verbosity=0)
        m.fit(Xtr, ytr, eval_set=[(Xvl, yvl)], verbose=False)
        scores.append(average_precision_score(yvl, m.predict_proba(Xvl)[:, 1]))
    return np.mean(scores)

# ── LightGBM Optuna ────────────────────────────────────────────────────────
print()
print("=" * 60)
print("STEP 1A: LightGBM — loading pre-computed Optuna result")
print("=" * 60)

# Best parameters found by run_optuna.py (pre-computed)
best_lgb = dict(
    objective='binary', verbosity=-1, random_state=RANDOM_STATE, n_estimators=1000,
    device='gpu',
    learning_rate=0.020219656787379164, num_leaves=162, max_depth=4,
    min_child_samples=100, subsample=0.9420106491382974, colsample_bytree=0.8673231230890756,
    reg_alpha=0.013135157515272106, reg_lambda=0.02918769792430777, scale_pos_weight=1.184667867960534,
)
lgb_best_cv = 0.5049
print(f"LGB best CV PR-AUC: {lgb_best_cv:.4f}  (pre-computed)")
with open(STAGE5_OUT / 'best_params_lgbm.json', 'w') as f:
    json.dump({k: float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v
               for k, v in best_lgb.items()}, f, indent=2)

# ── CatBoost Optuna ────────────────────────────────────────────────────────
print()
print("=" * 60)
print(f"STEP 1B: CatBoost Optuna ({N_TRIALS} trials)")
print("=" * 60)

def cb_objective(trial):
    return cv_score_cb(dict(
        random_seed      = RANDOM_STATE,
        task_type        = 'GPU',
        bootstrap_type   = 'Bernoulli',
        learning_rate    = trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        depth            = trial.suggest_int('depth', 4, 8),
        l2_leaf_reg      = trial.suggest_float('l2_leaf_reg', 1.0, 10.0),
        iterations       = trial.suggest_int('iterations', 300, 1500),
        subsample        = trial.suggest_float('subsample', 0.6, 1.0),
    ))

cb_study = optuna.create_study(direction='maximize',
                                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
cb_study.optimize(cb_objective, n_trials=N_TRIALS, show_progress_bar=True)
best_cb = dict(random_seed=RANDOM_STATE, task_type='GPU', bootstrap_type='Bernoulli', **cb_study.best_params)
print(f"CB  best CV PR-AUC: {cb_study.best_value:.4f}")
with open(STAGE5_OUT / 'best_params_catboost.json', 'w') as f:
    json.dump({k: float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v
               for k, v in best_cb.items()}, f, indent=2)

# ── XGBoost Optuna ────────────────────────────────────────────────────────
print()
print("=" * 60)
print(f"STEP 1C: XGBoost Optuna ({N_TRIALS} trials)")
print("=" * 60)

def xgb_objective(trial):
    return cv_score_xgb(dict(
        objective        = 'binary:logistic',
        random_state     = RANDOM_STATE,
        n_estimators     = 1000,
        device           = 'cuda',
        tree_method      = 'hist',
        learning_rate    = trial.suggest_float('learning_rate', 0.005, 0.05, log=True),
        max_depth        = trial.suggest_int('max_depth', 4, 8),
        min_child_weight = trial.suggest_int('min_child_weight', 20, 200),
        subsample        = trial.suggest_float('subsample', 0.55, 0.95),
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.3, 0.85),
        reg_alpha        = trial.suggest_float('reg_alpha', 1e-4, 15.0, log=True),
        reg_lambda       = trial.suggest_float('reg_lambda', 1e-4, 15.0, log=True),
        scale_pos_weight = trial.suggest_float('scale_pos_weight', 1.0, 5.0),
    ))

xgb_study = optuna.create_study(direction='maximize',
                                  sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
xgb_study.optimize(xgb_objective, n_trials=N_TRIALS, show_progress_bar=True)
best_xgb = dict(objective='binary:logistic', random_state=RANDOM_STATE,
                n_estimators=1000, device='cuda', tree_method='hist',
                enable_categorical=True, **xgb_study.best_params)
print(f"XGB best CV PR-AUC: {xgb_study.best_value:.4f}")
with open(STAGE5_OUT / 'best_params_xgboost.json', 'w') as f:
    json.dump({k: float(v) if isinstance(v, float) else int(v) if isinstance(v, int) else v
               for k, v in best_xgb.items()}, f, indent=2)

print()
print("=" * 60)
print("OPTUNA SUMMARY")
print("=" * 60)
print(f"  LightGBM : {lgb_best_cv:.4f}")
print(f"  CatBoost : {cb_study.best_value:.4f}")
print(f"  XGBoost  : {xgb_study.best_value:.4f}")


# ═══════════════════════════════════════════════════════════════
# ADIM 2: MULTI-SEED TRAINING
# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print(f"STEP 2: Multi-Seed Training ({len(SEEDS)} seeds x 3 models)")
print("=" * 60)

def train_multi_seed_lgb(seeds):
    preds = []
    for s in seeds:
        p = {**best_lgb, 'random_state': s}
        m = lgb.LGBMClassifier(**p)
        m.fit(X_full_lgb_c, y_full, callbacks=[lgb.log_evaluation(-1)])
        preds.append(m.predict_proba(X_test_lgb_c)[:, 1])
        print(f"  LGB seed={s} done")
    return np.mean(preds, axis=0)

def train_multi_seed_cb(seeds):
    preds = []
    for s in seeds:
        p = {**best_cb, 'random_seed': s}
        m = cb.CatBoostClassifier(**p, cat_features=cb_cat_cols,
                                   verbose=0, eval_metric='PRAUC')
        m.fit(X_full_cb, y_full)
        preds.append(m.predict_proba(X_test_cb)[:, 1])
        print(f"  CB  seed={s} done")
    return np.mean(preds, axis=0)

def train_multi_seed_xgb(seeds):
    preds = []
    for s in seeds:
        p = {**best_xgb, 'random_state': s}
        m = xgb.XGBClassifier(**p, verbosity=0)
        m.fit(X_full_xgb, y_full, verbose=False)
        preds.append(m.predict_proba(X_test_xgb)[:, 1])
        print(f"  XGB seed={s} done")
    return np.mean(preds, axis=0)

print("LightGBM multi-seed...")
test_preds_lgb = train_multi_seed_lgb(SEEDS)
np.save(STAGE5_OUT / 'test_preds_lgbm.npy', test_preds_lgb)

print("CatBoost multi-seed...")
test_preds_cb = train_multi_seed_cb(SEEDS)
np.save(STAGE5_OUT / 'test_preds_catboost.npy', test_preds_cb)

print("XGBoost multi-seed...")
test_preds_xgb = train_multi_seed_xgb(SEEDS)
np.save(STAGE5_OUT / 'test_preds_xgboost.npy', test_preds_xgb)


# ═══════════════════════════════════════════════════════════════
# ADIM 3: RANK AVERAGING ENSEMBLE
# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("STEP 3: Rank Averaging Ensemble")
print("=" * 60)

from scipy.stats import spearmanr

def rank_average(preds_list, weights=None):
    n = len(preds_list[0])
    if weights is None:
        weights = [1.0 / len(preds_list)] * len(preds_list)
    ranked = [rankdata(p) / n for p in preds_list]
    return sum(w * r for w, r in zip(weights, ranked))

# Inter-model correlation (Spearman)
r_lb, _ = spearmanr(test_preds_lgb, test_preds_cb)
r_lx, _ = spearmanr(test_preds_lgb, test_preds_xgb)
r_bx, _ = spearmanr(test_preds_cb,  test_preds_xgb)
print(f"LGB-CB  Spearman r: {r_lb:.4f}")
print(f"LGB-XGB Spearman r: {r_lx:.4f}")
print(f"CB-XGB  Spearman r: {r_bx:.4f}")
print(f"Mean Spearman r    : {np.mean([r_lb, r_lx, r_bx]):.4f}")
print()

# Grid search for optimal ensemble weights on validation set
print("Optimizing ensemble weights on validation set...")
X_val_lgb = prep_lgb(val[lgb_features])
X_val_cb  = val[cb_features].copy()
for c in cb_cat_cols:
    X_val_cb[c] = X_val_cb[c].astype(str)
X_val_xgb = X_val_lgb.copy()
y_val     = val[TARGET_COL]

# Get validation predictions using the same seed models
def get_val_pred_lgb():
    p = {**best_lgb, 'random_state': RANDOM_STATE}
    m = lgb.LGBMClassifier(**p)
    m.fit(train[lgb_features].pipe(prep_lgb), train[TARGET_COL],
          callbacks=[lgb.log_evaluation(-1)])
    return m.predict_proba(X_val_lgb)[:, 1]

def get_val_pred_cb():
    m = cb.CatBoostClassifier(**best_cb, cat_features=cb_cat_cols,
                               verbose=0, eval_metric='PRAUC')
    tr_cb = train[cb_features].copy()
    for c in cb_cat_cols: tr_cb[c] = tr_cb[c].astype(str)
    m.fit(tr_cb, train[TARGET_COL])
    return m.predict_proba(X_val_cb)[:, 1]

def get_val_pred_xgb():
    m = xgb.XGBClassifier(**best_xgb, verbosity=0)
    m.fit(train[lgb_features].pipe(prep_lgb), train[TARGET_COL], verbose=False)
    return m.predict_proba(X_val_xgb)[:, 1]

val_lgb = get_val_pred_lgb()
val_cb  = get_val_pred_cb()
val_xgb = get_val_pred_xgb()

# Grid search over weight combinations
best_w, best_val_score = (1/3, 1/3, 1/3), 0.0
for w1 in np.arange(0.2, 0.6, 0.05):
    for w2 in np.arange(0.2, 0.6, 0.05):
        w3 = 1.0 - w1 - w2
        if w3 < 0.1 or w3 > 0.7:
            continue
        ens = rank_average([val_lgb, val_cb, val_xgb], [w1, w2, w3])
        sc  = average_precision_score(y_val, ens)
        if sc > best_val_score:
            best_val_score = sc
            best_w = (round(w1, 2), round(w2, 2), round(w3, 2))

print(f"Best weights: LGB={best_w[0]}, CB={best_w[1]}, XGB={best_w[2]}")
print(f"Val PR-AUC (ensemble): {best_val_score:.4f}")

# Karsilastirma
val_lgb_sc = average_precision_score(y_val, val_lgb)
val_cb_sc  = average_precision_score(y_val, val_cb)
val_xgb_sc = average_precision_score(y_val, val_xgb)
val_eq_sc  = average_precision_score(y_val, rank_average([val_lgb, val_cb, val_xgb]))
print(f"\nVal PR-AUC single models : LGB={val_lgb_sc:.4f}, CB={val_cb_sc:.4f}, XGB={val_xgb_sc:.4f}")
print(f"Val PR-AUC equal weights : {val_eq_sc:.4f}")
print(f"Val PR-AUC optimal weights: {best_val_score:.4f}")


# ═══════════════════════════════════════════════════════════════
# ADIM 4: FINAL SUBMISSION
# ═══════════════════════════════════════════════════════════════
print()
print("=" * 60)
print("STEP 4: Final Submission")
print("=" * 60)

ensemble_test = rank_average(
    [test_preds_lgb, test_preds_cb, test_preds_xgb],
    list(best_w)
)

sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')
sample_sub['label_noshow'] = ensemble_test

sub_path = STAGE5_OUT / 'submission_ensemble_v2.csv'
sample_sub.to_csv(sub_path, index=False)

print(f"Submission saved: {sub_path}")
print(f"Shape: {sample_sub.shape}")
print(sample_sub['label_noshow'].describe().round(4).to_string())

print()
print("=" * 60)
print("COMPLETED")
print("=" * 60)
print(f"  LGB Optuna   : {lgb_best_cv:.4f}")
print(f"  CB  Optuna   : {cb_study.best_value:.4f}")
print(f"  XGB Optuna   : {xgb_study.best_value:.4f}")
print(f"  Val LGB      : {val_lgb_sc:.4f}")
print(f"  Val CB       : {val_cb_sc:.4f}")
print(f"  Val XGB      : {val_xgb_sc:.4f}")
print(f"  Val Ensemble : {best_val_score:.4f}")
print(f"  Weights      : LGB={best_w[0]}, CB={best_w[1]}, XGB={best_w[2]}")
print(f"  Submission   : {sub_path}")
