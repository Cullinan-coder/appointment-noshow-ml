"""
Optuna Hyperparameter Tuning — LightGBM on Stage 4 v2 feature set.

Runs Bayesian optimization (TPE sampler) to maximize PR-AUC via
5-fold stratified cross-validation. Saves best params to stage5/.

Usage: python scripts/run_optuna.py
"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
import lightgbm as lgb
import optuna
import joblib
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from scripts.config import STAGE4_OUT, MODELS_DIR, TARGET_COL

RANDOM_STATE = 42
N_SPLITS     = 5
N_TRIALS     = 50   # 80 yerine 50 — daha hizli, yeterli

# ── Veri yukle ────────────────────────────────────────────────────────────────
print("Veri yukleniyor...")
train = pd.read_parquet(STAGE4_OUT / 'train_v2.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v2.parquet')
test  = pd.read_parquet(STAGE4_OUT / 'test_v2.parquet')

with open(STAGE4_OUT / 'final_feature_list_v2.json', encoding='utf-8') as f:
    feature_cols = json.load(f)
feature_cols = [c for c in feature_cols if c in train.columns]

X_train = train[feature_cols]
y_train = train[TARGET_COL]
X_val   = val[feature_cols]
y_val   = val[TARGET_COL]
X_test  = test[[c for c in feature_cols if c in test.columns]]

X_full = pd.concat([X_train, X_val], ignore_index=True)
y_full = pd.concat([y_train, y_val], ignore_index=True)

print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
print(f"Features: {len(feature_cols)}, Pozitif orani: {y_train.mean():.4f}")

# ── Kategorik prep ────────────────────────────────────────────────────────────
def prep_cat(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype('category')
    return X

X_train_c = prep_cat(X_train)
X_val_c   = prep_cat(X_val)
X_full_c  = prep_cat(X_full)
X_test_c  = prep_cat(X_test)

# ── Baseline ──────────────────────────────────────────────────────────────────
print("\n--- BASELINE (default params) ---")
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
baseline_scores = []
for fold, (tr_idx, vl_idx) in enumerate(skf.split(X_full_c, y_full)):
    m = lgb.LGBMClassifier(objective='binary', verbosity=-1,
                            random_state=RANDOM_STATE, n_estimators=300)
    m.fit(X_full_c.iloc[tr_idx], y_full.iloc[tr_idx],
          eval_set=[(X_full_c.iloc[vl_idx], y_full.iloc[vl_idx])],
          callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)])
    sc = average_precision_score(y_full.iloc[vl_idx], m.predict_proba(X_full_c.iloc[vl_idx])[:, 1])
    baseline_scores.append(sc)
    print(f"  Fold {fold+1}: {sc:.4f}")
baseline_mean = np.mean(baseline_scores)
baseline_std  = np.std(baseline_scores)
print(f"  BASELINE: {baseline_mean:.4f} +/- {baseline_std:.4f}")

# ── Optuna ────────────────────────────────────────────────────────────────────
print(f"\n--- OPTUNA ({N_TRIALS} trial, {N_SPLITS}-fold) ---")

def objective(trial):
    params = dict(
        objective        = 'binary',
        verbosity        = -1,
        random_state     = RANDOM_STATE,
        n_estimators     = 1000,
        learning_rate    = trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
        num_leaves       = trial.suggest_int('num_leaves', 31, 255),
        max_depth        = trial.suggest_int('max_depth', 4, 10),
        min_child_samples= trial.suggest_int('min_child_samples', 20, 200),
        subsample        = trial.suggest_float('subsample', 0.6, 1.0),
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0),
        reg_alpha        = trial.suggest_float('reg_alpha', 1e-4, 10.0, log=True),
        reg_lambda       = trial.suggest_float('reg_lambda', 1e-4, 10.0, log=True),
        scale_pos_weight = trial.suggest_float('scale_pos_weight', 1.0, 5.0),
    )
    scores = []
    for tr_idx, vl_idx in StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                           random_state=RANDOM_STATE).split(X_full_c, y_full):
        m = lgb.LGBMClassifier(**params)
        m.fit(X_full_c.iloc[tr_idx], y_full.iloc[tr_idx],
              eval_set=[(X_full_c.iloc[vl_idx], y_full.iloc[vl_idx])],
              callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(-1)])
        scores.append(average_precision_score(
            y_full.iloc[vl_idx], m.predict_proba(X_full_c.iloc[vl_idx])[:, 1]))
    return np.mean(scores)

study = optuna.create_study(direction='maximize',
                             sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

print(f"\nEn iyi CV PR-AUC : {study.best_value:.4f}")
print("En iyi params:")
for k, v in study.best_params.items():
    print(f"  {k:25s}: {v}")

# ── Sonuc karsilastirma ───────────────────────────────────────────────────────
delta = study.best_value - baseline_mean
print(f"\n{'='*50}")
print(f"  Baseline : {baseline_mean:.4f} +/- {baseline_std:.4f}")
print(f"  Optuna   : {study.best_value:.4f}")
print(f"  Delta    : {'+' if delta>=0 else ''}{delta:.4f}")
print(f"{'='*50}")

# ── Final model — train ile egit, val ile degerlendirmesi ─────────────────────
print("\n--- FINAL MODEL (train -> val) ---")
best_params = dict(objective='binary', verbosity=-1,
                   random_state=RANDOM_STATE, n_estimators=1000,
                   **study.best_params)
final_model = lgb.LGBMClassifier(**best_params)
final_model.fit(X_train_c, y_train,
                eval_set=[(X_val_c, y_val)],
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
val_prauc = average_precision_score(y_val, final_model.predict_proba(X_val_c)[:, 1])
print(f"Val PR-AUC : {val_prauc:.4f}  (best_iter={final_model.best_iteration_})")

# Feature importance top 15
imp = pd.DataFrame({'Feature': feature_cols, 'Importance': final_model.feature_importances_})
imp = imp.sort_values('Importance', ascending=False)
print("\nTop 15 Feature Importance:")
print(imp.head(15).to_string(index=False))

# ── Kaydet ───────────────────────────────────────────────────────────────────
joblib.dump(final_model, MODELS_DIR / 'lgbm_tuned_v2.pkl')
save_params = {k: (float(v) if isinstance(v, float) else
                   int(v)   if isinstance(v, int)   else v)
               for k, v in best_params.items()}
with open(MODELS_DIR / 'lgbm_tuned_v2_params.json', 'w') as f:
    json.dump(save_params, f, indent=2)
print(f"\nModel kaydedildi: {MODELS_DIR / 'lgbm_tuned_v2.pkl'}")

# ── Submission ────────────────────────────────────────────────────────────────
print("\n--- SUBMISSION ---")
from scripts.config import RAW_DATA_DIR
final_model_full = lgb.LGBMClassifier(**best_params)
final_model_full.fit(X_full_c, y_full, callbacks=[lgb.log_evaluation(-1)])
test_prob = final_model_full.predict_proba(X_test_c)[:, 1]

sample_sub = pd.read_csv(RAW_DATA_DIR / 'sample_submission.csv')
sample_sub['label_noshow'] = test_prob
sub_path = MODELS_DIR / 'submission_lgbm_tuned_v2.csv'
sample_sub.to_csv(sub_path, index=False)
print(f"Submission kaydedildi: {sub_path}")
print(sample_sub['label_noshow'].describe().round(4))
print("\nTAMAM.")
