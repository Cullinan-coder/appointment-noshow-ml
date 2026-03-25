"""
Feature Importance — LGB + CB + XGB with tuned ensemble parameters.

Prints a ranked feature importance table for all three models
using the best hyperparameters from Stage 5.

Usage: python scripts/show_importance.py
"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import pandas as pd
import lightgbm as lgb
import catboost as cb
import xgboost as xgb

from scripts.config import STAGE4_OUT, STAGE5_OUT, TARGET_COL

# ── Veri ──────────────────────────────────────────────────────────────────────
train = pd.read_parquet(STAGE4_OUT / 'train_v2.parquet')
val   = pd.read_parquet(STAGE4_OUT / 'val_v2.parquet')
full  = pd.concat([train, val], ignore_index=True)

with open(STAGE4_OUT / 'final_feature_list_v2.json', encoding='utf-8') as f:
    all_features = json.load(f)
all_features = [c for c in all_features if c in train.columns]

lgb_drop = ['appointment_type', 'booking_channel', 'specialty',
            'specialty_clinic', 'sex', 'sms_sent', 'has_phone', 'sms_x_new']
lgb_features = [f for f in all_features if f not in lgb_drop]

cb_drop  = ['sex', 'sms_x_new', 'specialty_clinic']
cb_features = [f for f in all_features if f not in cb_drop]
cb_cat_cols = [c for c in cb_features if not pd.api.types.is_numeric_dtype(train[c])]

y_full = full[TARGET_COL]

# ── LGB prep ──────────────────────────────────────────────────────────────────
def prep_lgb(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype('category')
    return X

X_full_lgb = prep_lgb(full[lgb_features])

# ── CB prep ───────────────────────────────────────────────────────────────────
X_full_cb = full[cb_features].copy()
for c in cb_cat_cols:
    X_full_cb[c] = X_full_cb[c].astype(str)

# ── Params yukle ──────────────────────────────────────────────────────────────
with open(STAGE5_OUT / 'best_params_lgbm.json') as f:
    lgb_params = json.load(f)
with open(STAGE5_OUT / 'best_params_catboost.json') as f:
    cb_params = json.load(f)
with open(STAGE5_OUT / 'best_params_xgboost.json') as f:
    xgb_params = json.load(f)

# ── LGB model ─────────────────────────────────────────────────────────────────
print("LGB egitiliyor...")
lgb_model = lgb.LGBMClassifier(**lgb_params)
lgb_model.fit(X_full_lgb, y_full, callbacks=[lgb.log_evaluation(-1)])
lgb_imp = pd.Series(lgb_model.feature_importances_, index=lgb_features, name='LGB')

# ── CB model ──────────────────────────────────────────────────────────────────
print("CB egitiliyor...")
cb_model = cb.CatBoostClassifier(**cb_params, verbose=0)
cb_model.fit(X_full_cb, y_full, cat_features=cb_cat_cols)
cb_imp = pd.Series(cb_model.get_feature_importance(), index=cb_features, name='CB')

# ── XGB model ─────────────────────────────────────────────────────────────────
print("XGB egitiliyor...")
xgb_params_copy = xgb_params.copy()
xgb_params_copy.pop('random_state', None)
n_est = xgb_params_copy.pop('n_estimators', 1000)
xgb_model = xgb.XGBClassifier(**xgb_params_copy, n_estimators=n_est,
                                random_state=42, verbosity=0,
                                eval_metric='aucpr')
X_xgb = full[lgb_features].copy()
for c in X_xgb.columns:
    if not pd.api.types.is_numeric_dtype(X_xgb[c]):
        X_xgb[c] = X_xgb[c].astype('category')
xgb_model.fit(X_xgb, y_full)
xgb_imp = pd.Series(xgb_model.feature_importances_, index=lgb_features, name='XGB')

# ── Tablo birlestir ───────────────────────────────────────────────────────────
# Normalize (0-100 scale)
def norm(s):
    return (s / s.sum() * 100).round(2)

lgb_n = norm(lgb_imp).rename('LGB%')
cb_n  = norm(cb_imp).rename('CB%')
xgb_n = norm(xgb_imp).rename('XGB%')

tbl = pd.concat([lgb_n, cb_n, xgb_n], axis=1).fillna(0)
tbl['Ortalama%'] = tbl.mean(axis=1).round(2)
tbl = tbl.sort_values('Ortalama%', ascending=False)

print("\n" + "="*75)
print(f"{'Feature':<35} {'LGB%':>6} {'CB%':>6} {'XGB%':>6} {'Ort%':>7}")
print("="*75)
for feat, row in tbl.iterrows():
    print(f"{feat:<35} {row['LGB%']:>6.2f} {row['CB%']:>6.2f} {row['XGB%']:>6.2f} {row['Ortalama%']:>7.2f}")
print("="*75)

# JSON olarak kaydet
tbl.to_csv(STAGE5_OUT / 'feature_importance.csv')
print(f"\nKaydedildi: {STAGE5_OUT / 'feature_importance.csv'}")
