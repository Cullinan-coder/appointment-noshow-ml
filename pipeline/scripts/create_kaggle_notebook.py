"""
Generates pipeline/notebooks/07_kaggle_submission.ipynb — a self-contained
notebook formatted for the Kaggle kernel environment (GPU enabled).

NOTE: The generated notebook uses /kaggle/input/ paths and is intended
      to be uploaded to Kaggle directly, not run locally.

Usage: python scripts/create_kaggle_notebook.py
"""
import json, sys, os
sys.path.insert(0, os.path.abspath('.'))

OUTPUT = 'notebooks/07_kaggle_submission.ipynb'

def cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip()
    }

def md(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip()
    }

cells = []

# ============================================================================
cells.append(md("# Hospital No-Show Prediction — Kaggle Submission\n# LGB + CB + XGB Ensemble + Pseudo-Labeling\n# GPU required: Enable GPU in Kaggle settings"))

# CELL 1: Imports
cells.append(cell("""
# CELL 1: Imports
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import lightgbm as lgb
import catboost as cb
import xgboost as xgb
import itertools

from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata

print("Imports OK")
print(f"  LightGBM : {lgb.__version__}")
print(f"  CatBoost : {cb.__version__}")
print(f"  XGBoost  : {xgb.__version__}")

RANDOM_STATE = 42
SEEDS        = [42, 123, 456, 789, 2026]
TARGET_COL   = 'label_noshow'
VAL_SPLIT    = '2025-10-01'

KEEP_FEATURES = [
    "te_tsld", "te_tsl4", "lead_time_hours", "combo_te_area_id_hour",
    "new_x_dist_far", "combo_te_specialty_area_id", "te_area_id_day_of_week",
    "wait_mins_est", "distance_bucket", "lead_x_dist", "te_sld",
    "clinic_load_ratio", "risk_score", "combo_te_area_id_sex",
    "lead_time_per_age", "combo_te_booking_channel_hour", "sms_lead_hours",
    "combo_te_area_id_appointment_type", "lead_vs_patient_avg", "te_sms_dist",
    "combo_te_booking_channel_day_of_week", "te_type_phone",
    "combo_te_area_id_booking_channel", "lead_time_per_distance",
    "te_specialty_hour", "clinic_day_appt_count", "te_specialty_day_of_week",
    "te_booking_channel_appointment_type",
]
print(f"Feature sayisi: {len(KEEP_FEATURES)}")
"""))

# CELL 2: Data loading
cells.append(cell("""
# CELL 2: Veri Yukleme (Kaggle paths)
train_df   = pd.read_csv('/kaggle/input/data-league26/appointments_train.csv')
test_df    = pd.read_csv('/kaggle/input/data-league26/appointments_test.csv')
patients   = pd.read_csv('/kaggle/input/data-league26/patients.csv')
clinics    = pd.read_csv('/kaggle/input/data-league26/clinics.csv')
sample_sub = pd.read_csv('/kaggle/input/data-league26/sample_submission.csv')

print(f"train   : {train_df.shape}")
print(f"test    : {test_df.shape}")
print(f"patients: {patients.shape}")
print(f"clinics : {clinics.shape}")
"""))

# CELL 3: Merge + preprocessing
cells.append(cell("""
# CELL 3: Merge + Temel On-isleme

def merge_all(appt_df, pat_df, cli_df):
    df = appt_df.merge(pat_df, on='patient_id', how='left')
    df = df.merge(cli_df, on='clinic_id', how='left', suffixes=('', '_clinic'))
    return df

def preprocess(df):
    df = df.copy()
    for col in ['appointment_datetime', 'booking_datetime']:
        df[col] = pd.to_datetime(df[col])
    # Lead time leakage fix
    mask = df['booking_datetime'] > df['appointment_datetime']
    if mask.any():
        df.loc[mask, 'lead_time_hours'] = 0
    # SMS logic
    df['sms_is_missing'] = (df['sms_sent'] == 0).astype(int)
    df.loc[df['sms_sent'] == 0, 'sms_lead_hours'] = -1
    return df

train_full = merge_all(train_df, patients, clinics)
test_full  = merge_all(test_df,  patients, clinics)

train_full = preprocess(train_full)
test_full  = preprocess(test_full)

# Temporal split
sub_train = train_full[train_full['appointment_datetime'] < VAL_SPLIT].copy()
sub_val   = train_full[train_full['appointment_datetime'] >= VAL_SPLIT].copy()

print(f"sub_train: {sub_train.shape}")
print(f"sub_val  : {sub_val.shape}")
print(f"test     : {test_full.shape}")
"""))

# CELL 4: Feature Engineering functions (all inline)
cells.append(cell("""
# CELL 4: Feature Engineering Fonksiyonlari (inline — Kaggle icin import yok)

def create_temporal_features(df):
    df['hour']       = df['appointment_datetime'].dt.hour
    df['day_of_week']= df['appointment_datetime'].dt.dayofweek
    df['hour_sin']   = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos']   = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin']    = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos']    = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    return df

def apply_hierarchical_clinic_encoding(train_df, target_df, target_col='label_noshow'):
    global_mean = train_df[target_col].mean()
    area_map    = train_df.groupby('area_id')[target_col].mean()
    spec_map    = train_df.groupby('specialty')[target_col].mean()
    clinic_map  = train_df.groupby('clinic_id')[target_col].mean()
    target_df['hier_score'] = target_df['clinic_id'].map(clinic_map)
    target_df['hier_score'] = target_df['hier_score'].fillna(target_df['specialty'].map(spec_map))
    target_df['hier_score'] = target_df['hier_score'].fillna(target_df['area_id'].map(area_map))
    target_df['hier_score'] = target_df['hier_score'].fillna(global_mean)
    return target_df

def create_patient_history_aggregations(df):
    df = df.sort_values(['patient_id', 'appointment_datetime'])
    g  = df.groupby('patient_id')
    df['patient_appt_count']         = g.cumcount()
    df['patient_avg_lead_time']      = g['lead_time_hours'].transform(lambda x: x.shift(1).expanding().mean())
    df['patient_max_lead_time']      = g['lead_time_hours'].transform(lambda x: x.shift(1).expanding().max())
    df['patient_total_sms_received'] = g['sms_sent'].transform(lambda x: x.shift(1).expanding().sum())
    df[['patient_avg_lead_time','patient_max_lead_time','patient_total_sms_received']] = \
        df[['patient_avg_lead_time','patient_max_lead_time','patient_total_sms_received']].fillna(0)
    return df

def create_clinic_load_aggregations(df):
    df['appt_date'] = df['appointment_datetime'].dt.date
    daily_vol = df.groupby(['clinic_id','appt_date']).size().reset_index(name='daily_vol')
    g = daily_vol.groupby('clinic_id')['daily_vol']
    daily_vol['clinic_load_avg_7d'] = g.transform(lambda x: x.rolling(7, min_periods=1).mean())
    daily_vol['clinic_load_max_7d'] = g.transform(lambda x: x.rolling(7, min_periods=1).max())
    daily_vol['clinic_load_min_7d'] = g.transform(lambda x: x.rolling(7, min_periods=1).min())
    df = df.merge(daily_vol[['clinic_id','appt_date',
                              'clinic_load_avg_7d','clinic_load_max_7d','clinic_load_min_7d']],
                  on=['clinic_id','appt_date'], how='left')
    return df.drop(columns=['appt_date'])

def apply_patient_demographic_proxy(train_df, target_df):
    bins   = [-1, 18, 30, 45, 60, 200]
    labels = [1, 2, 3, 4, 5]
    for d in [train_df, target_df]:
        d['age_bucket'] = pd.cut(d['age'], bins=bins, labels=labels).fillna(1).astype(int)
    proxy_map = train_df.groupby(['age_bucket','area_id','ses_score'])['label_noshow'].mean().reset_index()
    proxy_map.rename(columns={'label_noshow':'demo_proxy_rate'}, inplace=True)
    target_df = target_df.merge(proxy_map, on=['age_bucket','area_id','ses_score'], how='left')
    target_df['demo_proxy_rate'] = target_df['demo_proxy_rate'].fillna(train_df['label_noshow'].mean())
    return target_df

def create_advanced_interactions(df):
    df['lead_time_per_age']      = df['lead_time_hours'] / (df['age'] + 1)
    df['lead_time_per_distance'] = df['lead_time_hours'] / (df['distance_km'] + 0.1)
    df['dist_ses_interaction']   = df['distance_km'] * df['ses_score']
    df['distance_log']           = np.log1p(df['distance_km'])
    df['lead_time_log']          = np.log1p(df['lead_time_hours'])
    return df

def apply_multi_level_target_encoding(train_df, target_df, target_col='label_noshow'):
    combos = [
        ['specialty','day_of_week'], ['area_id','day_of_week'],
        ['specialty','hour'], ['booking_channel','appointment_type'], ['sex','specialty']
    ]
    global_mean = train_df[target_col].mean()
    for combo in combos:
        col_name = f"te_{'_'.join(combo)}"
        agg = train_df.groupby(combo)[target_col].mean().reset_index()
        agg.rename(columns={target_col: col_name}, inplace=True)
        target_df = target_df.merge(agg, on=combo, how='left')
        target_df[col_name] = target_df[col_name].fillna(global_mean)
    return target_df

def create_deep_aggregations(df):
    clinic_aggs = df.groupby('clinic_id').agg(
        {'lead_time_hours': ['mean','std','max'], 'age': ['mean','std'], 'distance_km': ['mean']}
    )
    clinic_aggs.columns = [f"clinic_{'_'.join(c).strip()}" for c in clinic_aggs.columns]
    df = df.merge(clinic_aggs, on='clinic_id', how='left')
    pat_div = df.groupby('patient_id').agg(
        {'specialty':'nunique','clinic_id':'nunique','area_id':'nunique'}
    ).reset_index()
    pat_div.columns = ['patient_id','pt_spec_nunique','pt_clinic_nunique','pt_area_nunique']
    df = df.merge(pat_div, on='patient_id', how='left')
    return df

def generate_bulk_features(df):
    for col in ['specialty','clinic_id','area_id','patient_id','hour']:
        df[f'{col}_count_freq'] = df[col].map(df[col].value_counts())
    return df

def expand_to_150_plus(train_df, target_df, target_col='label_noshow'):
    df_result   = target_df.copy()
    global_mean = train_df[target_col].mean()
    cat_cols = ['specialty','area_id','booking_channel','appointment_type','sex','day_of_week','hour']
    for combo in itertools.combinations(cat_cols, 2):
        col_name = f"combo_te_{'_'.join(combo)}"
        if col_name in df_result.columns:
            continue
        agg = train_df.groupby(list(combo))[target_col].mean().reset_index()
        agg.rename(columns={target_col: col_name}, inplace=True)
        df_result = df_result.merge(agg, on=list(combo), how='left')
        df_result[col_name] = df_result[col_name].fillna(global_mean)
    nums = ['lead_time_hours','distance_km','age','wait_mins_est']
    cats = ['specialty','area_id','booking_channel','clinic_id']
    for c in cats:
        for n in nums:
            new_cols = [f"stat_{c}_{n}_{s}" for s in ['mean','std','median','var']]
            if any(col in df_result.columns for col in new_cols):
                continue
            stats = train_df.groupby(c)[n].agg(['mean','std','median','var']).reset_index()
            stats.columns = [c] + new_cols
            df_result = df_result.merge(stats, on=c, how='left')
    if 'prev_noshow_1' not in df_result.columns:
        if target_col in df_result.columns:
            df_result = df_result.sort_values(['patient_id','appointment_datetime'])
            df_result['prev_noshow_1'] = df_result.groupby('patient_id')[target_col].shift(1).fillna(-1)
            df_result['prev_noshow_2'] = df_result.groupby('patient_id')[target_col].shift(2).fillna(-1)
        else:
            df_result['prev_noshow_1'] = -1
            df_result['prev_noshow_2'] = -1
    return df_result.fillna(0)

def create_compound_target_encodings(train_df, val_df, test_df, target_col='label_noshow', n_splits=5):
    global_mean  = train_df[target_col].mean()
    lead3_bins   = [-1, 24, 168, np.inf]
    lead3_labels = ['short','mid','long']
    lead4_bins   = [-1, 24, 72, 168, np.inf]
    lead4_labels = ['same_day','short','mid','long']
    for df in [train_df, val_df, test_df]:
        df['_lead3_bucket']  = pd.cut(df['lead_time_hours'], bins=lead3_bins, labels=lead3_labels).astype(str)
        df['_lead4_bucket']  = pd.cut(df['lead_time_hours'], bins=lead4_bins, labels=lead4_labels).astype(str)
        df['_dist_bucket_str'] = df['distance_bucket'].astype(str)
    combos = [
        ('te_tsld', ['appointment_type','sms_sent','_lead3_bucket','_dist_bucket_str']),
        ('te_tsl4', ['appointment_type','sms_sent','_lead4_bucket']),
        ('te_tsl3', ['appointment_type','sms_sent','_lead3_bucket']),
        ('te_sld',  ['sms_sent','_lead3_bucket','_dist_bucket_str']),
        ('te_type_channel', ['appointment_type','booking_channel']),
        ('te_sms_dist',     ['sms_sent','_dist_bucket_str']),
        ('te_type_phone',   ['appointment_type','has_phone']),
    ]
    kf = KFold(n_splits=n_splits, shuffle=False)
    for feat_name, cols in combos:
        oof = np.full(len(train_df), np.nan)
        for _, (tr_idx, vl_idx) in enumerate(kf.split(train_df)):
            fold_map = train_df.iloc[tr_idx].groupby(cols)[target_col].mean().to_dict()
            keys = train_df.iloc[vl_idx][cols].apply(tuple, axis=1)
            oof[vl_idx] = keys.map(fold_map).values
        train_df[feat_name] = np.where(np.isnan(oof), global_mean, oof)
        full_map = train_df.groupby(cols)[target_col].mean().to_dict()
        for df in [val_df, test_df]:
            keys = df[cols].apply(tuple, axis=1)
            df[feat_name] = keys.map(full_map).fillna(global_mean)
    for df in [train_df, val_df, test_df]:
        df.drop(columns=[c for c in ['_lead3_bucket','_lead4_bucket','_dist_bucket_str'] if c in df.columns], inplace=True)
    return train_df, val_df, test_df

def create_report_proven_features(df):
    df['sms_timing_ratio'] = np.where(
        df['sms_sent'] == 1,
        df['sms_lead_hours'] / (df['lead_time_hours'] + 1),
        -1.0
    )
    wait_med = df['wait_mins_est'].median()
    df['risk_score'] = (
        (df['sms_sent'] == 0).astype(int)            * 2.1 +
        (df['prior_appt_count'] == 0).astype(int)    * 2.2 +
        (df['lead_time_hours'] >= 168).astype(int)   * 1.5 +
        (df['has_phone'] == 0).astype(int)           * 1.4 +
        (df['distance_bucket'] >= 3).astype(int)     * 1.4 +
        (df['booking_channel'] == 'web').astype(int) * 0.9 +
        (df['clinic_load_ratio'] > 1.0).astype(int)  * 1.1 +
        (df['wait_mins_est'] > wait_med).astype(int) * 1.1 +
        (df['ses_score'] < 0.3).astype(int)          * 0.6 +
        (df['age'] < 25).astype(int)                 * 0.5
    )
    if 'patient_avg_lead_time' in df.columns:
        df['lead_vs_patient_avg'] = df['lead_time_hours'] - df['patient_avg_lead_time']
    if 'distance_km' in df.columns:
        df['lead_x_dist'] = df['lead_time_hours'] * df['distance_km']
    df['lead_x_load']    = df['lead_time_hours'] * df['clinic_load_ratio']
    df['sms_x_new']      = ((df['sms_sent']==0).astype(int) * (df['appointment_type']=='new').astype(int))
    df['new_x_dist_far'] = ((df['appointment_type']=='new').astype(int) * (df['distance_bucket']>=3).astype(int))
    return df

def create_bayesian_smoothed_prior(df, k=3):
    if 'prior_noshow_count' not in df.columns:
        return df
    total = df['prior_appt_count'].sum()
    gpr   = df['prior_noshow_count'].sum() / total if total > 0 else 0.0
    df['prior_ns_smooth'] = (df['prior_noshow_count'] + k*gpr) / (df['prior_appt_count'] + k)
    return df

print("Tum FE fonksiyonlari tanimlandi.")
"""))

# CELL 5: Run FE pipeline
cells.append(cell("""
# CELL 5: Feature Engineering Pipeline

print("1/10 Temporal features...")
for df in [sub_train, sub_val, test_full]:
    create_temporal_features(df)

print("2/10 Patient history aggregations...")
sub_train = create_patient_history_aggregations(sub_train)
sub_val   = create_patient_history_aggregations(sub_val)
test_full = create_patient_history_aggregations(test_full)

print("3/10 Clinic load aggregations...")
sub_train = create_clinic_load_aggregations(sub_train)
sub_val   = create_clinic_load_aggregations(sub_val)
test_full = create_clinic_load_aggregations(test_full)

print("4/10 Hierarchical clinic encoding...")
sub_train = apply_hierarchical_clinic_encoding(sub_train, sub_train)
sub_val   = apply_hierarchical_clinic_encoding(sub_train, sub_val)
test_full = apply_hierarchical_clinic_encoding(sub_train, test_full)

print("5/10 Demographic proxy...")
sub_train = apply_patient_demographic_proxy(sub_train, sub_train)
sub_val   = apply_patient_demographic_proxy(sub_train, sub_val)
test_full = apply_patient_demographic_proxy(sub_train, test_full)

print("6/10 Advanced interactions...")
for df in [sub_train, sub_val, test_full]:
    create_advanced_interactions(df)

print("7/10 Multi-level target encoding...")
sub_train = apply_multi_level_target_encoding(sub_train, sub_train)
sub_val   = apply_multi_level_target_encoding(sub_train, sub_val)
test_full = apply_multi_level_target_encoding(sub_train, test_full)

print("8/10 Deep aggregations...")
sub_train = create_deep_aggregations(sub_train)
sub_val   = create_deep_aggregations(sub_val)
test_full = create_deep_aggregations(test_full)

print("9/10 Bulk count features...")
for df in [sub_train, sub_val, test_full]:
    generate_bulk_features(df)

print("10/10 Expand to 150+ features...")
sub_train = expand_to_150_plus(sub_train, sub_train)
sub_val   = expand_to_150_plus(sub_train, sub_val)
test_full = expand_to_150_plus(sub_train, test_full)

print("Report proven features + Compound TEs...")
for df in [sub_train, sub_val, test_full]:
    create_report_proven_features(df)
    create_bayesian_smoothed_prior(df)

sub_train, sub_val, test_full = create_compound_target_encodings(
    sub_train, sub_val, test_full, target_col=TARGET_COL, n_splits=5
)

print(f"FE tamamlandi. sub_train={sub_train.shape}, sub_val={sub_val.shape}, test={test_full.shape}")
"""))

# CELL 6: Feature selection
cells.append(cell("""
# CELL 6: Feature Secimi (28 feature)
feats = [f for f in KEEP_FEATURES if f in sub_train.columns]
missing = [f for f in KEEP_FEATURES if f not in sub_train.columns]
print(f"Mevcut feature: {len(feats)}")
if missing:
    print(f"EKSIK feature: {missing}")

y_train = sub_train[TARGET_COL]
y_val   = sub_val[TARGET_COL]
full    = pd.concat([sub_train, sub_val], ignore_index=True)
y_full  = full[TARGET_COL]

X_train = sub_train[feats].copy()
X_val   = sub_val[feats].copy()
X_full  = full[feats].copy()
X_test  = test_full[[f for f in feats if f in test_full.columns]].copy()

def prep_lgb(X):
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype('category')
    return X

print(f"X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")
"""))

# CELL 7: Model parameters
cells.append(cell("""
# CELL 7: Model Parametreleri (hardcoded — Optuna best params)

LGB_PARAMS = {
    "objective": "binary", "verbosity": -1, "random_state": 42,
    "n_estimators": 1000, "device": "gpu",
    "learning_rate": 0.020219656787379164,
    "num_leaves": 162, "max_depth": 4, "min_child_samples": 100,
    "subsample": 0.9420106491382974, "colsample_bytree": 0.8673231230890756,
    "reg_alpha": 0.013135157515272106, "reg_lambda": 0.02918769792430777,
    "scale_pos_weight": 1.184667867960534,
}

CB_PARAMS = {
    "random_seed": 42, "task_type": "GPU", "bootstrap_type": "Bernoulli",
    "verbose": 0, "iterations": 600,
    "learning_rate": 0.024373037556232553,
    "depth": 5, "l2_leaf_reg": 1.8318279021074506,
    "subsample": 0.8400459991724768, "scale_pos_weight": 1.4186381816580411,
}

XGB_PARAMS = {
    "objective": "binary:logistic", "random_state": 42,
    "n_estimators": 1000, "device": "cuda", "tree_method": "hist",
    "verbosity": 0,
    "learning_rate": 0.02593404276669306,
    "max_depth": 3, "min_child_weight": 84,
    "subsample": 0.6106372771180428, "colsample_bytree": 0.522960897531911,
    "reg_alpha": 0.054735411197986306, "reg_lambda": 0.5694775477760844,
    "scale_pos_weight": 3.344425431684574,
}

# Ensemble agirliklari (Gorev 1 optimizasyonundan)
W_LGB, W_CB, W_XGB = 0.5, 0.45, 0.05

print("Parametreler hazir:")
print(f"  LGB: lr={LGB_PARAMS['learning_rate']:.4f}, leaves={LGB_PARAMS['num_leaves']}, depth={LGB_PARAMS['max_depth']}")
print(f"  CB : lr={CB_PARAMS['learning_rate']:.4f}, depth={CB_PARAMS['depth']}, iter={CB_PARAMS['iterations']}")
print(f"  XGB: lr={XGB_PARAMS['learning_rate']:.4f}, depth={XGB_PARAMS['max_depth']}")
print(f"  Agirliklar: LGB={W_LGB}, CB={W_CB}, XGB={W_XGB}")
"""))

# CELL 8: Multi-seed training
cells.append(cell("""
# CELL 8: Multi-seed Training (5 seed x 3 model)

val_lgb = np.zeros(len(X_val));  val_cb  = np.zeros(len(X_val));  val_xgb = np.zeros(len(X_val))
test_lgb = np.zeros(len(X_test)); test_cb = np.zeros(len(X_test)); test_xgb = np.zeros(len(X_test))

X_tr_lgb = prep_lgb(X_train)
X_vl_lgb = prep_lgb(X_val)
X_fl_lgb = prep_lgb(X_full)
X_te_lgb = prep_lgb(X_test)

for i, seed in enumerate(SEEDS):
    print(f"Seed {seed} ({i+1}/{len(SEEDS)})...", flush=True)

    # LGB
    p = {**LGB_PARAMS, 'random_state': seed}
    m = lgb.LGBMClassifier(**p)
    m.fit(X_tr_lgb, y_train,
          eval_set=[(X_vl_lgb, y_val)],
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    val_lgb += m.predict_proba(X_vl_lgb)[:, 1]
    best_n = m.best_iteration_ or 300
    mf = lgb.LGBMClassifier(**{**p, 'n_estimators': best_n})
    mf.fit(X_fl_lgb, y_full, callbacks=[lgb.log_evaluation(-1)])
    test_lgb += mf.predict_proba(X_te_lgb)[:, 1]
    print(f"  LGB done (best_iter={best_n})", flush=True)

    # CB
    p_cb = {**CB_PARAMS, 'random_seed': seed}
    mf = cb.CatBoostClassifier(**p_cb)
    mf.fit(X_full, y_full, cat_features=[], verbose=0)
    val_cb  += mf.predict_proba(X_val)[:, 1]
    test_cb += mf.predict_proba(X_test)[:, 1]
    print(f"  CB  done", flush=True)

    # XGB
    p_xgb = {**XGB_PARAMS, 'random_state': seed}
    mf = xgb.XGBClassifier(**p_xgb)
    mf.fit(X_fl_lgb, y_full)
    val_xgb  += mf.predict_proba(X_vl_lgb)[:, 1]
    test_xgb += mf.predict_proba(X_te_lgb)[:, 1]
    print(f"  XGB done", flush=True)

val_lgb /= len(SEEDS); val_cb /= len(SEEDS); val_xgb /= len(SEEDS)
test_lgb /= len(SEEDS); test_cb /= len(SEEDS); test_xgb /= len(SEEDS)

sc_lgb = average_precision_score(y_val, val_lgb)
sc_cb  = average_precision_score(y_val, val_cb)
sc_xgb = average_precision_score(y_val, val_xgb)
print(f"Val PR-AUC  LGB={sc_lgb:.4f}  CB={sc_cb:.4f}  XGB={sc_xgb:.4f}")

r1 = rankdata(val_lgb)/len(val_lgb); r2 = rankdata(val_cb)/len(val_cb); r3 = rankdata(val_xgb)/len(val_xgb)
val_ens = average_precision_score(y_val, W_LGB*r1 + W_CB*r2 + W_XGB*r3)
print(f"Val Ensemble PR-AUC: {val_ens:.4f}")
"""))

# CELL 9: Pseudo-labeling
cells.append(cell("""
# CELL 9: Pseudo-Labeling (Negatif confidence ornekleri)

r1t = rankdata(test_lgb)/len(test_lgb)
r2t = rankdata(test_cb) /len(test_cb)
r3t = rankdata(test_xgb)/len(test_xgb)
base_preds = W_LGB*r1t + W_CB*r2t + W_XGB*r3t

POS_THRESH = 0.85
NEG_THRESH = 0.10

pos_mask = base_preds > POS_THRESH
neg_mask = base_preds < NEG_THRESH
print(f"Pseudo pos (>{POS_THRESH}): {pos_mask.sum()}")
print(f"Pseudo neg (<{NEG_THRESH}): {neg_mask.sum()}")

pseudo_pos = X_test[pos_mask].copy(); pseudo_pos[TARGET_COL] = 1
pseudo_neg = X_test[neg_mask].copy(); pseudo_neg[TARGET_COL] = 0
pseudo     = pd.concat([pseudo_pos, pseudo_neg], ignore_index=True)
y_pseudo   = pseudo[TARGET_COL]
X_pseudo   = pseudo[[f for f in feats if f in pseudo.columns]]

X_aug_base = pd.concat([X_train, X_pseudo[[f for f in feats if f in X_pseudo.columns]]], ignore_index=True)
y_aug      = pd.concat([y_train, y_pseudo], ignore_index=True)
X_fl_aug   = pd.concat([X_full, X_pseudo[[f for f in feats if f in X_pseudo.columns]]], ignore_index=True)
y_fl_aug   = pd.concat([y_full, y_pseudo], ignore_index=True)

print(f"Augmented train: {X_aug_base.shape} (original={len(X_train)}, +pseudo={len(pseudo)})")

val_lgb2 = np.zeros(len(X_val));  val_cb2  = np.zeros(len(X_val));  val_xgb2 = np.zeros(len(X_val))
test_lgb2= np.zeros(len(X_test)); test_cb2 = np.zeros(len(X_test)); test_xgb2= np.zeros(len(X_test))

for i, seed in enumerate(SEEDS):
    print(f"  Pseudo seed {seed} ({i+1}/{len(SEEDS)})...", flush=True)
    Xtr2 = prep_lgb(X_aug_base); Xfl2 = prep_lgb(X_fl_aug)

    # LGB
    p = {**LGB_PARAMS, 'random_state': seed}
    m = lgb.LGBMClassifier(**p)
    m.fit(Xtr2, y_aug, eval_set=[(X_vl_lgb, y_val)],
          callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
    val_lgb2 += m.predict_proba(X_vl_lgb)[:, 1]
    best_n = m.best_iteration_ or 300
    mf = lgb.LGBMClassifier(**{**p, 'n_estimators': best_n})
    mf.fit(Xfl2, y_fl_aug, callbacks=[lgb.log_evaluation(-1)])
    test_lgb2 += mf.predict_proba(X_te_lgb)[:, 1]

    # CB
    p_cb = {**CB_PARAMS, 'random_seed': seed}
    mf = cb.CatBoostClassifier(**p_cb)
    mf.fit(X_fl_aug, y_fl_aug, cat_features=[], verbose=0)
    val_cb2  += mf.predict_proba(X_val)[:, 1]
    test_cb2 += mf.predict_proba(X_test)[:, 1]

    # XGB
    p_xgb = {**XGB_PARAMS, 'random_state': seed}
    mf = xgb.XGBClassifier(**p_xgb)
    mf.fit(Xfl2, y_fl_aug)
    val_xgb2  += mf.predict_proba(X_vl_lgb)[:, 1]
    test_xgb2 += mf.predict_proba(X_te_lgb)[:, 1]

    print(f"    done", flush=True)

val_lgb2 /= len(SEEDS); val_cb2 /= len(SEEDS); val_xgb2 /= len(SEEDS)
test_lgb2/= len(SEEDS); test_cb2/= len(SEEDS); test_xgb2/= len(SEEDS)

r1p = rankdata(val_lgb2)/len(val_lgb2)
r2p = rankdata(val_cb2) /len(val_cb2)
r3p = rankdata(val_xgb2)/len(val_xgb2)
val_pseudo = average_precision_score(y_val, W_LGB*r1p + W_CB*r2p + W_XGB*r3p)
print(f"Pseudo ensemble Val PR-AUC: {val_pseudo:.4f}  (base: {val_ens:.4f})")

if val_pseudo > val_ens:
    final_lgb  = test_lgb2; final_cb  = test_cb2; final_xgb  = test_xgb2
    print("Pseudo KAZANDI — pseudo preds kullaniliyor.")
else:
    final_lgb  = test_lgb;  final_cb  = test_cb;  final_xgb  = test_xgb
    print("Pseudo KAZANAMADI — base preds korunuyor.")
"""))

# CELL 10: Submission
cells.append(cell("""
# CELL 10: Final Submission

r1f = rankdata(final_lgb)/len(final_lgb)
r2f = rankdata(final_cb) /len(final_cb)
r3f = rankdata(final_xgb)/len(final_xgb)
final_preds = W_LGB*r1f + W_CB*r2f + W_XGB*r3f

submission = sample_sub.copy()
submission['label_noshow'] = final_preds

# Dogrulama
assert len(submission) == 80000, "ERROR: Satir sayisi 80000 olmali"
assert submission['label_noshow'].isna().sum() == 0, "ERROR: NaN olmamali"
assert submission['label_noshow'].min() >= 0, "ERROR: Min >= 0 olmali"
assert submission['label_noshow'].max() <= 1, "ERROR: Max <= 1 olmali"
assert set(submission['appointment_id']) == set(sample_sub['appointment_id']), "ERROR: ID eslesme"

submission.to_csv('submission.csv', index=False)

print("Submission olusturuldu: submission.csv")
print(f"Shape: {submission.shape}")
print(f"Dagilim:")
print(submission['label_noshow'].describe().round(4).to_string())
print("TAMAM.")
"""))

# Build notebook JSON
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}
    },
    "cells": cells
}

with open(OUTPUT, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Notebook olusturuldu: {OUTPUT}")
print(f"Toplam cell: {len(cells)}")
