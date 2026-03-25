"""
KAGGLE NOTEBOOK — No-Show Prediction V3 Feature Engineering
============================================================
Bu kodu Kaggle notebook'una yapıştır.
Mevcut notebook'taki TÜM kodları sil, temiz başla.

Adımlar:
  Cell 1: Veri yükleme
  Cell 2: V3 Feature Engineering (tek fonksiyon)
  Cell 3: Çalıştır ve kontrol et
  Cell 4: (İleride) Model eğitimi
"""

# ================================================================
# CELL 1: VERİ YÜKLEME
# ================================================================

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import KFold

# --- Kaggle dosya yolu ---
def get_kaggle_path():
    for dirname, _, filenames in os.walk('/kaggle/input'):
        if 'appointments_train.csv' in filenames:
            return dirname
    return None

BASE_PATH = get_kaggle_path()
if BASE_PATH is None:
    raise FileNotFoundError("Veri seti bulunamadı! Sağ taraftaki 'Data' sekmesinden ekleyin.")
print(f"✅ Veri seti: {BASE_PATH}")

# Ham dosyaları oku
train_raw = pd.read_csv(os.path.join(BASE_PATH, 'appointments_train.csv'))
test_raw  = pd.read_csv(os.path.join(BASE_PATH, 'appointments_test.csv'))
patients  = pd.read_csv(os.path.join(BASE_PATH, 'patients.csv'))
clinics   = pd.read_csv(os.path.join(BASE_PATH, 'clinics.csv'))

print(f"   Train: {train_raw.shape} | Test: {test_raw.shape}")
print(f"   Patients: {patients.shape} | Clinics: {clinics.shape}")
print(f"   No-show oranı: %{train_raw['label_noshow'].mean()*100:.2f}")


# ================================================================
# CELL 2: V3 FEATURE ENGINEERING PIPELINE
# ================================================================

# ---------- CONFIG ----------
CFG = {
    "kfold_splits": 5,
    "kfold_seed": 42,
    "te_k_clinic": 10,
    "te_k_area": 20,
    "te_k_compound": 20,
    "te_k_specialty": 50,
    "bayesian_k": 3,
    "risk_weights": {
        "no_sms": 2.1, "is_new": 2.2, "lead_long": 1.5,
        "no_phone": 1.4, "dist_far": 1.4, "is_web": 0.9,
        "is_late": 0.7, "load_high": 1.1, "wait_high": 1.1,
        "low_ses": 0.6, "young": 0.5, "evening_book": 0.3,
    },
}

# ---------- TARGET ENCODING ----------
def _smoothed_map(col_vals, target_vals, k, gm):
    s = pd.Series(target_vals).groupby(col_vals).agg(["mean", "count"])
    return (s["count"] * s["mean"] + k * gm) / (s["count"] + k)

def kfold_target_encode(df, col_vals, target_col, k, n_splits, seed):
    is_train = df["_is_train"].values
    target = df[target_col].values
    result = np.full(len(df), np.nan)
    gm = float(np.nanmean(target[is_train]))

    train_idx = np.where(is_train)[0]
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_tr, fold_va in kf.split(train_idx):
        ft, fv = train_idx[fold_tr], train_idx[fold_va]
        mapping = _smoothed_map(col_vals[ft], target[ft], k, gm)
        result[fv] = pd.Series(col_vals[fv]).map(mapping).values

    test_idx = np.where(~is_train)[0]
    full_map = _smoothed_map(col_vals[train_idx], target[train_idx], k, gm)
    result[test_idx] = pd.Series(col_vals[test_idx]).map(full_map).values

    return np.where(np.isnan(result), gm, result)

# ---------- MAIN BUILD FUNCTION ----------
def build_features_v3(train_raw, test_raw, patients, clinics):
    """
    V3 Feature Engineering — 60 feature, 0 NaN, cold-start fallback.
    
    Returns: X_train, y_train, X_test, test_ids, feature_names
    """
    print("[1/9] Merge...")
    test_raw_copy = test_raw.copy()
    test_raw_copy["label_noshow"] = np.nan
    train_raw_copy = train_raw.copy()
    train_raw_copy["_is_train"] = True
    test_raw_copy["_is_train"] = False
    
    df = pd.concat([train_raw_copy, test_raw_copy], ignore_index=True)
    df = df.merge(patients, on="patient_id", how="left")
    df = df.merge(clinics, on=["clinic_id", "specialty"], how="left")
    df["appointment_datetime"] = pd.to_datetime(df["appointment_datetime"])
    df["booking_datetime"] = pd.to_datetime(df["booking_datetime"])
    
    gm = df.loc[df["_is_train"], "label_noshow"].mean()
    n, s = CFG["kfold_splits"], CFG["kfold_seed"]
    
    # -------- [2/9] TEMPORAL --------
    print("[2/9] Temporal...")
    df["log_lead_time"] = np.log1p(df["lead_time_hours"])
    df["lead_long"] = (df["lead_time_hours"] >= 168).astype(np.int8)
    df["is_late_afternoon"] = (df["appointment_hour"] >= 16).astype(np.int8)
    df["booking_hour"] = df["booking_datetime"].dt.hour
    df["booking_dow"] = df["booking_datetime"].dt.dayofweek
    df["is_evening_booking"] = (df["booking_hour"] >= 17).astype(np.int8)
    
    # -------- [3/9] DISTANCE + DEVIATION --------
    print("[3/9] Distance...")
    df["log_distance"] = np.log1p(df["distance_km"])
    
    spec_dist = df.loc[df["_is_train"]].groupby("specialty")["distance_km"].mean()
    df["dist_vs_spec_avg"] = df["distance_km"] - df["specialty"].map(spec_dist)
    df["dist_vs_spec_avg"] = df["dist_vs_spec_avg"].fillna(0)
    
    patient_dist = df.loc[df["_is_train"]].groupby("patient_id")["distance_km"].mean()
    df["dist_vs_patient_avg"] = df["distance_km"] - df["patient_id"].map(patient_dist)
    df["dist_vs_patient_avg"] = df["dist_vs_patient_avg"].fillna(0)
    
    # -------- [4/9] SMS --------
    print("[4/9] SMS...")
    sms_med = df.loc[(df["sms_sent"]==1) & df["sms_lead_hours"].notna(), "sms_lead_hours"].median()
    
    df["sms_lead_filled"] = df["sms_lead_hours"].copy()
    df.loc[df["sms_sent"]==0, "sms_lead_filled"] = 0
    df.loc[(df["sms_sent"]==1) & df["sms_lead_hours"].isna(), "sms_lead_filled"] = sms_med
    
    df["sms_timing_ratio"] = 0.0
    svld = (df["sms_sent"]==1) & (df["sms_lead_hours"].notna())
    df.loc[svld, "sms_timing_ratio"] = df.loc[svld, "sms_lead_hours"] / (df.loc[svld, "lead_time_hours"] + 1)
    mr = df.loc[svld, "sms_timing_ratio"].median()
    df.loc[(df["sms_sent"]==1) & (df["sms_lead_hours"].isna()), "sms_timing_ratio"] = mr
    
    df["sms_policy_deviation"] = (df["sms_sent"] - df["sms_policy_prob"]).abs()
    
    # -------- [5/9] PATIENT + DEVIATION --------
    print("[5/9] Patient...")
    k_bayes = CFG["bayesian_k"]
    df["prior_noshow_smoothed"] = (df["prior_noshow_count"] + gm * k_bayes) / (df["prior_appt_count"] + k_bayes)
    
    df["engagement_score"] = (
        df["has_phone"] + (df["chronic_count"] > 0).astype(int) + (df["prior_appt_count"] >= 3).astype(int)
    ).astype(np.int8)
    
    patient_lead = df.loc[df["_is_train"]].groupby("patient_id")["lead_time_hours"].mean()
    df["lead_vs_patient_avg"] = df["lead_time_hours"] - df["patient_id"].map(patient_lead)
    df["lead_vs_patient_avg"] = df["lead_vs_patient_avg"].fillna(0)
    
    # -------- [6/9] CLINIC + DEVIATION --------
    print("[6/9] Clinic...")
    df["hour_x_load"] = df["appointment_hour"] * df["clinic_load_ratio"]
    
    spec_wait = df.loc[df["_is_train"]].groupby("specialty")["wait_mins_est"].mean()
    df["wait_vs_spec_avg"] = df["wait_mins_est"] - df["specialty"].map(spec_wait)
    df["wait_vs_spec_avg"] = df["wait_vs_spec_avg"].fillna(0)
    
    # -------- [7/9] CATEGORICAL --------
    print("[7/9] Categorical...")
    df["is_new_appt"] = (df["appointment_type"] == "new").astype(np.int8)
    df["booking_channel_ord"] = df["booking_channel"].map({"in_person": 0, "phone": 1, "web": 2}).astype(np.int8)
    df["is_web_booking"] = (df["booking_channel"] == "web").astype(np.int8)
    
    # -------- [8/9] INTERACTIONS + RISK SCORE --------
    print("[8/9] Interactions + risk score...")
    ll = df["log_lead_time"]
    ld = df["log_distance"]
    nosms = (1 - df["sms_sent"]).astype(np.int8)
    nop = (1 - df["has_phone"]).astype(np.int8)
    dfar = (df["distance_bucket"] >= 3).astype(np.int8)
    low_ses = (df["ses_score"] < 0.3).astype(np.int8)
    young = (df["age"] < 30).astype(np.int8)
    
    # Continuous × Continuous
    df["lead_x_dist"] = ll * ld
    df["lead_x_load"] = ll * df["clinic_load_ratio"]
    df["lead_x_wait"] = ll * df["wait_mins_est"]
    df["dist_x_load"] = ld * df["clinic_load_ratio"]
    df["lead_per_prior"] = ll / (df["prior_appt_count"] + 1)
    df["wait_per_capacity"] = df["wait_mins_est"] / (df["capacity_daily"] + 1)
    
    # Binary × Binary (V2 proven)
    df["sms_x_new"] = nosms * df["is_new_appt"]
    df["sms_x_lead_long"] = nosms * df["lead_long"]
    df["new_x_lead_long"] = df["is_new_appt"] * df["lead_long"]
    df["new_x_no_phone"] = df["is_new_appt"] * nop
    df["new_x_dist_far"] = df["is_new_appt"] * dfar
    df["sms_x_dist_far"] = nosms * dfar
    
    # Prior risk × context (V2)
    df["prior_risk_x_nosms"] = df["prior_noshow_rate"] * nosms
    df["prior_risk_x_lead"] = df["prior_noshow_rate"] * ll
    df["prior_risk_x_new"] = df["prior_noshow_rate"] * df["is_new_appt"]
    
    # SES/yaş cross (V3 NEW)
    df["sms_x_low_ses"] = nosms * low_ses
    df["sms_x_young"] = nosms * young
    df["new_x_low_ses"] = df["is_new_appt"] * low_ses
    df["new_x_late"] = df["is_new_appt"] * df["is_late_afternoon"]
    df["lead_long_x_web"] = df["lead_long"] * df["is_web_booking"]
    df["no_phone_x_low_ses"] = nop * low_ses
    
    # Risk score (V3: 12-flag, corr-weighted, r=0.283)
    w = CFG["risk_weights"]
    df["risk_score"] = (
        nosms.astype(float) * w["no_sms"]
        + df["is_new_appt"].astype(float) * w["is_new"]
        + df["lead_long"].astype(float) * w["lead_long"]
        + nop.astype(float) * w["no_phone"]
        + dfar.astype(float) * w["dist_far"]
        + df["is_web_booking"].astype(float) * w["is_web"]
        + df["is_late_afternoon"].astype(float) * w["is_late"]
        + (df["clinic_load_ratio"] > 1.2).astype(float) * w["load_high"]
        + (df["wait_mins_est"] > 60).astype(float) * w["wait_high"]
        + low_ses.astype(float) * w["low_ses"]
        + young.astype(float) * w["young"]
        + df["is_evening_booking"].astype(float) * w["evening_book"]
    )
    
    # -------- [9/9] TARGET ENCODINGS --------
    print("[9/9] Target encodings (K-Fold + cold-start)...")
    cold_mask = df["is_cold_start_clinic"] == 1
    
    # clinic TE (cold → specialty fallback)
    df["te_clinic"] = kfold_target_encode(df, df["clinic_id"].values, "label_noshow", CFG["te_k_clinic"], n, s)
    te_spec = kfold_target_encode(df, df["specialty"].values, "label_noshow", CFG["te_k_specialty"], n, s)
    vals = df["te_clinic"].values.copy()
    vals[cold_mask] = te_spec[cold_mask]
    df["te_clinic"] = vals
    
    # area TE
    df["te_area"] = kfold_target_encode(df, df["area_id"].values, "label_noshow", CFG["te_k_area"], n, s)
    
    # clinic × type TE (cold → spec × type fallback)
    col_ct = (df["clinic_id"].astype(str) + "_" + df["appointment_type"]).values
    df["te_clinic_type"] = kfold_target_encode(df, col_ct, "label_noshow", CFG["te_k_compound"], n, s)
    col_st = (df["specialty"] + "_" + df["appointment_type"]).values
    te_st = kfold_target_encode(df, col_st, "label_noshow", CFG["te_k_compound"], n, s)
    vals = df["te_clinic_type"].values.copy()
    vals[cold_mask] = te_st[cold_mask]
    df["te_clinic_type"] = vals
    
    # area × type TE
    col_at = (df["area_id"].astype(str) + "_" + df["appointment_type"]).values
    df["te_area_type"] = kfold_target_encode(df, col_at, "label_noshow", CFG["te_k_compound"], n, s)
    
    # V3: type × channel × sms TE (r=0.230)
    col_tcs = (df["appointment_type"] + "_" + df["booking_channel"] + "_" + df["sms_sent"].astype(str)).values
    df["te_type_channel_sms"] = kfold_target_encode(df, col_tcs, "label_noshow", CFG["te_k_compound"], n, s)
    
    # V3: sms × lead_bin TE (r=0.235)
    lead_bin = pd.cut(df["lead_time_hours"], bins=[0, 24, 168, 99999], labels=["short", "mid", "long"]).astype(str)
    col_slb = (df["sms_sent"].astype(str) + "_" + lead_bin).values
    df["te_sms_lead_bin"] = kfold_target_encode(df, col_slb, "label_noshow", CFG["te_k_compound"], n, s)
    
    # type × sms TE (V2, proven)
    col_ts = (df["appointment_type"] + "_" + df["sms_sent"].astype(str)).values
    df["te_type_sms"] = kfold_target_encode(df, col_ts, "label_noshow", CFG["te_k_compound"], n, s)
    
    # -------- FEATURE LIST --------
    FEATURES = [
        # Temporal (8)
        "log_lead_time", "lead_long", "appointment_dow", "appointment_hour",
        "is_late_afternoon", "is_weekend", "booking_hour", "booking_dow",
        # Distance (3)
        "log_distance", "dist_vs_spec_avg", "dist_vs_patient_avg",
        # SMS (4)
        "sms_sent", "sms_lead_filled", "sms_timing_ratio", "sms_policy_deviation",
        # Patient (9)
        "age", "ses_score", "has_phone", "chronic_count", "prior_appt_count",
        "prior_noshow_count", "prior_noshow_smoothed", "engagement_score",
        "lead_vs_patient_avg",
        # Clinic (6)
        "clinic_load_ratio", "wait_mins_est", "capacity_daily", "sms_policy_prob",
        "hour_x_load", "wait_vs_spec_avg",
        # Categorical (2)
        "is_new_appt", "booking_channel_ord",
        # Interactions (21)
        "lead_x_dist", "lead_x_load", "lead_x_wait", "dist_x_load",
        "lead_per_prior", "wait_per_capacity",
        "sms_x_new", "sms_x_lead_long", "new_x_lead_long", "new_x_no_phone",
        "new_x_dist_far", "sms_x_dist_far",
        "prior_risk_x_nosms", "prior_risk_x_lead", "prior_risk_x_new",
        "sms_x_low_ses", "sms_x_young", "new_x_low_ses",
        "new_x_late", "lead_long_x_web", "no_phone_x_low_ses",
        # Composite (1)
        "risk_score",
        # Target Encodings (7)
        "te_clinic", "te_area", "te_type_sms", "te_clinic_type",
        "te_area_type", "te_type_channel_sms", "te_sms_lead_bin",
    ]
    
    # -------- EXTRACT --------
    train_mask = df["_is_train"].values
    X_train = df.loc[train_mask, FEATURES].values.astype(np.float32)
    y_train = df.loc[train_mask, "label_noshow"].values.astype(np.int8)
    X_test = df.loc[~train_mask, FEATURES].values.astype(np.float32)
    test_ids = df.loc[~train_mask, "appointment_id"].values
    
    # NaN → 0
    nan_count = np.isnan(X_train).sum() + np.isnan(X_test).sum()
    if nan_count > 0:
        print(f"  ⚠ {nan_count} NaN → 0")
        X_train = np.nan_to_num(X_train, nan=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0)
    
    print(f"\n✅ V3 FE tamamlandı!")
    print(f"   {len(FEATURES)} feature | X_train={X_train.shape} | X_test={X_test.shape}")
    
    return X_train, y_train, X_test, test_ids, FEATURES


# ================================================================
# CELL 3: ÇALIŞTIR
# ================================================================

X_train, y_train, X_test, test_ids, feature_names = build_features_v3(
    train_raw, test_raw, patients, clinics
)

# Hızlı kontrol
print(f"\n--- Kontrol ---")
print(f"No-show rate: {y_train.mean():.4f}")
print(f"NaN: train={np.isnan(X_train).sum()}, test={np.isnan(X_test).sum()}")
print(f"Test IDs: {test_ids.min()} – {test_ids.max()}")
print(f"Feature sayısı: {len(feature_names)}")

# Top korelasyonlar
print(f"\nTop 10 feature (korelasyona göre):")
corrs = [(feature_names[i], abs(float(np.corrcoef(X_train[:,i], y_train)[0,1]))) 
         for i in range(len(feature_names))]
corrs.sort(key=lambda x: x[1], reverse=True)
for name, c in corrs[:10]:
    print(f"  {name:30s} |r|={c:.4f}")


# ================================================================
# CELL 4: MODEL EĞİTİMİ (ileride buraya LightGBM/XGBoost gelecek)
# ================================================================

# X_train, y_train, X_test, test_ids hazır.
# Örnek submission:
#
# sample_sub = pd.DataFrame({
#     'appointment_id': test_ids,
#     'label_noshow': predictions  # model output
# })
# sample_sub.to_csv('submission.csv', index=False)
