"""
No-Show Prediction — Feature Engineering Pipeline v3 (Final)
=============================================================
Datathon yarışması için production-ready feature engineering.
3 iterasyon EDA + derinleştirme analizinin final çıktısı.

v3 Changelog:
  v1 → v2: +8 feature (sms_timing, prior_risk interactions, engagement, etc.)
  v2 → v3:
    + lead_vs_patient_avg     (r=0.118)  hasta alışkanlığından sapma
    + dist_vs_patient_avg     (r=0.061)  mesafe alışkanlığından sapma
    + wait_vs_spec_avg        (r=0.080)  branş bekleme normundan sapma
    + sms_x_low_ses           (r=0.103)  no_sms × düşük SES
    + sms_x_young             (r=0.100)  no_sms × genç hasta
    + new_x_low_ses           (r=0.100)  yeni randevu × düşük SES
    + new_x_late              (r=0.072)  yeni randevu × geç saat
    + lead_long_x_web         (r=0.089)  uzun lead × web booking
    + no_phone_x_low_ses      (r=0.082)  telefonsuz × düşük SES
    + risk_score_v3            (r=0.283)  12-flag corr-weighted (v2: 0.277)
    + te_type_channel_sms     (r=0.230)  yeni compound TE
    + te_sms_lead_bin         (r=0.235)  yeni compound TE
    - V2 redundant'lar çıkarıldı (dist_x_wait r=0.92 with wait)
    - Multicolinearity temizliği tamamlandı
    - Dynamic rolling features reddedildi (r<0.06, test'te hesaplanamaz)
    - patient_id TE reddedildi (zayıf + yeni hastalar)
    Toplam: 55 feature

Kullanım:
    from feature_engineering_v3 import build_features, FEATURE_COLUMNS
    X_train, y_train, X_test, test_ids, feature_names = build_features()
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from pathlib import Path


# ============================================================
# 0. CONFIGURATION
# ============================================================
CFG = {
    "kfold_splits": 5,
    "kfold_seed": 42,
    "te_k_clinic": 10,
    "te_k_area": 20,
    "te_k_compound": 20,
    "te_k_specialty": 50,
    "bayesian_k": 3,
    # V3 risk score weights (correlation-proportional)
    "risk_weights": {
        "no_sms": 2.1, "is_new": 2.2, "lead_long": 1.5,
        "no_phone": 1.4, "dist_far": 1.4, "is_web": 0.9,
        "is_late": 0.7, "load_high": 1.1, "wait_high": 1.1,
        "low_ses": 0.6, "young": 0.5, "evening_book": 0.3,
    },
}


# ============================================================
# 1. DATA LOADING & MERGING
# ============================================================
def load_and_merge(train_path, test_path, patients_path, clinics_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    patients = pd.read_csv(patients_path)
    clinics = pd.read_csv(clinics_path)

    test["label_noshow"] = np.nan
    train["_is_train"] = True
    test["_is_train"] = False
    df = pd.concat([train, test], ignore_index=True)

    df = df.merge(patients, on="patient_id", how="left")
    df = df.merge(clinics, on=["clinic_id", "specialty"], how="left")

    df["appointment_datetime"] = pd.to_datetime(df["appointment_datetime"])
    df["booking_datetime"] = pd.to_datetime(df["booking_datetime"])

    return df


# ============================================================
# 2. TARGET ENCODING UTILITIES
# ============================================================
def _smoothed_map(col_vals, target_vals, k, global_mean):
    s = pd.Series(target_vals).groupby(col_vals).agg(["mean", "count"])
    return (s["count"] * s["mean"] + k * global_mean) / (s["count"] + k)


def kfold_target_encode(df, col_vals, target_col, k, n_splits, seed):
    """K-Fold TE: train → cross-encode, test → full-train map."""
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


# ============================================================
# 3. FEATURE ENGINEERING FUNCTIONS
# ============================================================

def add_temporal(df):
    df["log_lead_time"] = np.log1p(df["lead_time_hours"])
    df["lead_long"] = (df["lead_time_hours"] >= 168).astype(np.int8)
    df["is_late_afternoon"] = (df["appointment_hour"] >= 16).astype(np.int8)
    df["booking_hour"] = df["booking_datetime"].dt.hour
    df["booking_dow"] = df["booking_datetime"].dt.dayofweek
    df["is_evening_booking"] = (df["booking_hour"] >= 17).astype(np.int8)
    return df


def add_distance(df):
    df["log_distance"] = np.log1p(df["distance_km"])

    # V3: branş ortalamasından sapma
    spec_dist = df.loc[df["_is_train"]].groupby("specialty")["distance_km"].mean()
    df["dist_vs_spec_avg"] = df["distance_km"] - df["specialty"].map(spec_dist)
    df["dist_vs_spec_avg"] = df["dist_vs_spec_avg"].fillna(0)

    # V3: hasta ortalamasından sapma
    patient_dist = df.loc[df["_is_train"]].groupby("patient_id")["distance_km"].mean()
    df["dist_vs_patient_avg"] = df["distance_km"] - df["patient_id"].map(patient_dist)
    df["dist_vs_patient_avg"] = df["dist_vs_patient_avg"].fillna(0)

    return df


def add_sms(df):
    sms_med = df.loc[
        (df["sms_sent"] == 1) & df["sms_lead_hours"].notna(), "sms_lead_hours"
    ].median()

    df["sms_lead_filled"] = df["sms_lead_hours"].copy()
    df.loc[df["sms_sent"] == 0, "sms_lead_filled"] = 0
    df.loc[
        (df["sms_sent"] == 1) & df["sms_lead_hours"].isna(), "sms_lead_filled"
    ] = sms_med

    # V2: SMS timing ratio
    df["sms_timing_ratio"] = 0.0
    svld = (df["sms_sent"] == 1) & (df["sms_lead_hours"].notna())
    df.loc[svld, "sms_timing_ratio"] = (
        df.loc[svld, "sms_lead_hours"] / (df.loc[svld, "lead_time_hours"] + 1)
    )
    mr = df.loc[svld, "sms_timing_ratio"].median()
    df.loc[(df["sms_sent"] == 1) & (df["sms_lead_hours"].isna()), "sms_timing_ratio"] = mr

    # V2: policy deviation
    df["sms_policy_deviation"] = (df["sms_sent"] - df["sms_policy_prob"]).abs()

    return df


def add_patient(df):
    gm = df.loc[df["_is_train"], "label_noshow"].mean()
    k = CFG["bayesian_k"]

    df["prior_noshow_smoothed"] = (
        df["prior_noshow_count"] + gm * k
    ) / (df["prior_appt_count"] + k)

    df["is_new_patient"] = (df["prior_appt_count"] == 0).astype(np.int8)

    # V2: engagement
    df["engagement_score"] = (
        df["has_phone"]
        + (df["chronic_count"] > 0).astype(int)
        + (df["prior_appt_count"] >= 3).astype(int)
    ).astype(np.int8)

    # V3: hasta lead time alışkanlığından sapma
    patient_lead = df.loc[df["_is_train"]].groupby("patient_id")["lead_time_hours"].mean()
    df["lead_vs_patient_avg"] = df["lead_time_hours"] - df["patient_id"].map(patient_lead)
    df["lead_vs_patient_avg"] = df["lead_vs_patient_avg"].fillna(0)

    return df


def add_clinic(df):
    df["load_high"] = (df["clinic_load_ratio"] > 1.2).astype(np.int8)
    df["wait_high"] = (df["wait_mins_est"] > 60).astype(np.int8)

    # V2: hour × load
    df["hour_x_load"] = df["appointment_hour"] * df["clinic_load_ratio"]

    # V3: branş bekleme normundan sapma
    spec_wait = df.loc[df["_is_train"]].groupby("specialty")["wait_mins_est"].mean()
    df["wait_vs_spec_avg"] = df["wait_mins_est"] - df["specialty"].map(spec_wait)
    df["wait_vs_spec_avg"] = df["wait_vs_spec_avg"].fillna(0)

    return df


def add_categoricals(df):
    df["is_new_appt"] = (df["appointment_type"] == "new").astype(np.int8)
    ch = {"in_person": 0, "phone": 1, "web": 2}
    df["booking_channel_ord"] = df["booking_channel"].map(ch).astype(np.int8)
    df["is_web_booking"] = (df["booking_channel"] == "web").astype(np.int8)
    return df


def add_interactions(df):
    ll = df["log_lead_time"]
    ld = df["log_distance"]
    nosms = (1 - df["sms_sent"]).astype(np.int8)
    nop = (1 - df["has_phone"]).astype(np.int8)
    dfar = (df["distance_bucket"] >= 3).astype(np.int8)

    # === Continuous × Continuous (V2, proven) ===
    df["lead_x_dist"] = ll * ld
    df["lead_x_load"] = ll * df["clinic_load_ratio"]
    df["lead_x_wait"] = ll * df["wait_mins_est"]
    df["dist_x_load"] = ld * df["clinic_load_ratio"]

    # Ratio
    df["lead_per_prior"] = ll / (df["prior_appt_count"] + 1)
    df["wait_per_capacity"] = df["wait_mins_est"] / (df["capacity_daily"] + 1)

    # === Binary × Binary (V2, proven) ===
    df["sms_x_new"] = nosms * df["is_new_appt"]
    df["sms_x_lead_long"] = nosms * df["lead_long"]
    df["new_x_lead_long"] = df["is_new_appt"] * df["lead_long"]
    df["new_x_no_phone"] = df["is_new_appt"] * nop
    df["new_x_dist_far"] = df["is_new_appt"] * dfar
    df["sms_x_dist_far"] = nosms * dfar

    # === V2 prior risk × context ===
    df["prior_risk_x_nosms"] = df["prior_noshow_rate"] * nosms
    df["prior_risk_x_lead"] = df["prior_noshow_rate"] * ll
    df["prior_risk_x_new"] = df["prior_noshow_rate"] * df["is_new_appt"]

    # === V3 NEW: SES/yaş etkileşimleri ===
    low_ses = (df["ses_score"] < 0.3).astype(np.int8)
    young = (df["age"] < 30).astype(np.int8)
    df["sms_x_low_ses"] = nosms * low_ses
    df["sms_x_young"] = nosms * young
    df["new_x_low_ses"] = df["is_new_appt"] * low_ses
    df["new_x_late"] = df["is_new_appt"] * df["is_late_afternoon"]
    df["lead_long_x_web"] = df["lead_long"] * df["is_web_booking"]
    df["no_phone_x_low_ses"] = nop * low_ses

    return df


def add_risk_score(df):
    """V3 risk score: 12 flags, correlation-weighted. r=0.283."""
    w = CFG["risk_weights"]
    nosms = (1 - df["sms_sent"]).astype(float)
    nop = (1 - df["has_phone"]).astype(float)
    dfar = (df["distance_bucket"] >= 3).astype(float)

    df["risk_score"] = (
        nosms * w["no_sms"]
        + df["is_new_appt"].astype(float) * w["is_new"]
        + df["lead_long"].astype(float) * w["lead_long"]
        + nop * w["no_phone"]
        + dfar * w["dist_far"]
        + df["is_web_booking"].astype(float) * w["is_web"]
        + df["is_late_afternoon"].astype(float) * w["is_late"]
        + df["load_high"].astype(float) * w["load_high"]
        + df["wait_high"].astype(float) * w["wait_high"]
        + (df["ses_score"] < 0.3).astype(float) * w["low_ses"]
        + (df["age"] < 30).astype(float) * w["young"]
        + (df["booking_hour"] >= 17).astype(float) * w["evening_book"]
    )
    return df


def add_target_encodings(df):
    n, s = CFG["kfold_splits"], CFG["kfold_seed"]
    cold_mask = df["is_cold_start_clinic"] == 1

    # ── clinic (cold → specialty fallback) ──
    df["te_clinic"] = kfold_target_encode(
        df, df["clinic_id"].values, "label_noshow", CFG["te_k_clinic"], n, s
    )
    te_spec = kfold_target_encode(
        df, df["specialty"].values, "label_noshow", CFG["te_k_specialty"], n, s
    )
    vals = df["te_clinic"].values.copy()
    vals[cold_mask] = te_spec[cold_mask]
    df["te_clinic"] = vals

    # ── area ──
    df["te_area"] = kfold_target_encode(
        df, df["area_id"].values, "label_noshow", CFG["te_k_area"], n, s
    )

    # ── V2 compound: type × sms ──
    col = (df["appointment_type"] + "_" + df["sms_sent"].astype(str)).values
    df["te_type_sms"] = kfold_target_encode(df, col, "label_noshow", CFG["te_k_compound"], n, s)

    # ── V2 compound: clinic × type (cold → spec × type) ──
    col_ct = (df["clinic_id"].astype(str) + "_" + df["appointment_type"]).values
    df["te_clinic_type"] = kfold_target_encode(df, col_ct, "label_noshow", CFG["te_k_compound"], n, s)
    col_st = (df["specialty"] + "_" + df["appointment_type"]).values
    te_st = kfold_target_encode(df, col_st, "label_noshow", CFG["te_k_compound"], n, s)
    vals = df["te_clinic_type"].values.copy()
    vals[cold_mask] = te_st[cold_mask]
    df["te_clinic_type"] = vals

    # ── V2 compound: area × type ──
    col_at = (df["area_id"].astype(str) + "_" + df["appointment_type"]).values
    df["te_area_type"] = kfold_target_encode(df, col_at, "label_noshow", CFG["te_k_compound"], n, s)

    # ── V3 NEW compound: type × channel × sms (r=0.230) ──
    col_tcs = (df["appointment_type"] + "_" + df["booking_channel"] + "_" + df["sms_sent"].astype(str)).values
    df["te_type_channel_sms"] = kfold_target_encode(df, col_tcs, "label_noshow", CFG["te_k_compound"], n, s)

    # ── V3 NEW compound: sms × lead_bin (r=0.235) ──
    lead_bin = pd.cut(
        df["lead_time_hours"], bins=[0, 24, 168, 99999], labels=["short", "mid", "long"]
    ).astype(str)
    col_slb = (df["sms_sent"].astype(str) + "_" + lead_bin).values
    df["te_sms_lead_bin"] = kfold_target_encode(df, col_slb, "label_noshow", CFG["te_k_compound"], n, s)

    return df


# ============================================================
# 4. FEATURE COLUMN LIST — 55 FEATURES
# ============================================================
FEATURE_COLUMNS = [
    # ── Temporal (8) ──
    "log_lead_time",            # r=0.181  log1p lead_time_hours
    "lead_long",                # r=0.109  >=1 week flag
    "appointment_dow",          # r=0.005  haftanın günü
    "appointment_hour",         # r=0.033  randevu saati
    "is_late_afternoon",        # r=0.051  saat>=16 flag
    "is_weekend",               # r=0.029  hafta sonu
    "booking_hour",             # r=0.029  booking saati
    "booking_dow",              # r=0.036  booking günü
    # ── Distance (3) ──
    "log_distance",             # r=0.096  log1p distance_km
    "dist_vs_spec_avg",         # r=0.081  V3: branş ort. sapması
    "dist_vs_patient_avg",      # r=0.061  V3: hasta ort. sapması
    # ── SMS (4) ──
    "sms_sent",                 # r=-0.151 ana SMS flag
    "sms_lead_filled",          # r=-0.046 SMS timing (imputed)
    "sms_timing_ratio",         # r=-0.158 V2: sms_lead/lead_time
    "sms_policy_deviation",     # r=0.092  V2: klinik politika sapması
    # ── Patient (9) ──
    "age",                      # r=-0.029
    "ses_score",                # r=-0.039
    "has_phone",                # r=-0.100
    "chronic_count",            # r=-0.029
    "prior_appt_count",         # r=-0.025
    "prior_noshow_count",       # r=0.017
    "prior_noshow_smoothed",    # r=0.041  Bayesian smoothed
    "engagement_score",         # r=-0.073 V2: has_phone+chronic+exp
    "lead_vs_patient_avg",      # r=0.118  V3: hasta lead sapması
    # ── Clinic (6) ──
    "clinic_load_ratio",        # r=0.083
    "wait_mins_est",            # r=0.093
    "capacity_daily",           # r=0.022
    "sms_policy_prob",          # r=-0.053
    "hour_x_load",              # r=0.089  V2: appt_hour × load
    "wait_vs_spec_avg",         # r=0.080  V3: branş wait sapması
    # ── Categorical (2) ──
    "is_new_appt",              # r=0.158  new vs followup
    "booking_channel_ord",      # r=0.058  ordinal 0/1/2
    # ── Interactions (21) ──
    "lead_x_dist",              # r=0.209  log_lead × log_dist
    "lead_x_load",              # r=0.190  log_lead × load
    "lead_x_wait",              # r=0.171  log_lead × wait
    "dist_x_load",              # r=0.121  log_dist × load
    "lead_per_prior",           # r=0.103  log_lead / (prior+1)
    "wait_per_capacity",        # r=0.060  wait / (cap+1)
    "sms_x_new",                # r=0.175  no_sms × new
    "sms_x_lead_long",          # r=0.156  no_sms × lead_long
    "new_x_lead_long",          # r=0.174  new × lead_long
    "new_x_no_phone",           # r=0.118  new × no_phone
    "new_x_dist_far",           # r=0.203  new × dist>=3
    "sms_x_dist_far",           # r=0.164  no_sms × dist>=3
    "prior_risk_x_nosms",       # r=0.158  V2: prior_rate × no_sms
    "prior_risk_x_lead",        # r=0.150  V2: prior_rate × log_lead
    "prior_risk_x_new",         # r=0.155  V2: prior_rate × new
    "sms_x_low_ses",            # r=0.103  V3: no_sms × low SES
    "sms_x_young",              # r=0.100  V3: no_sms × age<30
    "new_x_low_ses",            # r=0.100  V3: new × low SES
    "new_x_late",               # r=0.072  V3: new × late afternoon
    "lead_long_x_web",          # r=0.089  V3: lead_long × web
    "no_phone_x_low_ses",       # r=0.082  V3: no_phone × low SES
    # ── Composite (1) ──
    "risk_score",               # r=0.283  V3: 12-flag weighted
    # ── Target Encodings (6) ──
    "te_clinic",                # r=0.089  cold → specialty fallback
    "te_area",                  # r=0.069
    "te_clinic_type",           # r=0.183  clinic × type
    "te_area_type",             # r=0.174  area × type
    "te_type_channel_sms",      # r=0.230  V3: type × channel × sms
    "te_sms_lead_bin",          # r=0.235  V3: sms × lead_bin
]

# V3'te çıkarılan feature'lar (V2'den beri)
DROPPED_V3 = {
    # ── V2'den çıkarılanlar (korundu) ──
    "sex": "sıfır sinyal",
    "appointment_month": "noise riski",
    "residence_lat/lon, clinic_lat/lon": "TE ile yakalanıyor",
    "distance_km, lead_time_hours": "log transform kullanılıyor",
    "prior_noshow_rate": "smoothed versiyonu var",
    "is_cold_start_clinic": "fallback TE kullanılıyor",
    # ── V3'te yeni çıkarılanlar ──
    "dist_x_wait": "wait_mins_est ile r=0.924 redundant",
    "lead_long_x_no_phone": "new_x_no_phone ile benzer segment, düşük marginal fayda",
    "late_x_wait_high": "düşük importance, new_x_late daha güçlü",
    "is_new_patient": "prior_appt_count + is_new_appt zaten yakalıyor",
    "is_young": "sms_x_young interaction olarak var, solo eklemeye gerek yok",
    "load_high, wait_high": "risk_score'da var, solo ekleme GBM'de redundant",
    "open_on_saturday, base_wait_mins_est": "düşük korelasyon (r<0.02)",
    "no_phone": "has_phone ile r=-1, interaction'larda nop olarak hesaplanıyor",
    # ── V3'te reddedilen yeni adaylar ──
    "patient/clinic rolling rates": "r<0.06, test'te hesaplanamaz",
    "patient_id TE": "r=0.057, 1048 yeni hasta sorunu",
    "patient_freq, days_since_last": "~0 sinyal",
    "non-linear transforms (sq, sqrt)": "log zaten var, marjinal fayda",
    "new_x_web": "new_x_lead_long ile yüksek örtüşme",
    "te_spec_type, te_spec_type_channel": "te_type_channel_sms daha güçlü, multicolinearity",
}


# ============================================================
# 5. MAIN PIPELINE
# ============================================================
def build_features(
    train_path="appointments_train.csv",
    test_path="appointments_test.csv",
    patients_path="patients.csv",
    clinics_path="clinics.csv",
    return_df=False,
    verbose=True,
):
    """
    Returns:
        X_train      (n_train, 55) float32
        y_train      (n_train,)    int8
        X_test       (n_test, 55)  float32
        test_ids     (n_test,)     appointment_id
        feature_names list[str]
    """
    vp = print if verbose else lambda *a, **k: None

    vp("[1/9] Veri yükleniyor...")
    df = load_and_merge(train_path, test_path, patients_path, clinics_path)
    n_tr = df["_is_train"].sum()
    n_te = (~df["_is_train"]).sum()
    vp(f"       Train: {n_tr:,} | Test: {n_te:,}")

    vp("[2/9] Temporal...")
    df = add_temporal(df)

    vp("[3/9] Distance + deviation...")
    df = add_distance(df)

    vp("[4/9] SMS...")
    df = add_sms(df)

    vp("[5/9] Patient + deviation...")
    df = add_patient(df)

    vp("[6/9] Clinic + deviation...")
    df = add_clinic(df)

    vp("[7/9] Categorical...")
    df = add_categoricals(df)

    vp("[8/9] Interactions + risk score...")
    df = add_interactions(df)
    df = add_risk_score(df)

    vp("[9/9] Target encodings (K-Fold + cold-start)...")
    df = add_target_encodings(df)

    # ── Split ──
    train_mask = df["_is_train"].values
    X_train = df.loc[train_mask, FEATURE_COLUMNS].values.astype(np.float32)
    y_train = df.loc[train_mask, "label_noshow"].values.astype(np.int8)
    X_test = df.loc[~train_mask, FEATURE_COLUMNS].values.astype(np.float32)
    test_ids = df.loc[~train_mask, "appointment_id"].values

    nan_total = np.isnan(X_train).sum() + np.isnan(X_test).sum()
    if nan_total > 0:
        vp(f"  ⚠ {nan_total} NaN → 0")
        X_train = np.nan_to_num(X_train, nan=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0)

    vp(f"\n✅ {len(FEATURE_COLUMNS)} feature | "
       f"X_train={X_train.shape} | X_test={X_test.shape}")

    if return_df:
        return X_train, y_train, X_test, test_ids, FEATURE_COLUMNS, df
    return X_train, y_train, X_test, test_ids, FEATURE_COLUMNS


# ============================================================
# 6. CLI
# ============================================================
if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "/mnt/user-data/uploads"
    p = Path(data_dir)

    X_train, y_train, X_test, test_ids, fnames = build_features(
        str(p / "appointments_train.csv"),
        str(p / "appointments_test.csv"),
        str(p / "patients.csv"),
        str(p / "clinics.csv"),
    )

    # Korelasyon
    print(f"\n{'─'*60}")
    corrs = [(fnames[i], float(np.corrcoef(X_train[:, i], y_train)[0, 1]))
             for i in range(len(fnames))]
    corrs.sort(key=lambda x: abs(x[1]), reverse=True)
    for name, c in corrs:
        print(f"  {name:35s} r={c:+.4f}")

    # Sanity
    print(f"\n{'─'*60}")
    print(f"y_train no-show rate: {y_train.mean():.4f}")
    print(f"NaN: {np.isnan(X_train).sum()} / {np.isnan(X_test).sum()}")
    print(f"Test IDs: {test_ids.min()}–{test_ids.max()}")
