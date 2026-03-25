# SUBMISSION B — Feature Engineering + Signal Discovery
## Eren İçin Detaylı Teknik Yol Haritası
### DATA LEAGUE'26 | SarData Takımı | Mart 2026

---

## 0. DURUM ÖZETİ — NEREDEYIZ, NEREYE GİDİYORUZ?

### Mevcut Durum
- **En iyi LB skoru:** 0.5150774 (27/64)
- **Top 10 eşiği:** ~0.5155
- **Top 1:** 0.5160861
- **Kapanması gereken fark:** +0.0004 (Top 10), +0.0010 (Top 1)
- **Mevcut pipeline (senin repon):** 27 feature, Stage 1-5 tamamlanmış, Stage 6 bekliyor
- **Kanıtlanmış tavan:** V5=V7=0.5150774 — aynı FE + aynı model ailesi ile bu skor aşılamıyor

### Senin Görevin (Submission B)
Mevcut 27 feature setine **kanıtlanmış yeni sinyaller** ekleyerek modele giren bilgi kalitesini artırmak. Ekip raporu bu sinyallerin varlığını ve korelasyonlarını kanıtlamış ama senin reponda henüz implemente edilmemiş.

### Kritik Kural
**Mevcut pipeline'ı bozma.** Stage 1-2 olduğu gibi kalacak. Sadece Stage 3 (feature_engineering.py) ve Stage 4 (statistical_tests.py) üzerinde çalışacaksın. Stage 5-6'yı arkadaşın (Submission A hattı) handle edecek.

---

## 1. MİMARİ PLAN — HANGİ DOSYALAR DEĞİŞECEK?

```
scripts/
├── feature_engineering.py        ← ANA ÇALIŞMA ALANI (3 yeni fonksiyon)
├── utils/
│   └── statistical_tests.py      ← Stage 4 yeniden çalıştırılacak
│
processed_data/
├── stage3/                       ← Yeni parquet'ler üretilecek
│   ├── sub_train_fe_v2.parquet
│   ├── sub_val_fe_v2.parquet
│   └── test_fe_v2.parquet
├── stage4/                       ← Yeni filtrelenmiş feature listesi
│   ├── train_v2.parquet
│   └── final_feature_list_v2.json
```

**Dokunulmayacak dosyalar:** config.py, data_loader.py, validation.py, model_trainer.py, engine.py

---

## 2. GÖREV 1: K-FOLD LEAKAGE-FREE COMPOUND TARGET ENCODING

### 2.1 Neden Gerekli?

Ekip raporunda en güçlü tekil feature olarak kanıtlanmış:

| Compound TE | Pearson r | Unique Levels |
|---|---|---|
| type × sms × lead_bucket × dist_bucket | **0.3488** | 24 |
| type × sms × lead4_bucket | 0.3199 | 16 |
| type × sms × channel × lead_bucket | 0.3175 | 36 |
| type × sms × lead_bucket × phone | 0.3145 | 18 |
| type × sms × lead3_bucket | 0.3144 | 12 |

Karşılaştırma: Senin mevcut en güçlü TE'n (`hier_score`) muhtemelen r~0.09 civarında. Bu compound TE'ler **3-4x daha güçlü sinyal** taşıyor.

Senin repodaki `apply_multi_level_target_encoding` fonksiyonu 2-way pair TE'ler üretiyor (specialty×dow, area×dow vs.). Ama 3-way ve 4-way compound TE'ler yok, ve **K-Fold leakage protection** yok (sadece train mean → target map şeklinde, fold-aware değil).

### 2.2 Uygulama Mantığı

**Problem:** Basit train mean TE target leakage yaratır. Bir satırın kendi label'ı, kendi TE değerini etkiler.
**Çözüm:** 5-Fold TE — her fold'un TE değeri diğer 4 fold'dan hesaplanır. Test seti için tüm train'in ortalaması kullanılır.

### 2.3 Eklenecek Kod

`feature_engineering.py` dosyasına şu fonksiyonu ekle:

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

def create_compound_target_encodings(train_df, val_df, test_df, target_col='label_noshow', n_splits=5):
    """
    K-Fold Leakage-Free Compound Target Encoding.
    
    Raporda kanıtlanmış en güçlü sinyaller:
    - type × sms × lead_bucket × dist_bucket  (r=0.349, 24 unique)
    - type × sms × lead4_bucket                (r=0.320, 16 unique)
    - type × sms × lead3_bucket                (r=0.314, 12 unique)
    - sms × lead_bucket × dist_bucket          (r=0.279, 12 unique)
    - clinic TE with specialty fallback         (r=0.089, 29 unique)
    
    Cold-start fallback zinciri:
    clinic_id → specialty → global_mean
    Psychiatry branşı (test'te var, train'de yok) → global_mean
    """
    
    global_mean = train_df[target_col].mean()
    
    # -----------------------------------------------------------------
    # ADIM 1: Ön koşul — bucket feature'ları oluştur
    # -----------------------------------------------------------------
    for df in [train_df, val_df, test_df]:
        # Lead time 3-bucket (short / mid / long)
        df['lead3_bucket'] = pd.cut(
            df['lead_time_hours'],
            bins=[-1, 24, 168, float('inf')],
            labels=['short', 'mid', 'long']
        ).astype(str)
        
        # Lead time 4-bucket (daha ince granülite)
        df['lead4_bucket'] = pd.cut(
            df['lead_time_hours'],
            bins=[-1, 24, 72, 168, float('inf')],
            labels=['same_day', 'short', 'mid', 'long']
        ).astype(str)
        
        # Distance bucket — zaten mevcut ama string'e çevirelim
        df['dist_bucket_str'] = df['distance_bucket'].astype(str)
        
        # appointment_type — zaten mevcut
        # sms_sent — zaten mevcut
    
    # -----------------------------------------------------------------
    # ADIM 2: Compound TE tanımları
    # -----------------------------------------------------------------
    compound_definitions = {
        # EN GÜÇLÜ — 4-way (r=0.349)
        'te_type_sms_lead_dist': ['appointment_type', 'sms_sent', 'lead3_bucket', 'dist_bucket_str'],
        
        # 3-way varyasyonlar
        'te_type_sms_lead4':    ['appointment_type', 'sms_sent', 'lead4_bucket'],
        'te_type_sms_lead3':    ['appointment_type', 'sms_sent', 'lead3_bucket'],
        'te_sms_lead_dist':     ['sms_sent', 'lead3_bucket', 'dist_bucket_str'],
        
        # 2-way — booking channel dahil
        'te_type_channel':      ['appointment_type', 'booking_channel'],
    }
    
    # -----------------------------------------------------------------
    # ADIM 3: K-Fold TE uygula (Train için leakage-free)
    # -----------------------------------------------------------------
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    for te_name, group_cols in compound_definitions.items():
        print(f"  Computing {te_name} ({' × '.join(group_cols)})...")
        
        # Train: K-Fold out-of-fold encoding
        train_df[te_name] = np.nan
        
        for fold_train_idx, fold_val_idx in kf.split(train_df):
            fold_train = train_df.iloc[fold_train_idx]
            
            # Bu fold'un train kısmından TE hesapla
            fold_means = fold_train.groupby(group_cols)[target_col].mean().reset_index()
            fold_means.rename(columns={target_col: '_te_val'}, inplace=True)
            
            # Fold validation kısmına uygula
            fold_val = train_df.iloc[fold_val_idx].copy()
            fold_val = fold_val.merge(fold_means, on=group_cols, how='left')
            
            train_df.loc[fold_val_idx, te_name] = fold_val['_te_val'].values
        
        # Kalan NaN'ları global mean ile doldur
        train_df[te_name] = train_df[te_name].fillna(global_mean)
        
        # Val & Test: Tüm train'den hesaplanan TE
        full_means = train_df.groupby(group_cols)[target_col].mean().reset_index()
        full_means.rename(columns={target_col: '_te_val'}, inplace=True)
        
        for df in [val_df, test_df]:
            df[te_name] = df.merge(full_means, on=group_cols, how='left')['_te_val'].values
            df[te_name] = df[te_name].fillna(global_mean)  # Cold-start fallback
    
    # -----------------------------------------------------------------
    # ADIM 4: Geçici bucket kolonlarını temizle
    # -----------------------------------------------------------------
    temp_cols = ['lead3_bucket', 'lead4_bucket', 'dist_bucket_str']
    for df in [train_df, val_df, test_df]:
        df.drop(columns=[c for c in temp_cols if c in df.columns], inplace=True)
    
    print(f"  Compound TE tamamlandı. {len(compound_definitions)} yeni feature eklendi.")
    return train_df, val_df, test_df
```

### 2.4 Doğrulama Kontrol Listesi

Kodu yazdıktan sonra şu kontrolleri yap:

1. **Leakage kontrolü:** `train_df['te_type_sms_lead_dist']` ile `train_df['label_noshow']` arasında Pearson korelasyon hesapla. r ~ 0.30-0.35 arası olmalı. Eğer r > 0.50 çıkarsa leakage var demektir — KFold düzgün çalışmıyor.
2. **NaN kontrolü:** `train_df['te_type_sms_lead_dist'].isna().sum()` = 0 olmalı.
3. **Cold-start kontrolü:** Test'teki Psychiatry branşı (468 randevu) için TE değerleri global_mean'e düşmeli. Kontrol: `test_df[test_df['specialty'] == 'psychiatry']['te_type_sms_lead_dist'].nunique()` — düşük bir sayı olmalı.
4. **Unique value kontrolü:** `train_df['te_type_sms_lead_dist'].nunique()` ~ 20-24 arası olmalı (rapordaki 24'e yakın).

---

## 3. GÖREV 2: COMPOSITE RISK SCORE

### 3.1 Neden Gerekli?

Raporda tek başına en güçlü handcrafted feature (r=0.283). 12 binary risk flag'inin korelasyon-ağırlıklı toplamı. Score 0'da %8, Score 13'te %97 no-show — **12x range**. Tree model'in bu kadar çok binary flag'i kendi başına optimal şekilde birleştirmesi mümkün ama garanti değil. Bu composite, modele önceden hazırlanmış bir "risk haritası" veriyor.

### 3.2 Eklenecek Kod

```python
def create_composite_risk_score(df):
    """
    12-flag korelasyon-ağırlıklı Composite Risk Score.
    Raporda r=0.283 ile kanıtlanmış en güçlü handcrafted feature.
    
    Score 0 = %8 no-show, Score 13 = %97 no-show (12x range)
    """
    
    # Binary risk flag'lerini oluştur (eğer yoksa)
    df['flag_no_sms'] = (df['sms_sent'] == 0).astype(int)
    df['flag_is_new'] = (df['appointment_type'] == 'new').astype(int)
    df['flag_lead_long'] = (df['lead_time_hours'] >= 168).astype(int)  # 7+ gün
    df['flag_no_phone'] = (df['has_phone'] == 0).astype(int)
    df['flag_dist_far'] = (df['distance_bucket'] >= 3).astype(int)
    df['flag_is_web'] = (df['booking_channel'] == 'web').astype(int)
    df['flag_is_late'] = (df['appointment_datetime'].dt.hour >= 16).astype(int) if 'appointment_datetime' in df.columns else 0
    df['flag_load_high'] = (df['clinic_load_ratio'] > 1.0).astype(int)
    df['flag_wait_high'] = (df['wait_mins_est'] > df['wait_mins_est'].median()).astype(int)
    df['flag_low_ses'] = (df['ses_score'] < 0.3).astype(int)
    df['flag_young'] = (df['age'] < 25).astype(int)
    
    # Booking hour'a erişim varsa
    if 'booking_datetime' in df.columns:
        try:
            booking_hour = pd.to_datetime(df['booking_datetime']).dt.hour
            df['flag_eve_booking'] = (booking_hour >= 17).astype(int)
        except:
            df['flag_eve_booking'] = 0
    else:
        df['flag_eve_booking'] = 0
    
    # Korelasyon-ağırlıklı composite score
    # Ağırlıklar rapordaki EDA korelasyonlarından türetilmiş
    df['risk_score'] = (
        df['flag_no_sms']      * 2.1 +
        df['flag_is_new']      * 2.2 +
        df['flag_lead_long']   * 1.5 +
        df['flag_no_phone']    * 1.4 +
        df['flag_dist_far']    * 1.4 +
        df['flag_is_web']      * 0.9 +
        df['flag_is_late']     * 0.7 +
        df['flag_load_high']   * 1.1 +
        df['flag_wait_high']   * 1.1 +
        df['flag_low_ses']     * 0.6 +
        df['flag_young']       * 0.5 +
        df['flag_eve_booking'] * 0.3
    )
    
    # Bireysel flag'leri modele vermek yerine sadece composite'i tut
    # (flag'ler kendi başına zayıf, composite güçlü)
    flag_cols = [c for c in df.columns if c.startswith('flag_')]
    df.drop(columns=flag_cols, inplace=True)
    
    print(f"  Risk score eklendi. Range: [{df['risk_score'].min():.1f}, {df['risk_score'].max():.1f}]")
    return df
```

### 3.3 Doğrulama

1. `df['risk_score'].describe()` — min yaklaşık 0, max yaklaşık 12-13 olmalı
2. Korelasyon: `df[['risk_score', 'label_noshow']].corr()` → r ~ 0.25-0.30 bekleniyor
3. Risk grupları: `df.groupby(pd.qcut(df['risk_score'], 5))['label_noshow'].mean()` → monoton artan olmalı

### 3.4 ÖNEMLİ: Flag'leri Drop Etme Kararı

Yukarıdaki kodda flag'leri drop ediyorum çünkü:
- Her flag tekil olarak zayıf (r < 0.05 çoğu)
- Composite bunların bilgisini zaten kodluyor
- 12 ekstra binary kolon modelin arama uzayını gereksiz büyütür
- Stage 4'teki IV testi zaten çoğunu atacaktı

**Ama**, eğer Stage 4 IV testinde bazı flag'ler IV > 0.02 çıkıyorsa onları tutabilirsin. Risk score + güçlü bireysel flag'ler birlikte verilebilir. Bu kararı Stage 4 sonucuna göre ver.

---

## 4. GÖREV 3: LEAD_VS_PATIENT_AVG (Hasta Sapma Feature'ı)

### 4.1 Neden Gerekli?

Raporda GBM feature importance #4 ve r=0.118. Senin reponda `patient_avg_lead_time` zaten var (expanding window ile hesaplanmış). Ama "hastanın bu randevusu kendi ortalamasından ne kadar sapıyor?" delta feature'ı yok. Bu feature, tekrarlı hastaların davranış değişikliğini yakalıyor.

### 4.2 Eklenecek Kod

`create_patient_history_aggregations` fonksiyonunun sonuna ekle:

```python
def create_patient_deviation_features(df):
    """
    Hasta bazlı sapma feature'ları.
    Raporda lead_vs_patient_avg r=0.118 ile GBM importance #4.
    """
    
    # Hastanın bu randevusunun kendi ortalamasından sapması
    # patient_avg_lead_time zaten shift(1).expanding().mean() ile hesaplanmış
    df['lead_vs_patient_avg'] = df['lead_time_hours'] - df['patient_avg_lead_time']
    
    # Hastanın randevu sıklığı artıyor mu azalıyor mu?
    # (Sadece 2+ randevusu olan hastalar için anlamlı)
    group = df.groupby('patient_id')
    df['patient_appt_trend'] = group['lead_time_hours'].transform(
        lambda x: x.shift(1).expanding().std()
    ).fillna(0)
    
    # Bayesian smoothed prior no-show rate (k=3)
    # Raporda r=0.041 — zayıf ama stabil
    df['prior_ns_smooth'] = (
        (df['prior_noshow_count'] + 3 * df['prior_noshow_rate'].mean()) / 
        (df['prior_appt_count'] + 3)
    ) if 'prior_noshow_count' in df.columns else 0
    
    print(f"  Patient deviation features eklendi.")
    return df
```

### 4.3 Dikkat: prior_noshow_count Kontrolü

Senin repodaki veri setinde `prior_noshow_count` ve `prior_noshow_rate` var mı kontrol et. Eğer yoksa (sadece `prior_appt_count` varsa), Bayesian smoothing kısmını atla.

---

## 5. GÖREV 4: STAGE 3 ORKESTRASYON — HEPSİNİ BİRLEŞTİR

### 5.1 Çalıştırma Sırası

Mevcut Stage 3 pipeline'ına yeni fonksiyonları şu sırayla entegre et:

```python
# Stage 3 — Güncellenmiş FE Pipeline
# ====================================

# 1. Mevcut fonksiyonlar (DEĞİŞMEYECEK)
train_fe = create_temporal_features(sub_train)
train_fe = create_patient_history_aggregations(train_fe)
train_fe = create_clinic_load_aggregations(train_fe)
train_fe = create_advanced_interactions(train_fe)
# ... (val ve test için de aynısı)

# 2. YENİ: Patient deviation features
train_fe = create_patient_deviation_features(train_fe)
val_fe = create_patient_deviation_features(val_fe)
test_fe = create_patient_deviation_features(test_fe)

# 3. YENİ: Composite risk score
train_fe = create_composite_risk_score(train_fe)
val_fe = create_composite_risk_score(val_fe)
test_fe = create_composite_risk_score(test_fe)

# 4. Mevcut TE'ler (DEĞİŞMEYECEK)
train_fe = apply_hierarchical_clinic_encoding(sub_train_raw, train_fe)
train_fe = apply_multi_level_target_encoding(sub_train_raw, train_fe)
# ... (val ve test için)

# 5. YENİ: Compound TE'ler (EN SON — çünkü train label gerekiyor)
train_fe, val_fe, test_fe = create_compound_target_encodings(
    train_fe, val_fe, test_fe, target_col='label_noshow', n_splits=5
)

# 6. Kaydet
train_fe.to_parquet(STAGE3_OUT / "sub_train_fe_v2.parquet", index=False)
val_fe.to_parquet(STAGE3_OUT / "sub_val_fe_v2.parquet", index=False)
test_fe.to_parquet(STAGE3_OUT / "test_fe_v2.parquet", index=False)
```

### 5.2 Sıralama Kritik

- `create_patient_deviation_features` → `create_patient_history_aggregations`'dan SONRA çalışmalı (çünkü `patient_avg_lead_time`'a bağımlı)
- `create_composite_risk_score` → Herhangi bir sırada çalışabilir (sadece raw feature'lara bağımlı)
- `create_compound_target_encodings` → EN SON çalışmalı (train/val/test'i birlikte alıyor ve K-Fold TE uyguluyor)

---

## 6. GÖREV 5: STAGE 4'Ü YENİDEN ÇALIŞTIR

### 6.1 Beklenen Feature Sayısı

| Kaynak | Mevcut | Eklenen | Yeni Toplam |
|---|---|---|---|
| Mevcut Stage 3 çıktısı | ~33 kolon (27 feature + 6 meta) | — | — |
| Compound TE'ler | — | +5 | 32 feature |
| Composite risk score | — | +1 | 33 feature |
| Patient deviation | — | +2-3 | 35-36 feature |
| **TOPLAM** | 27 feature | +8-9 | **35-36 feature** |

### 6.2 IV/VIF Filtreleme

```python
from scripts.utils.statistical_tests import calculate_iv_woe, drop_high_correlation

# Yeni feature listesi
new_features = [c for c in train_fe_v2.columns if c not in meta_cols]

# IV hesapla
iv_df, strong_features = calculate_iv_woe(train_fe_v2, 'label_noshow', new_features)
print(iv_df.head(20))

# Yüksek korelasyonlu feature'ları çıkar
train_filtered, corr_report, dropped = drop_high_correlation(
    train_fe_v2[strong_features + ['label_noshow']], threshold=0.85
)

# VIF kontrolü (opsiyonel — IV zaten çoğunu eleyecek)
print(f"Final feature sayısı: {len(strong_features) - len(dropped)}")
```

### 6.3 Beklentiler

- Compound TE'lerin IV değerleri **Strong (0.3-0.5)** kategorisinde çıkmalı — bunlar kesinlikle kalacak
- `risk_score` IV ~ Medium-Strong (0.1-0.3) bekleniyor
- `lead_vs_patient_avg` IV ~ Weak-Medium (0.02-0.1) bekleniyor
- `patient_appt_trend` IV düşük çıkabilir — çıkarsa at, sorun yok
- Bazı eski feature'lar yeni compound TE'lerle yüksek korelasyon gösterebilir → `drop_high_correlation` bunları temizleyecek
- **Hedef: 30-35 arası filtrelenmiş feature**

---

## 7. KRİTİK UYARILAR VE EDGE CASE'LER

### 7.1 Cold-Start Klinikleri (7 adet)

Test setinde train'de hiç görünmeyen 7 klinik var (%7 randevu). Compound TE'lerde bu klinikler sorun yaratmaz çünkü TE'ler `appointment_type × sms × lead × dist` üzerinden hesaplanıyor — klinik ID kullanmıyor. Ama `hier_score` (senin mevcut hierarchical TE) zaten specialty fallback yapıyor, bu yeterli.

### 7.2 Psychiatry Branşı (Test'te yeni)

468 randevu Psychiatry branşından — train'de hiç yok. Compound TE'lerde Psychiatry "doğrudan" etkilenmez (branş TE grubunda değil). Ama `te_type_channel` gibi 2-way TE'lerde Psychiatry hastaları `appointment_type × booking_channel` üzerinden encode edilecek — bu çalışır.

### 7.3 1048 Yeni Hasta

Test'te train'de hiç görünmeyen 1048 hasta var. `create_patient_deviation_features` bu hastalar için `patient_avg_lead_time = 0` (fillna(0) sayesinde) ve dolayısıyla `lead_vs_patient_avg = lead_time_hours - 0 = lead_time_hours` olacak. Bu makul bir fallback.

### 7.4 Compound TE'lerde NaN Riski

Eğer test'te train'de hiç görülmemiş bir `type × sms × lead × dist` kombinasyonu varsa, TE değeri NaN olacak. `global_mean` ile fillna yapılıyor ama kaç tane olduğunu kontrol et:

```python
# Bu sayı düşük olmalı (< %5)
missing_pct = test_fe['te_type_sms_lead_dist'].isna().mean() * 100
print(f"Test'te eksik compound TE: %{missing_pct:.1f}")
```

Eğer %5'ten yüksekse, 4-way yerine 3-way TE'yi (`te_type_sms_lead3`) tercih et — daha az unique level = daha az missing.

### 7.5 appointment_datetime Kontrolü

`create_composite_risk_score` içinde `flag_is_late` hesaplamak için `appointment_datetime` gerekiyor. Senin Stage 3 pipeline'ında datetime'ı meta_cols'a atıp drop etmeden ÖNCE risk score'u hesapla. Sıralama kritik:
1. Risk score hesapla (datetime'a ihtiyaç var)
2. Compound TE hesapla
3. Meta kolonları ve datetime'ı drop et
4. Stage 4'e gönder

---

## 8. ZAMANLAMA VE ÖNCELİK SIRASI

Eğer zamanın kısıtlıysa, öncelik sırası:

| Öncelik | Görev | Beklenen Etki | Süre | Zorluk |
|---|---|---|---|---|
| **P0** | Compound TE (Görev 1) | +0.0003 ile +0.0008 | 2-3 saat | Orta |
| **P1** | Composite Risk Score (Görev 2) | +0.0001 ile +0.0003 | 30 dk | Kolay |
| **P2** | Patient Deviation (Görev 3) | +0.0001 ile +0.0002 | 30 dk | Kolay |
| **P3** | Stage 4 Yeniden Çalıştır (Görev 5) | Temizlik | 30 dk | Kolay |

**Minimum viable:** Sadece P0 + P3 yap. Compound TE'ler tek başına en büyük sıçramayı yapacak.

**Eğer zaman varsa:** P0 + P1 + P2 + P3 hepsini yap. Toplam ~4 saat.

---

## 9. ARKADAŞINLA (Submission A) KOORDİNASYON

### 9.1 Senin Çıktıların

Submission A hattına şunları teslim edeceksin:

```
processed_data/stage4/train_v2.parquet      ← Yeni feature'larla filtrelenmiş train
processed_data/stage4/test_v2.parquet       ← Yeni feature'larla filtrelenmiş test  
processed_data/stage4/final_feature_list_v2.json  ← Feature isimleri
```

### 9.2 Arkadaşının Yapacağı

O, bu yeni parquet'leri alıp Stage 5-6'yı çalıştıracak:
- Expanding Window CV ile Optuna tuning (LightGBM + CatBoost + XGBoost)
- Multi-seed eğitim (7 seed)
- Rank Averaging Ensemble
- Final submission

### 9.3 Paralel Çalışma

- **Submission A:** Mevcut 27 feature + Ensemble (arkadaşın bunu Stage 5-6'dan çıkaracak)
- **Submission B:** Senin yeni 30-35 feature + Ensemble (arkadaşın Stage 5-6'yı yeni feature'larla da çalıştıracak)
- İki submission'dan yüksek olanı final submission olacak

---

## 10. KONTROL LİSTESİ — KODU MERGE ETMEDEN ÖNCE

```
□ feature_engineering.py'ye 3 yeni fonksiyon eklendi
□ create_compound_target_encodings leakage testi geçti (r < 0.50)
□ create_composite_risk_score monoton no-show artışı gösteriyor
□ lead_vs_patient_avg NaN içermiyor
□ Cold-start klinikleri için TE değerleri global_mean
□ Stage 4 IV/VIF filtrelemesi yapıldı
□ Final feature sayısı 30-35 arasında
□ Yeni parquet dosyaları stage4/ altına kaydedildi
□ final_feature_list_v2.json oluşturuldu
□ Submission A hattına dosyalar teslim edildi
```

---

## APPENDIX A: TAM FEATURE LİSTESİ (BEKLENEN)

### Mevcut 27 Feature (Senin Stage 4 Çıktısı)
```
lead_time_hours, lead_time_per_age, lead_time_per_distance,
sms_sent, sms_lead_hours, sms_policy_prob,
distance_bucket, wait_mins_est, clinic_load_ratio,
has_phone, clinic_day_appt_count,
hier_score (hierarchical clinic TE),
hour_sin, hour_cos, dow_sin, dow_cos, is_weekend,
demo_proxy_rate,
patient_avg_lead_time, patient_max_lead_time, patient_total_sms_received, patient_appt_count,
distance_log, lead_time_log, dist_ses_interaction,
clinic_load_avg_7d, clinic_load_max_7d,
+ multi-level TE'ler (te_specialty_hour, combo_te_area_id_appointment_type, vs.)
```

### Yeni Eklenecek Feature'lar (+8-9)
```
te_type_sms_lead_dist    (4-way compound TE, r~0.349)
te_type_sms_lead4        (3-way compound TE, r~0.320)
te_type_sms_lead3        (3-way compound TE, r~0.314)
te_sms_lead_dist         (3-way compound TE, r~0.279)
te_type_channel          (2-way compound TE)
risk_score               (12-flag composite, r~0.283)
lead_vs_patient_avg      (hasta sapma, r~0.118)
patient_appt_trend       (hasta varyans)
prior_ns_smooth          (Bayesian smoothed, r~0.041)
```

### Stage 4 Sonrası Beklenen (Filtrelenmiş)
IV testinden geçemeyen 2-3 feature düşecek → **30-33 feature**

---

## APPENDIX B: WORST CASE / BEST CASE ANALİZİ

| Senaryo | Feature Sayısı | Beklenen LB | Açıklama |
|---|---|---|---|
| Worst case | 27 (mevcut) | 0.5150774 | Yeni feature'lar IV testinden geçemez |
| Conservative | 30 | 0.5152-0.5153 | Sadece risk_score + 1-2 TE geçer |
| Expected | 33 | 0.5154-0.5156 | Compound TE'ler + risk score çalışır |
| Best case | 35 | 0.5157-0.5160 | Tüm feature'lar çalışır + ensemble iyi birleşir |

**Not:** Bu tahminler rapordaki korelasyon değerlerine ve V4→V5 geçişindeki +0.0004 artışa dayanıyor. Garanti değil ama mantıksal olarak tutarlı.

---

*Rapor sonu. Sorular için arkadaşınla iletişime geç.*
*SarData | Mart 2026*
