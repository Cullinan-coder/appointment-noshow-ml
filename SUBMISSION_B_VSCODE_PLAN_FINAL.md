# SUBMISSION B — SENİN İÇİN ADIM ADIM UYGULAMA PLANI
## VS Code + Claude ile Vibe Coding | DATA LEAGUE'26
### Bu dokümanı yanına aç, sırasıyla takip et, hiçbir adımı atlama.

---

# ÖN HAZIRLIK (Kodlamaya başlamadan önce 10 dakika)

## H1. VS Code'u Aç, Terminali Hazırla

```
1. VS Code'u aç
2. File → Open Folder → data_league_26 klasörünü seç
3. Terminal → New Terminal (Ctrl+`)
4. venv aktifle:
   Windows: .venv\Scripts\activate
   Mac/Linux: source .venv/bin/activate
5. pip install scikit-learn lightgbm catboost xgboost optuna pandas numpy pyarrow scipy --break-system-packages -q
```

## H2. Mevcut Dosyaların Varlığını Kontrol Et

Terminalde şunu çalıştır:
```bash
python -c "
from scripts.config import *
import os
files = {
    'Stage1 Train': STAGE1_OUT / 'train_base.parquet',
    'Stage1 Val': STAGE1_OUT / 'val_base.parquet',
    'Stage1 Test': STAGE1_OUT / 'test_base.parquet',
    'Stage4 Train27': STAGE4_OUT / 'train_27.parquet',
}
for name, path in files.items():
    status = 'OK' if os.path.exists(path) else 'EKSIK'
    print(f'{status}: {name} -> {path}')
"
```

**Eğer Stage1 dosyaları EKSIK ise:** Önce `01_eda_and_profiling.ipynb` notebook'unu baştan sona çalıştır (Stage 1-2 çıktılarını üretir).

**Eğer Stage4 train_27 EKSIK ise:** Önce `02_feature_importance.ipynb` notebook'unu baştan sona çalıştır (tüm Stage 3-4 çıktılarını üretir).

**Her ikisi de OK ise:** Direkt aşağıdaki adımlara geç.

## H3. Claude'u Hazırla

Claude Code CLI kullanıyorsan:
```bash
cd ~/Desktop/data_league_26/data_league_26  # veya senin repo path'in
claude
```

Claude.ai web kullanıyorsan: Tarayıcıda claude.ai'yi aç, VS Code'un yanına koy.

---

# ADIM 1: FEATURE_ENGINEERING.PY'YE YENİ FONKSİYONLAR EKLE
## Tahmini süre: 30-45 dakika

### Claude'a gönderilecek prompt:

```
])"Ben DATA LEAGUE'26 yarışmasında çalışıyorum. Hastane randevu no-show tahmin projesi.
Mevcut repom var, yapısı şöyle:

data_league_26/
├── scripts/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py  ← BUNA EKLE
│   ├── model_trainer.py
│   ├── engine.py
│   └── utils/ (metrics.py, validation.py, statistical_tests.py, plotting.py)
├── notebooks/
│   ├── 01_eda_and_profiling.ipynb (Stage 1-2, tamamlanmış)
│   ├── 02_feature_importance.ipynb (Stage 3-4, tamamlanmış, 167→27 feature)
│   └── 03_calibration_analysis.ipynb (Stage 5, Optuna tamamlanmış)
├── processed_data/stage1/ (train_base.parquet, val_base.parquet, test_base.parquet)
├── processed_data/stage4/ (train_27.parquet - mevcut en iyi 27 feature seti)

Mevcut feature_engineering.py şu fonksiyonları içeriyor:
- create_temporal_features (hour/dow sin/cos)
- apply_hierarchical_clinic_encoding (clinic→specialty→area fallback TE)
- create_patient_history_aggregations (expanding window, shift(1) ile leakage-free)
- create_clinic_load_aggregations (7-day rolling)
- apply_patient_demographic_proxy (age_bucket × area × ses)
- create_advanced_interactions (lead/age, lead/dist, dist×ses, log transforms)
- apply_multi_level_target_encoding (2-way pair TE'ler: spec×dow, area×dow, spec×hour, channel×type, sex×spec)
- create_deep_aggregations (clinic/patient level STD, MAX, nunique)
- generate_bulk_features (count encoding)
- expand_to_150_plus (brute-force 2-way combo TE + stat aggregations)

Veri yapısı — kolon isimleri:
appointments: appointment_id, patient_id, clinic_id, specialty, appointment_datetime, booking_datetime,
  lead_time_hours, appointment_dow, appointment_hour, is_weekend, booking_channel, appointment_type,
  distance_km, distance_bucket, sms_sent, sms_lead_hours, clinic_day_appt_count, clinic_load_ratio,
  wait_mins_est, label_noshow
patients: patient_id, sex, age, ses_score, chronic_count, has_phone, residence_lat, residence_lon,
  prior_appt_count, prior_noshow_count, prior_noshow_rate, area_id
clinics: clinic_id, specialty, clinic_lat, clinic_lon, capacity_daily, base_wait_mins_est,
  open_on_saturday, sms_policy_prob, is_cold_start_clinic

Ekip raporumuzda şu feature'ların güçlü sinyal taşıdığı kanıtlanmış AMA repoda henüz yok:

1. 3-way ve 4-way Compound Target Encoding (K-Fold leakage-free):
   - appointment_type × sms_sent × lead_bucket × distance_bucket → r=0.349 (EN GÜÇLÜ)
   - appointment_type × sms_sent × lead4_bucket → r=0.320
   - appointment_type × sms_sent × lead3_bucket → r=0.314
   - sms_sent × lead_bucket × distance_bucket → r=0.279

2. sms_timing_ratio = sms_lead_hours / (lead_time_hours + 1) → r=0.158

3. Composite Risk Score (12 binary flag'in ağırlıklı toplamı) → r=0.283

4. lead_vs_patient_avg (hastanın kendi ortalamasından sapması) → r=0.118

İstediğim: feature_engineering.py dosyasının EN SONUNA şu 3 yeni fonksiyonu ekle:

FONKSİYON 1: create_compound_target_encodings(train_df, val_df, test_df, target_col='label_noshow', n_splits=5)
- 4 adet compound TE üretecek: te_tsld, te_tsl4, te_tsl3, te_sld
- Train için sklearn KFold ile 5-fold out-of-fold encoding (leakage prevention)
- Val ve Test için tüm train'den hesaplanan mean
- Cold-start: bulunamayan kombinasyonlar için global_mean fallback
- Lead bucket'ları fonksiyon içinde oluştur ve sonra temizle
- lead3_bucket: [-1, 24, 168, inf] → ['short', 'mid', 'long']
- lead4_bucket: [-1, 24, 72, 168, inf] → ['same_day', 'short', 'mid', 'long']
- distance_bucket zaten int, str'ye çevir

FONKSİYON 2: create_report_proven_features(df)
- sms_timing_ratio: sms_sent==1 ise sms_lead_hours/(lead_time_hours+1), değilse -1
- risk_score: 10 binary flag'in ağırlıklı toplamı:
    no_sms*2.1 + is_new*2.2 + lead_long(>=168h)*1.5 + no_phone*1.4 + 
    dist_far(bucket>=3)*1.4 + is_web*0.9 + load_high(>1.0)*1.1 + 
    wait_high(>median)*1.1 + low_ses(<0.3)*0.6 + young(<25)*0.5
  Flag'leri ayrı kolon olarak BIRAKMA, sadece toplam risk_score'u tut.
- lead_vs_patient_avg: lead_time_hours - patient_avg_lead_time (eğer patient_avg_lead_time varsa)

FONKSİYON 3: create_bayesian_smoothed_prior(df, k=3)
- prior_ns_smooth = (prior_noshow_count + k * global_prior_rate) / (prior_appt_count + k)
- Eğer prior_noshow_count yoksa skip et

Her fonksiyona detaylı docstring yaz. Mevcut kod stiline uy (fonksiyonlar standalone, df.copy() kullanma, inplace çalış).
Sadece feature_engineering.py'nin SONUNA eklenecek kodu ver, mevcut koda dokunma.
```

### Claude'un cevabını aldıktan sonra:

1. VS Code'da `scripts/feature_engineering.py` dosyasını aç
2. Dosyanın EN SONUNA Claude'un verdiği kodu yapıştır
3. Kaydet (Ctrl+S)
4. Terminalde syntax kontrolü yap:
```bash
python -c "import scripts.feature_engineering as fe; print('OK — Yeni fonksiyonlar:', [f for f in dir(fe) if 'compound' in f or 'report' in f or 'bayesian' in f
```
"OK" yazarsa devam et. Hata alırsan hatayı Claude'a yapıştır.

---

# ADIM 2: YENİ NOTEBOOK OLUŞTUR VE FE PIPELINE'I ÇALIŞTIR
## Tahmini süre: 1-2 saat (veri işleme dahil)

### Claude'a gönderilecek prompt:

```
feature_engineering.py'ye 3 yeni fonksiyon eklendi (compound TE, report proven features, bayesian smoothed prior).

Şimdi notebooks/05_submission_b.ipynb adında YENİ bir Jupyter notebook oluştur.
Bu notebook Stage 1 çıktılarını okuyup tüm FE pipeline'ını (mevcut + yeni) çalıştıracak ve 
yeni Stage 4 çıktısı üretecek.

Notebook şu adımları içermeli:

CELL 1: Import ve Setup
- sys.path, importlib.reload, config, data_loader, feature_engineering, statistical_tests import
- Stage path'lerini import et

CELL 2: Stage 1 Çıktılarını Yükle
- sub_train = pd.read_parquet(STAGE1_OUT / "train_base.parquet")
- sub_val = pd.read_parquet(STAGE1_OUT / "val_base.parquet")
- test_fe = pd.read_parquet(STAGE1_OUT / "test_base.parquet")
- Shape'leri yazdır

CELL 3: Mevcut FE Adımları (02_feature_importance.ipynb Cell 6-18 ile AYNI)
Sırasıyla:
- create_temporal_features (3 df için)
- create_patient_history_aggregations (3 df için)
- create_clinic_load_aggregations (3 df için)
- apply_hierarchical_clinic_encoding (sub_train referans, val ve test'e uygula, sub_train'e manual)
- apply_patient_demographic_proxy (sub_train referans, val ve test'e)
- create_advanced_interactions (3 df için)
- apply_multi_level_target_encoding (sub_train referans, val ve test'e, sub_train'e kendi)
- create_deep_aggregations (3 df için)
- generate_bulk_features (3 df için)
- expand_to_150_plus (sub_train referans, 3 df'e uygula)
Shape'leri yazdır: ~167 feature bekleniyor

CELL 4: YENİ — Report Proven Features (Compound TE'DEN ÖNCE çalışmalı)
- 3 df'e create_report_proven_features uygula
- 3 df'e create_bayesian_smoothed_prior uygula
Shape yazdır

CELL 5: YENİ — Compound Target Encoding (EN SON — K-Fold gerektirir)
- sub_train, sub_val, test_fe = feature_engineering.create_compound_target_encodings(sub_train, sub_val, test_fe)
- Kontrol: sub_train['te_tsld'].describe() yazdır
- Kontrol: sub_train[['te_tsld', 'label_noshow']].corr() yazdır — r~0.30-0.35 bekleniyor
- Kontrol: test_fe['te_tsld'].isna().sum() yazdır — 0 olmalı

CELL 6: Stage 3 Kaydet
- 3 df'i processed_data/stage3/ altına kaydet:
  sub_train → stage3/sub_train_fe_v2.parquet
  sub_val → stage3/sub_val_fe_v2.parquet
  test_fe → stage3/test_fe_v2.parquet
- Feature sayısını yazdır

CELL 7: Stage 4 — İstatistiksel Filtreleme
Mevcut 02_feature_importance.ipynb Cell 25-38 ile AYNI mantık ama yeni veri üzerinde:
1. Zero variance filter (statistical_tests.drop_zero_variance)
2. Correlation filter threshold=0.90 (statistical_tests.drop_high_correlation)
3. IV filter (statistical_tests.calculate_iv_woe) — IV < 0.02 olanları at
4. Leakage kolonları manual çıkar: demo_proxy_rate, lead_time_log (bunlar eski leakage)
5. Multicollinearity threshold=0.85 (statistical_tests.remove_collinear_features)
6. Univariate AUC filter threshold=0.515 (metrics.evaluate_univariate_auc)
Her adımdan sonra kalan feature sayısını yazdır

CELL 8: Final Çıktıları Kaydet
- meta_cols = ['appointment_id', 'patient_id', 'clinic_id', 'label_noshow', 'appointment_datetime', 'booking_datetime']
- Final feature listesini stage4/final_feature_list_v2.json olarak kaydet
- train_v2.parquet, val_v2.parquet, test_v2.parquet olarak kaydet
- "Mevlüt'e teslim için hazır" yazdır

CELL 9: Doğrulama
- Yeni feature sayısı vs eski 27 karşılaştır
- Yeni compound TE'lerin IV değerlerini yazdır (Strong kategorisinde olmalı)
- risk_score'un IV değerini yazdır
- Spearman korelasyon: yeni feature'lar vs label_noshow

ÖNEMLİ NOTLAR:
- sub_train'de label_noshow VAR, test_fe'de YOK
- apply_hierarchical_clinic_encoding 2 parametre alır (train_ref, target_df)
- expand_to_150_plus da 2 parametre alır (train_ref, target_df)
- create_compound_target_encodings 3 parametre alır (train, val, test) ve 3 df döndürür
- create_report_proven_features tek df alır
- sms_lead_hours'da null olabilir, -1 ile fill edilmiş olmalı (Stage 1'de yapılıyor)
- CatBoost kolonları category/object tipinde olabilir, filtrelerden önce numeric kontrolü yap
```

### Claude'un cevabını aldıktan sonra:

1. VS Code'da `notebooks/05_submission_b.ipynb` dosyasını oluştur
2. Claude'un verdiği hücreleri notebook'a yapıştır
3. **HER HÜCREYİ TEK TEK ÇALIŞTIR** (hepsini birden değil!)
4. Her hücrenin çıktısını kontrol et

### Beklenen checkpoint'ler:

| Cell | Beklenen Çıktı |
|------|----------------|
| Cell 2 | Train: ~179080 satır, Val: ~20920, Test: ~80000 |
| Cell 3 | Shape: ~167 feature per df |
| Cell 4 | +3-4 yeni feature (risk_score, sms_timing_ratio, lead_vs_patient_avg, prior_ns_smooth) |
| Cell 5 | +4 compound TE. te_tsld korelasyonu ~0.30-0.35. NaN=0 |
| Cell 6 | ~171-175 feature kaydedildi |
| Cell 7 | 175 → ~35-40 (zero var) → ~30-35 (corr) → ~28-33 (IV) → ~27-32 (multicollinearity) → ~25-32 (AUC) |
| Cell 8 | train_v2.parquet, val_v2.parquet, test_v2.parquet kaydedildi |
| Cell 9 | Compound TE'ler IV > 0.30 (Strong), risk_score IV > 0.10 (Medium) |

### Hata alırsan:

**"KeyError: 'patient_avg_lead_time'":** Cell 3'te create_patient_history_aggregations çalışmamış. Cell 3'ü kontrol et.

**"KeyError: 'sms_sent'":** Kolon adı farklı olabilir. `print(sub_train.columns.tolist())` ile kontrol et.

**"TE korelasyonu 0'a çok yakın":** K-Fold düzgün çalışmamış. Claude'a hatayı göster.

**"TE korelasyonu > 0.50":** Leakage var. K-Fold yerine direkt train mean kullanılmış olabilir. Claude'a: "create_compound_target_encodings fonksiyonunda KFold düzgün çalışmıyor, train'in kendi label'ını görüyor olabilir. Kontrol et."

---

# ADIM 3: SONUÇLARI DOĞRULA VE MEVLÜT'E TESLİM ET
## Tahmini süre: 15 dakika

### Claude'a gönderilecek prompt:

```
05_submission_b.ipynb tamamlandı. Son bir doğrulama notebook'u istiyorum.
notebooks/05_submission_b.ipynb'in EN SONUNA şu hücreleri ekle:

CELL 10: Eski vs Yeni Feature Seti Karşılaştırması
- Eski: stage4/train_27.parquet → feature listesi ve sayısı
- Yeni: stage4/train_v2.parquet → feature listesi ve sayısı
- Sadece yeni eklenen feature'ları listele
- Sadece çıkarılan feature'ları listele
- Her iki setteki ortak feature'ları listele

CELL 11: Quick Model Benchmark (Opsiyonel ama Önerilen)
- Eski 27 feature ile basit LightGBM (5-fold Stratified CV, default params)
- Yeni feature seti ile aynı LightGBM
- İki PR-AUC skorunu karşılaştır
- Eğer yeni >= eski ise "BAŞARILI — Feature iyileştirmesi çalıştı" yazdır
- Eğer yeni < eski ise "DİKKAT — Yeni feature'lar zarar vermiş olabilir, kontrol et" yazdır
```

### Claude'un cevabını aldıktan sonra:

1. Cell 10-11'i çalıştır
2. Sonuçları not al

### Karar Matrisi:

| Durum | Aksiyon |
|-------|---------|
| Yeni PR-AUC > Eski PR-AUC | Teslim et, Mevlüt ensemble'a alsın |
| Yeni PR-AUC = Eski PR-AUC (±0.001) | Yine teslim et — ensemble diversity artacak |
| Yeni PR-AUC < Eski PR-AUC - 0.003 | Compound TE'leri tek tek çıkarıp hangisinin zarar verdiğini bul |

### Mevlüt'e Teslim:

Şu dosyaları Mevlüt'e ver:
```
processed_data/stage4/train_v2.parquet
processed_data/stage4/val_v2.parquet  
processed_data/stage4/test_v2.parquet
processed_data/stage4/final_feature_list_v2.json (varsa)
```

Mevlüt bunları alıp Submission A pipeline'ındaki (Optuna + Multi-seed + Rank Averaging) aynı adımları bu yeni feature setiyle tekrar çalıştıracak → submission_b.csv üretecek.

---

# ADIM 4 (BONUS): EĞer ZAMAN VARSA — EK OPTİMİZASYONLAR

### 4A: Compound TE Varyasyonları

```
Claude'a: "Mevcut 4 compound TE'ye ek olarak şu 2-way TE'leri de 
K-Fold leakage-free olarak ekle:
- appointment_type × booking_channel
- sms_sent × distance_bucket
- appointment_type × has_phone
Bunları da create_compound_target_encodings fonksiyonuna ekle."
```

### 4B: Interaction Features

```
Claude'a: "Raporda kanıtlanmış ama repoda eksik interaction feature'ları ekle:
- lead_x_dist = lead_time_hours × distance_km (r=0.209)
- lead_x_load = lead_time_hours × clinic_load_ratio (r=0.190)
- sms_x_new = (sms_sent==0) × (appointment_type=='new') (r=0.175)
- new_x_dist_far = (appointment_type=='new') × (distance_bucket>=3) (r=0.203)
Bu 4 feature'ı create_report_proven_features fonksiyonuna ekle."
```

---

# ZAMAN ÇİZELGESİ ÖZET

| Saat | Ne Yapıyorsun | Çıktı |
|------|---------------|-------|
| 0:00-0:10 | Ön hazırlık (H1-H3) | venv aktif, dosyalar kontrol |
| 0:10-0:40 | ADIM 1: FE fonksiyonları | feature_engineering.py güncellendi |
| 0:40-2:30 | ADIM 2: Notebook çalıştır | train_v2.parquet üretildi |
| 2:30-2:45 | ADIM 3: Doğrulama + teslim | Mevlüt'e dosyalar teslim |
| 2:45-3:30 | ADIM 4 (bonus): Ek optimizasyonlar | Ekstra feature'lar |

**Minimum viable (sadece zorunlu): ~2.5 saat**
**Full plan (bonus dahil): ~3.5 saat**

---

# ACİL DURUM PLANI

Eğer compound TE'ler çalışmıyorsa veya leakage varsa:

1. Compound TE'leri tamamen atla
2. Sadece `create_report_proven_features` (risk_score + sms_timing_ratio + lead_vs_patient_avg) ile devam et
3. Bu 3 feature bile +0.0001-0.0003 artış sağlayabilir
4. Stage 4'ü bu 3 feature ile yeniden çalıştır
5. train_v2.parquet olarak Mevlüt'e teslim et

Bu fallback plan **30 dakikada** tamamlanabilir.
