# DATA LEAGUE '26 — Kapsamlı (Deep Dive) Teknik Rapor

Bu doküman, **Data League '26** yarışması için hazırlanmış "Hastane Randevusuna Gelmeme (No-Show) Tahmini" projesinin uçtan uca mimarisini, dosya bazlı işlevlerini ve veri bilimi perspektifiyle detaylı matematiksel mantığını raporlar.

---

## 1. Proje Mimarisi ve İkili Yapı

Proje dizini içerisinde geliştirmenin iki paralel hat üzerinden yürütüldüğü tespit edilmiştir:

1.  **Deneysel (Kaggle) Notebook Düzlemi (`notebooks/`):** Hızlı prototipleme ve tek seferlik ("monolitik") kodlama için kullanılan geleneksel jupyter dosyaları. (Örn: `sardata-version-0-3.ipynb`). Tüm pre-processing, feature engineering ve XGBoost/LightGBM/CatBoost ensemble blokları tek dosyada yer alır.
2.  **Modüler Üretim (Production) Düzlemi (`data_league_26/`):** Notebook'lardaki bu yoğun kodların `pipeline.txt` dosyası uyarınca 6 aşamalı (Stage 1-6) modüler, temiz ve sürdürülebilir bir Python yazılım projesi şeklinde refactor edildiği klasör dizini.

Buradan sonraki analiz, projenin en güncel ve stabil versiyonu olan modüler **`data_league_26`** mimarisi baz alınarak aşama aşama (Stage-by-Stage) oluşturulmuştur.

---

## 2. Aşama 1: Veri Entegrasyonu ve Temizliği (STAGE 1)
**İlgili Modül:** `scripts/data_loader.py`

Bu modül, `raw_data/` altındaki csv dosyalarını alıp işlenebilir formlara (Parquet) dönüştürür.
*   **Fonksiyon: `merge_with_lookups(df, patients_df, clinics_df)`**
    *   **İşlem:** Ana randevu DataFrame'ine `patient_id` ve `clinic_id` üzerinden LEFT JOIN operasyonları uygular. Böylece bilgi kaybı engellenir.
*   **Fonksiyon: `handle_lead_time_leakage(df)`**
    *   **İşlem (Veri Sızıntısı Koruması):** Rezervasyon tarihi randevu tarihinden sonraki bir zamanı işaret ediyorsa (mantıken hata), `lead_time_hours` kolonu `0` olarak manipüle edilerek gelecekteki verinin eğitim sırasında modele sızması (target leakage) önlenir.
*   **Fonksiyon: `process_sms_logic(df)`**
    *   **İşlem:** Eğer hastaya SMS gitmemişse (`sms_sent == 0`), `sms_lead_hours` değeri varsayılan olarak `-1`'e atanır ve modelin eksik bilgiyi bir kalıp olarak öğrenmesi için bir sinyal bayrağı (`sms_is_missing = 1`) çekilir.
*   **Fonksiyon: `downcast_memory(df)`**
    *   **İşlem:** Büyük veri bloklarını sistem RAM'inden tasarruf ettirmek (özellikle Kaggle GPU/RAM limitlerine takılmamak ve hızlı okuma yazma sağlamak) amacıyla `float64` veriler `float32`'ye ve `int64`'ler `int32`'ye (downcast) küçültülür.

---

## 3. Aşama 2: Adversarial Validation ve Zaman Serisi Ayrımı (STAGE 2)
**İlgili Referans:** `pipeline.txt` & `scripts/utils/validation.py`

Veri, geleneksel rastgele (Random Split) yöntemiyle bölünmez. `appointment_datetime` (Randevu Tarihi) referans alınarak **Ocak - Eylül (Eğitim Seti)** ve **Ekim (Validasyon Seti)** olarak zamansal (Chronological) bir parçalamaya tabi tutulur. Amaç, yıl içindeki dönemsel kaymaların ve klinik model değişimlerinin ("Distribution Shift") modelin canlı test esnasında patlamasına engel olmaktır.

---

## 4. Aşama 3: İleri Seviye Özellik Mühendisliği (STAGE 3 - Feature Engineering)
**İlgili Modül:** `scripts/feature_engineering.py`

Bu projenin kalbidir. 150'nin üzerinde çok güçlü istatistiksel, zamansal, hiyerarşik özellik (feature) türetilir.

*   **1. Döngüsel Zaman Özellikleri `create_temporal_features`:**
    *   Günün saatleri (hour) ve haftanın günleri (day_of_week) modele sıradan tam sayılar yerine Trignometrik Dönüşüm (`np.sin` ve `np.cos`) uygulanarak verilir. Örneğin; 23:59'dan 00:01'e geçerken değerin aniden 23'ten 0'a düşmemesi, daire şeklinde pürüzsüz akması sağlanır (`hour_sin`, `dow_cos`).
*   **2. Aşamalı Hedef Kodlaması `apply_hierarchical_clinic_encoding`:**
    *   Soğuk Başlangıç (Cold-Start) problemini çözmek için ustaca uygulanmıştır. Bir klinik için ortalama "gelmeme" (no_show) oranı hesaplanır. Eğer veri kümesinde ilgili kliniğe ait yeterli kayıt yoksa (Cold-Start), sistem modelleme yapabilmek için sırasıyla kliniğin Uzmanlık Alanından (`specialty`) beslenir, o da yoksa bulunduğu Bölgenin (`area`) ortalamasını çeker. Hiçbiri yoksa Global Ortalama basılır.
*   **3. Geçmiş Davranış İzleri `create_patient_history_aggregations`:**
    *   Hastanın eski randevuları tarihe göre sıralanır (`expanding().mean()`). Ancak veri sızıntısını engellemek için mevcut randevu her zaman hesaplamadan bir birim geriye KAYDIRILIR `shift(1)`. Yani hastanın ortalama bekleme süresi hesaplanırken ("patient_avg_lead_time") sadece "bugüne kadarki" randevular hesaba katılır.
*   **4. Raporlanmış (Proven) Yapay Özellikler `create_report_proven_features`:**
    *   **En çok göze çarpan analitik modelleme**: Ekip tarafından elle hesaplanmış ağırlıklı **risk_score**. Toplam 10 "kötüye gidişat" bayrağı matematiksel katsayılarla çarpılıp toplanır.
    *   *(Örn: SMS_gitmedi * 2.1 + İlk_Randevu * 2.2 + Çok_Uzun_Bekleme * 1.5 + Tele_Yok * 1.4 + SosyoEkonomikDüşük * 0.6 = Kümülatif Risk Skoru)*. (Bu özellik label kolonuna çok güçlü r=0.283 korelasyon üretmiştir).
    *   **SMS Zamanlama Puanı (`sms_timing_ratio`)**: Gönderilen SMS'in randevu bekleme süresinin yüzde dilimi üzerinden puanlanması mantığı işlenmiştir: `sms_lead_hours / (lead_time_hours + 1)`.
*   **5. Gelişmiş 4'lü K-Fold Hedef Kodlama `create_compound_target_encodings`:**
    *   Algoritmaların kendi başına göremediği derin kombinasyonlar (Örn: Randevu_Tipi x SMS_Durumu x Bekleme_Kümesi x Mesafe_Sınıfı) manuel olarak çarpılır. Her bir kombinasyon için Target Encoding yapılırken `KFold (n_splits=5)` uygulanarak modelin hedef etiketi ezberlemesi engellenmiştir. (Düz bir ortalama değil, Out-Of-Fold -OOF- işlemi).

---

## 5. Aşama 4: İstatistiksel Filtreleme ve Daraltma (STAGE 4)
**İlgili Modül:** `scripts/utils/statistical_tests.py` & Notebook Pipeline

Feature Engineering adımında elde edilen 167+ devasa özellik havuzu doğrudan model eğitimine sokulmaz. Sistemin overfit (ezberleme) yapmaması ve gereksiz kolonların ("curse of dimensionality") silinmesi için ağır bir istatistik test filtortundan geçirilir:
1.  **Sıfır Varyans Giderimi (Drop Zero Variance):** İçinde tekdüze değer olan değişimi olmayan kolonlar çöpe atılır.
2.  **Multicollinearity - VIF (Variance Inflation Factor):** Birbirine %90 üzeri oranda kopyalanabilecek (korele) özelliklerin teki dışlanır. VIF < 10 limiti kullanılır.
3.  **Information Value (IV):** Weight of Evidence (WoE) mantığı kullanılarak IV Skoru 0.02'nin (`<0.02`) altında kalarak ayrıştırıcılığı olmayan güçsüz özellikler elenir.
*(Kalan özellik listesi `processed_data/stage4/final_feature_list.json` içerisine loglanır).*

---

## 6. Aşama 5 ve 6: Model Eğitimi, Optimizasyon ve Topluluk (STAGE 5 & 6)
**İlgili Modül:** `scripts/model_trainer.py`, `scripts/engine.py`

*   **ModelTrainer Sınıfı:** Nesne yönelimli (OOP) olarak yazılmış bir eğitim kapsayıcısına (wrapper) sahiptir. İstenirse `LightGBM`, `XGBoost`, `CatBoost` veya `Random Forest` çalıştırabilir.
*   **Hiperparametre Optimizasyonu (Optuna):** Modeller standart (default) ayarlarıyla kullanılmaz. Yüksek hacimli ağaç yapıları için (learning rate, depth, num_leaves vb.) Optuna isimli grid-search'in ötesindeki istatistiksel keşif altyapısı kurularak PR-AUC (Precision-Recall Area under Curve) metriğini maksimize eden ayarlar 60 ila 80 defa farklı denenerek bulunur.
*   **Topluluk Mimarisi (Rank Averaging Ensemble):** 
    Final tahmini, tek bir modelden çıkmaz. Modellerin farklı özelliklere farklı reaksiyon vermesinden doğan avantaj için `Engine.py` üzerinde *Rank Averaging* uygulanır.
    *   `LightGBM`: Olasılıklara hızlı varyans üzerinden bakar.
    *   `CatBoost`: Kategorik verilerde simetrik ağaçlarla çok başarılıdır.
    *   `XGBoost`: Kayıp/NaN değerlerde sert dallanmalar yapar.
    Bu 3 model 7 x 5 (Seed x Fold = 105 kombinasyon) olarak eğitilir. Çıktılar basit ortalama ile değil, en çok doğru tahmini ağırlıklandıran optimal ağırlık denemesi ile blend edilip (Harmanlanıp) `submission.csv` olarak kaydedilir.

---

## 7. Çarpıcı İş Süreci: Yarı "Vibe Coding" ve A-B Yaklaşımı (SUBMISSION_B PLAN)
**İlgili Belge:** `SUBMISSION_B_VSCODE_PLAN_FINAL.md`

Geniş dokümanlardan saptandığı kadarıyla ekip, klasik yarışma stratejisinin dışına çıkarak Üretken Yapay Zeka'yı geliştirme döngüsüne gömmüş ve "Plan B" adında akıllı bir refactoring metodu belgelemiştir.
Bu dokümanda yer alan hususlar; 
1. `notebook` larda manuel denenip onaylanan başarılı istatistik tespitlerin (`risk_score`, `compound_te`) *Claude AI* komut (prompt) zincirleri ile direkt modüler mimarinin kodlarına (`feature_engineering.py`) entegre edilmesini sağlamaktır. 
2. İş bölüşümleri var: Bu entegrasyon sonrası `.parquet` dosyalarının Mevlüt isminde bir ekip arkadaşına aktarılarak final modellemenin onun makinesinde bitirilmesi tasarlanmıştır. Bu ciddi bir görev paylaşımı (Collaboration) ve MLOps kültürüdür. 

**Sonuç:** Bu sadece bir makine öğrenmesi test modeli değil, aynı zamanda cold-start direncini hesaplayan, istatistiksel elemeleri (WoE / IV) atlaması gereken kurallara uyduran, aşırı mühendislikle donatılmış modüler, rekabetçi (Kaggle stili) bir "Decision-Support" platformudur.

---

## 8. Notebook Ekolojisi ve Jenerasyon Farklılıkları 
Proje içerisindeki `notebooks/` dizininde yer alan 12 adet script/notebook dosyası, projenin monolitik (tek dosya) formdaki evrimini gözler önüne sermektedir. Yapılan incelemelerde fonksiyon isimleri (`build_features_v3`, `build_v4`, `build_v5` vb.) ve kullanılan parametreler üzerinden 4 ana jenerasyon (nesil) tespit edilmiştir:

*   **V1 / V3 Jenerasyonu (`sardata-v1.ipynb`, `kaggle_notebook_v3.py`, `feature_engineering_v3.py`):**
    *   İlk taslakların oluşturulduğu, temel özelliklerin (temporal, age_bucket vb.) ve `apply_hierarchical_clinic_encoding` gibi hiyerarşik yapıların oturtulduğu aşamadır.
*   **V4 Jenerasyonu (`sardata-version-0.ipynb`):**
    *   `build_v4` fonksiyonu etrafında şekillenen, gelişmiş özelliklerin denendiği ara geçiş formudur.
*   **V5 Jenerasyonu (`sardata-version-0-3.ipynb`, `kaggle_v5_top10.py`, `kaggle_v5_top10_1.py`, `kaggle_v6_gpu.py`):**
    *   Modellerde asıl sıçramanın yaşandığı, `build_v5` fonksiyonu ile Target Encoding ve K-Fold işlemlerinin stabil hale getirildiği yapıdır. İşlem yükü nedeniyle `kaggle_v6_gpu.py` dosyasında aynı yapı GPU ortamında çalıştırılmak üzere Kaggle'a özgü formatlanmıştır.
*   **Final Jenerasyonu (`sardata-final.ipynb` ve `sardata-final-v2.ipynb`):**
    *   Modüler mimariye (`data_league_26/`) geçilmeden önceki en olgun, en karmaşık Notebook dosyalarıdır. 180+ özellik aynı anda üretilir.
    *   Bu notebook'lar tek bir dosyada tüm işlemleri (Veri Temizliği -> Feature Engineering -> İstatistiksel Testler -> 3 Model x 5 Seed Optimizasyonu -> Rank Averaging Ensemble) barındırarak doğrudan **submission.csv** üretmektedir. Kaggle platformunda çalışacak şekilde klasör yollarına (`/kaggle/input/competitions/data-league26/`) sahiptir.

*(Not: Dizin içerisinde yer alan `rekursif_algoritmalar.ipynb` dosyasının bu makine öğrenmesi projesiyle ilgisi olmadığı, büyük olasılıkla üniversite/akademik sunumu amacıyla "rekürsiyon ve algoritmik karmaşıklık" konularını görsel ve pratik şekilde anlatan Türkçe bağımsız bir dosya olduğu tespit edilmiştir.)*

---
