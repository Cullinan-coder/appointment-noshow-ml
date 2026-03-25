# Data League Projesi Dosya Kullanım Durumu Haritası

Aşağıdaki tablo, proje dizinindeki (`Data League`) tüm ana klasör ve dosyaların güncel **Modüler Pipeline (`data_league_26`)** mimarisindeki durumlarını (aktif kullanılıp kullanılmadığını) hiçbir şey silinmeden sadece raporlama amacıyla özetlemektedir.

## 📁 Ana Dizin: `Data League/`

| Dosya / Klasör Adı | Tip | Kullanım Durumu | Açıklama |
| :--- | :--- | :--- | :--- |
| `data_league_26/` | Klasör | 🟢 **AKTİF (KULLANILIYOR)** | Projenin güncel, modüler ve çalışan asıl üretim (production) pipeline'ı. Tüm yenilikçi kodlar (scripts) buradadır. |
| `DATA_LEAGUE_Technical_Report.md` | Dosya | 🟢 **AKTİF (KULLANILIYOR)** | Projenin genel mimarisini ve notebook versiyonlarını anlatan teknik dokümantasyon. |
| `SUBMISSION_B_VSCODE_PLAN_FINAL.md` | Dosya | 🟢 **AKTİF (KULLANILIYOR)** | İleriye dönük geliştirme planlarını barındıran eylem planı (Claude ile Vibe Coding dokümanı). |
| `.venv/` | Klasör | 🟢 **AKTİF (KULLANILIYOR)** | Projenin aktif Python sanal ortamı (bağımlılıkları içerir). |
| `datathon_rapor.pdf` | Dosya | 🟡 **PASİF (DOKÜMANTASYON)** | Eskiden yazılmış genel pdf datathon raporu. Kod işleyişinde yeri yok ancak referans olarak duruyor. |
| `notebooks/` | Klasör | 🔴 **KULLANILMIYOR (ARŞİV)** | Monolitik eski Kaggle scriptleri (V1-V5). Projenin eski versiyonları, artık modüler yapıya (scripts dizinine) geçildiği için aktif kodda (pipeline.txt içinde) yeri yok. Sadece arşivsel amaçlı. |
| `venv_yeni/` | Klasör | 🔴 **KULLANILMIYOR (YEDEK)** | Eski veya alternatif olarak açılmış ikinci bir Python sanal ortamı. Proje `.venv` üzerinden yürüyorsa burası kullanılmıyor ve gereksiz depolama kullanıyor olabilir. |
| `reports/` | Klasör | 🟢 **AKTİF (ÇIKTI)** | Model değerlendirme metriklerinin ve grafik raporlarının kaydedildiği çıktı klasörü. |
| `submissions/` | Klasör | 🟢 **AKTİF (ÇIKTI)** | Kaggle'a yüklenecek olan nihai `submission.csv` dosyalarının kaydedildiği yer. |

---

## 📁 Modüler Pipeline Dizini (İçerisi): `data_league_26/`

| Dosya / Klasör Adı | Tip | Kullanım Durumu | Açıklama |
| :--- | :--- | :--- | :--- |
| `scripts/` | Klasör | 🟢 **AKTİF (KULLANILIYOR)** | Tüm pre-processing, feature engineering ve model training kodlarının (`data_loader.py` vb.) bulunduğu ana kalptir. |
| `raw_data/` | Klasör | 🟢 **AKTİF (KULLANILIYOR)** | İşlenmemiş ham csv verilerinin tutulduğu veri giriş noktası. |
| `processed_data/` | Klasör | 🟢 **AKTİF (KULLANILIYOR)** | Özellik mühendisliği ve testler (Stage 3 ve 4) sonrası daraltılmış ara verilerin (`.parquet` formatında) tutulduğu klasör. |
| `models/` | Klasör | 🟢 **AKTİF (KULLANILIYOR)** | Eğitilmiş model parametrelerinin ve dosyalarının (pickle veya json) kaydedildiği yer. |
| `logs/` | Klasör | 🟢 **AKTİF (KULLANILIYOR)** | Eğitim süreçlerindeki metriklerin ve çalışma kayıtlarının loglandığı sistem klasörü. |
| `pipeline.txt` | Dosya | 🟢 **AKTİF (KULLANILIYOR)** | Modüler sistemin çalışma sırasını ve stage (Aşama 1-6) yapılarını anlatan mimari kılavuz dosyası. |
| `.gitignore` & `requirements.txt` | Dosya | 🟢 **AKTİF (KULLANILIYOR)** | Git yapılandırması ve proje Python paket gereksinimleri (dependencies) listesi. |
| `catboost_info/` | Klasör | 🟡 **OTOMATİK OLUŞTURULAN** | CatBoost modeli çalıştığında otomatik oluşan log klasörü. Kodun çekirdek bir parçası değil, modelin yan ürünü. |
| `notebooks/` | Klasör | 🔴 **KULLANILMIYOR (MÜKERRER/ARŞİV)** | Ana dizindeki `notebooks/` gibi analiz maksatlı oluşturulmuş. Ancak nihai kodlar `scripts/` altında çalıştığı için bu klasör pasiftir. |
| `SUBMISSION_B_VSCODE_PLAN_FINAL.md` | Dosya | 🔴 **KULLANILMIYOR (MÜKERRER)** | Ana dizinde de bulunan aynı planlama dosyasının modüler klasör içine kopyalanmış (tekrarlayan) hali. Biri gereksizdir. |
| `.venv/` | Klasör | 🔴 **KULLANILMIYOR (MÜKERRER)** | Ana dizinde bir `.venv` yatarken modüler klasör içine tekrar oluşturulmuş gereksiz bir bağımlılık (sanal ortam) dizini. (İç içe venv yapısı genellikle kullanılmaz ve hataya zemin hazırlar). |

---

### **Genel Özet:**
1. Projenin ana yürütme organı tamamen **`data_league_26/scripts/`** dizinine geçmiş durumdadır. Testler ve çalıştırmalar buradan yapılmaktadır.
2. Ana klasördeki dizinlerde bulunan (`notebooks/`) ile alt klasörlerdeki (`data_league_26/notebooks/`) jupyter dosyaları tarihsel referans olarak tutulabilir fakat aktif işlem sürecinde kullanılmıyorlar.
3. Çok fazla sanal ortam klasörü (`venv_yeni`, ana `.venv`, `data_league_26/.venv`) mevcut. Bunlardan sadece biri aktif kullanılıyor, diğerleri fazlalık yaratıyor. Aynı şekilde strateji planlama metinleri de mükerrer (duplicate) durumda.
