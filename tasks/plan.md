# Uygulama Planı: ML Modellerinde Zaman–Bellek–Enerji–Performans Karmaşıklığı

## Genel Bakış
BYM303 projesi, föydeki 1. konu (Machine Learning Modelleri). Kaggle **Credit Card Fraud Detection**
(mlg-ulb/creditcardfraud; 284.807 satır, 30 özellik, 2 sınıf, %0,172 pozitif) veri seti üzerinde
6 sınıflandırıcının eğitim ve tahmin aşamalarındaki zaman, tepe RAM ve enerji maliyetlerini,
veri büyüklüğüne göre ölçeklenmeyle birlikte ölçeriz. Ardından bu ölçümleri teorik karmaşıklıkla karşılaştırırız.
Teslim: IEEE (AISCI 2027) formatında Türkçe makale (.docx), GitHub deposu ve ZIP.
Son teslim: **18 Aralık 2026, 23:59**.

## Kararlar (kullanıcı ile netleşti)
| Konu | Karar |
|---|---|
| Ders / dil | BYM303, Türkçe rapor |
| Veri seti | Kaggle `mlg-ulb/creditcardfraud`, indirme kaggle CLI ile (kullanıcı `kaggle.json` koyacak) |
| Modeller | Logistic Regression, KNN, SVM (RBF), Decision Tree, Random Forest, LightGBM (+XGBoost kurulursa) |
| Veri boyutları | n ∈ {10k, 25k, 50k, 100k, 284.807} |
| Tekrar | Her (model, n) için 10 seed (0–9), mean ± std |
| Rapor | IEEE konferans, 2 sütun, Word .docx |
| Kod teslimi | Git deposu (push kullanıcı onayıyla) + ZIP |
| Yazarlar | Yer tutucu `[Ad Soyad] / [Öğrenci No]` |

## Mimari Kararlar
- **Adil karşılaştırma:** Her seed için tabakalı (stratified) %80/%20 split. Aynı alt örnek ve aynı
  split tüm modellere verilir. StandardScaler yalnızca train üzerinde fit edilir. Hiperparametreler
  sabittir, `n_jobs=1` ile tek çekirdek kullanılır, böylece donanım etkisi eşitlenir.
- **SVM / KNN sınırı:** RBF-SVM eğitimi O(n²)–O(n³) olduğu için n ≤ 50k ile sınırlanır. KNN tahmini
  O(n_train·n_test·d) olduğu için tüm boyutlarda denenir, süre aşımı olursa sınırlanır. Sınırlar raporda gerekçelendirilir.
- **Zaman:** `time.perf_counter()`; fit ve predict ayrı ölçülür.
- **Bellek:** psutil ile 5 ms örneklemeli tepe RSS (süreç) ve tracemalloc tepe değeri birlikte tutulur. Model boyutu
  pickle bayt sayısıyla ölçülür.
- **Enerji:** CodeCarbon `OfflineEmissionsTracker`, fit ve predict için ayrı ayrı çalışır (kWh → J). İşlemci AMD Ryzen 5 4600H olduğundan
  Intel RAPL/pyRAPL kullanılamaz. CodeCarbon TDP × CPU yükü tahmini yapar. Bunu doğrulamak için
  E = P_avg × T bağıntısı ile çapraz kontrol yapılır. Kısıt raporda açıkça yazılır.
- **GPU:** GTX 1650 mevcut ama sklearn modelleri CPU'da çalışır. Adillik için tüm deneyler CPU'da yapılır, bu da raporda belirtilir.
- **Performans:** Accuracy, Precision, Recall, F1, ROC-AUC. Dengesiz veri olduğu için PR-AUC de eklenir.

## Dosya Yapısı
```
ml-karmasiklik/
  src/  config.py  data.py  models.py  measure.py  run_experiments.py  analyze.py  sysinfo.py
  tests/  test_measure.py  test_data.py
  data/   (git'e girmez; creditcard.csv)
  results/ raw_runs.csv  summary.csv  system_info.json  figures/*.png
  report/  build_report.py  Makale_BYM303.docx
  requirements.txt  README.md
```

## Görev Listesi
Ayrıntılar `tasks/todo.md` dosyasında.

### Faz 1: Temel
- [x] G1: Ortam ve bağımlılıklar (requirements, kurulum, sistem bilgisi)
- [x] G2: Veri indirme ve yükleme (kaggle CLI, tabakalı alt örnekleme, split)
- [x] G3: Ölçüm modülü (zaman, RAM, enerji) ve birim testleri
### Kontrol Noktası 1: Tek model, tek n ile uçtan uca duman testi

### Faz 2: Deneyler
- [x] G4: Model fabrikası ve deney döngüsü (artımlı CSV, kaldığı yerden devam)
- [x] G5: Tam deney koşusu (6 model × 5 n × 10 seed, arka planda)
### Kontrol Noktası 2: raw_runs.csv eksiksiz, NaN yok

### Faz 3: Analiz ve Rapor
- [x] G6: Özet tablolar ve grafikler (ölçeklenme eğrileri, trade-off, log-log eğim ve teorik karşılaştırma)
- [x] G7: IEEE formatında Türkçe makale (.docx)
- [x] G8: Teslim paketi (README, git deposu, ZIP)
### Kontrol Noktası 3: Föydeki tüm beklenen çıktılar karşılandı

## Riskler
| Risk | Etki | Önlem |
|---|---|---|
| kaggle.json gelmez | Yüksek | Kullanıcı CSV'yi elle indirir. Aynı veri OpenML'de de var (ID 1597) |
| SVM/KNN süresi bütçeyi aşar | Orta | n sınırı ve artımlı kayıt. Gerekirse KNN için n ≤ 100k |
| CodeCarbon AMD'de yalnızca tahmin yapar | Orta | Yöntem bölümünde açıkça yazılır, P_avg×T ile çapraz kontrol yapılır |
| 7,4 GB RAM | Düşük | Veri ~150 MB; tek süreç, n_jobs=1 |
| Teslim süresi (≈1 gün) | Yüksek | Deneyler arka planda koşarken rapor iskeleti yazılır |

## Açık Sorular
- Grup üyelerinin ad/numaraları (şimdilik yer tutucu).
- GitHub hesabı/depo adı (push öncesi sorulacak).
