# ML Modellerinde Zaman, Bellek, Enerji ve Performans Karmaşıklığının Deneysel Analizi

BYM303 Algoritma Analizi dersi projesidir (2026–2027). Föydeki konu: **1. Makine Öğrenmesi Modelleri**.

Kaggle **Credit Card Fraud Detection** veri setinde (284.807 örnek, 30 öznitelik, 2 sınıf) yedi sınıflandırıcı karşılaştırılır:
Lojistik Regresyon, KNN, SVM (RBF), Karar Ağacı, Rastgele Orman, LightGBM ve XGBoost.
Her model için eğitim ve tahmin aşamalarında şunlar ayrı ayrı ölçülür:

- süre,
- tepe RAM,
- enerji (CodeCarbon),
- sınıflandırma başarımı.

Deneyler 5 veri boyutunda × 10 tekrarla yapılır; sonuçlar ortalama ± standart sapma olarak raporlanır.

## Klasör yapısı

```
src/
  config.py           deney sabitleri (boyutlar, seed'ler, modeller, SVM üst sınırı)
  data.py             yükleme, tabakalı alt örnekleme, %80/%20 bölme, standardizasyon
  measure.py          süre (perf_counter), tepe RSS (psutil), enerji (CodeCarbon + TDP×CPU çapraz kontrol)
  models.py           sabit hiperparametreli model fabrikası, inference, model boyutu/parametre sayısı
  worker.py           tek (model, n) için ayrı süreçte, tek çekirdekte seed'leri koşturur
  run_experiments.py  tam ızgara; kesilirse kaldığı yerden devam eder
  analyze.py          özet tablolar, log-log ölçeklenme üsleri, şekiller
  sysinfo.py          donanım ve kütüphane sürümleri
tests/                veri ve ölçüm modülü testleri (pytest)
results/              raw_runs.csv, summary.csv, slopes.csv, system_info.json, figures/
report/               makale üreticisi (IEEE, 2 sütun); üretilen .docx/.pdf depoya konmaz
```

## Yeniden üretme

```powershell
pip install -r requirements.txt
# Kaggle API token: ~/.kaggle/access_token (Kaggle > Settings > API Tokens)
kaggle datasets download mlg-ulb/creditcardfraud -p data --unzip
python -m pytest tests -q
cd src
python sysinfo.py
python run_experiments.py --quick   # duman testi (~2 dk)
python run_experiments.py           # tam ızgara (saatler sürer; kesilirse aynı komutla devam eder)
python analyze.py
cd ..
python report/build_report.py
```

## Ölçüm notları

- **Tek çekirdek:** tüm modeller `n_jobs=1` ile, OpenMP/BLAS havuzları 1'e sabitlenerek çalışır. Bu sabitleme olmadan KNN (BLAS) ve XGBoost (OpenMP) birden fazla çekirdek kullanıyor.
- **Kısa işlemler:** 1 saniyeden kısa süren aşamalar en az 1 saniye sürecek kadar tekrarlanır, ölçülen değer tekrar sayısına bölünür.
- **Enerji:** AMD Ryzen işlemcide Intel RAPL (pyRAPL) çalışmaz. Bu yüzden CodeCarbon, CPU enerjisini TDP (45 W) × süreç CPU kullanımı ile tahmin eder. Raporlanan enerji CPU + RAM toplamıdır. Deneylerde GPU kullanılmadığı için GPU'nun boşta tükettiği enerji ayrı sütunda tutulur ve toplama katılmaz.
- **SVM sınırı:** RBF-SVM'nin eğitim maliyeti O(n²)–O(n³) olduğu için yalnızca n ≤ 50.000 ile koşturulur.
- **Veri:** `data/` klasörü Kaggle lisansı gereği depoya konmaz; yukarıdaki komutla indirilir.
- **Rapor:** `python report/build_report.py` makaleyi `report/` altına üretir. Yazar bilgileri isteğe bağlı `report/authors.json` dosyasından okunur. Bu dosya kişisel bilgi içerdiği için depoya konmaz; yoksa yer tutucular kullanılır.
