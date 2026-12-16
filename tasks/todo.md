# Görevler

## G1: Ortam ve bağımlılıklar
**Açıklama:** requirements.txt hazırlanır ve paketler kurulur (numpy, pandas, scikit-learn, lightgbm, xgboost,
codecarbon, psutil, matplotlib, python-docx, kaggle, pytest). sysinfo.py CPU, RAM, GPU, OS ve kütüphane sürümlerini JSON'a yazar.
**Kabul:** [x] tüm importlar çalışır [x] results/system_info.json üretilir
**Doğrulama:** `python src/sysinfo.py`
**Bağımlılık:** Yok · **Boyut:** S

## G2: Veri indirme ve yükleme
**Açıklama:** `kaggle datasets download mlg-ulb/creditcardfraud` ile veri data/ klasörüne indirilir. data.py tabakalı alt örnek
(n, seed) ve %80/%20 tabakalı split döndürür. Scaler yalnızca train'e fit edilir.
**Kabul:** [x] 284.807 × 31 doğrulanır [x] alt örnekte sınıf oranı korunur [x] aynı seed aynı split'i verir
**Doğrulama:** `pytest tests/test_data.py`
**Bağımlılık:** G1, kullanıcının kaggle.json'u · **Boyut:** S

## G3: Ölçüm modülü
**Açıklama:** measure.py: `measure(fn)` çağrısı süre (s), tepe RSS (MB), tracemalloc tepe (MB), enerji (J) ve CPU kullanımı döndürür.
**Kabul:** [x] sleep testi süreyi ±%5 içinde ölçer [x] büyük dizi ayırımı RAM tepesinde görünür [x] enerji > 0
**Doğrulama:** `pytest tests/test_measure.py`
**Bağımlılık:** G1 · **Boyut:** S

### Kontrol Noktası 1
- [x] LR, n=10k, seed=0 için uçtan uca tek satır sonuç üretilir

## G4: Model fabrikası ve deney döngüsü
**Açıklama:** models.py sabit hiperparametreli 6 modeli üretir. run_experiments.py her (model, n, seed) için fit ve predict ölçer,
metrikleri hesaplar, model boyutunu kaydeder ve her satırı CSV'ye ekler. Var olan satırları atlar (kaldığı yerden devam eder).
**Kabul:** [x] `--quick` modunda tüm modeller çalışır [x] kesilip yeniden başlatılınca tekrar yapılmaz
**Doğrulama:** `python src/run_experiments.py --quick`
**Bağımlılık:** G2, G3 · **Boyut:** M

## G5: Tam deney koşusu
**Açıklama:** Tüm ızgara arka planda koşar (SVM n ≤ 50k).
**Kabul:** [x] beklenen satır sayısı tamam [x] metriklerde NaN yok
**Bağımlılık:** G4 · **Boyut:** S (süre: saatler)

### Kontrol Noktası 2
- [x] raw_runs.csv eksiksiz ve tutarlı

## G6: Analiz ve grafikler
**Açıklama:** analyze.py mean±std özet tablosunu çıkarır. Grafikler: n'e göre fit/predict süresi, RAM, enerji ve F1 (log-log);
enerji-F1 ve süre-F1 trade-off grafikleri; Pareto cephesi. Log-log eğim tahminleri teorik üslerle karşılaştırılır.
**Kabul:** [x] summary.csv [x] ≥6 şekil, 300 dpi [x] eğim tablosu
**Doğrulama:** `python src/analyze.py`
**Bağımlılık:** G5 · **Boyut:** M

## G7: Akademik makale (.docx)
**Açıklama:** build_report.py, IEEE 2 sütun düzeninde Türkçe makaleyi üretir. Bölümler: Özet/Anahtar Kelimeler, Giriş, İlgili Çalışmalar,
Teorik Arka Plan ve Karmaşıklık, Metodoloji ve Deney Ortamı, Sonuçlar ve Tartışma, Sonuç ve Gelecek Çalışmalar, Kaynaklar (IEEE stili).
**Kabul:** [x] föydeki 8 bölüm var [x] tablolar ve şekiller numaralı ve atıflı [x] donanım/sürüm tablosu var [x] GPU/RAPL kısıtları belirtilmiş
**Doğrulama:** docx açılır, sayfa düzeni görsel olarak kontrol edilir
**Bağımlılık:** G6 · **Boyut:** M

## G8: Teslim paketi
**Açıklama:** README (kurulum, çalıştırma, yeniden üretim), .gitignore (data/, kaggle.json), git init ve commit, ZIP.
Push işlemi kullanıcı onayıyla yapılır.
**Kabul:** [x] ZIP içinde kod, sonuçlar, şekiller ve rapor var [x] depoda sır yok
**Bağımlılık:** G7 · **Boyut:** S

### Kontrol Noktası 3
- [x] Föydeki "Beklenen Deneysel Çıktılar" listesinin tamamı karşılanmış
