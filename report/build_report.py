"""Makaleyi (IEEE, 2 sütun, Türkçe .docx) sonuç dosyalarından üretir.

Kullanım: python report/build_report.py  ->  report/Makale_BYM303_ML_Karmasiklik.docx
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "report"))

import sections as S  # noqa: E402
from analyze import LABEL_TR, THEORY  # noqa: E402
from config import FIGURES, MODELS, N_TOTAL, RESULTS  # noqa: E402
from ieee_docx import IEEEDoc  # noqa: E402
from models import HYPERPARAMS  # noqa: E402
from results_text import abstract_text, conclusion_text, results_sections  # noqa: E402

OUT = ROOT / "report" / "Makale_BYM303_ML_Karmasiklik.docx"


def tr(x, nd=2):
    """Türkçe ondalık biçim: 1234.5 -> '1.234,50'."""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def sig(x, n=3):
    """Anlamlı basamakla Türkçe biçim (çok küçük/büyük değerler için)."""
    if x == 0 or pd.isna(x):
        return "0"
    from math import floor, log10
    nd = max(n - 1 - int(floor(log10(abs(x)))), 0)
    return tr(x, nd)


ABBR = {"LogReg": "LR", "KNN": "KNN", "SVM": "SVM", "DecisionTree": "DT", "RandomForest": "RF",
        "LightGBM": "LGBM", "XGBoost": "XGB"}
ABBR_NOTE = "LR: Lojistik Regresyon, DT: Karar Ağacı, RF: Rastgele Orman, LGBM: LightGBM, XGB: XGBoost."


def ms(row, col, n=3):
    """Tablo hücresi: ortalama (3 anlamlı basamak) ±std (1 anlamlı basamak), dar sütuna sığar."""
    return f"{sig(row[f'{col}_mean'], n)}±{sig(row[f'{col}_std'], 1)}"


def load_authors():
    """Yazarlar report/authors.json'dan (git'e girmez; kişisel bilgi depoda tutulmaz).

    Biçim: [{"name": "Ad Soyad", "lines": ["Öğrenci No", "Bölüm, Üniversite", "Şehir, Türkiye",
    "e-posta"]}, ...]. Dosya yoksa sections.AUTHORS yer tutucuları kullanılır.
    """
    p = ROOT / "report" / "authors.json"
    if not p.exists():
        return S.AUTHORS
    data = json.loads(p.read_text(encoding="utf-8"))
    return [(a["name"], a.get("lines", [])) for a in data]


def load():
    s = pd.read_csv(RESULTS / "summary.csv")
    sl = pd.read_csv(RESULTS / "slopes.csv")
    info = json.loads((RESULTS / "system_info.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(RESULTS / "raw_runs.csv")
    return s, sl, info, raw


def ref_rows(s, n):
    return {m: s[(s.model == m) & (s.n == n)].iloc[0] for m in MODELS
            if not s[(s.model == m) & (s.n == n)].empty}


def table_theory(doc):
    mem = {"LogReg": "O(d)", "KNN": "O(n·d)", "SVM": "O(n_SV·d)", "DecisionTree": "O(düğüm)",
           "RandomForest": "O(T·düğüm)", "LightGBM": "O(T·yaprak)", "XGBoost": "O(T·düğüm)"}
    rows = [[LABEL_TR[m], THEORY[m][0], THEORY[m][2], mem[m]] for m in MODELS]
    doc.table("Teorik zaman ve model bellek karmaşıklıkları",
              ["Model", "Eğitim", "Tahmin (örnek)", "Model bellek"], rows,
              widths=[0.95, 1.15, 0.75, 0.65])


def table_dataset(doc, raw):
    rows = [["Ad / kaynak", "Credit Card Fraud Detection (Kaggle, mlg-ulb) [20]"],
            ["Örnek sayısı", tr(N_TOTAL, 0)],
            ["Öznitelik sayısı", "30 (V1–V28 PCA, Time, Amount); tümü sayısal"],
            ["Sınıf sayısı / hedef", "2 / Class (1 = dolandırıcılık)"],
            ["Sınıf dağılımı", "284.315 normal, 492 dolandırıcılık (%0,172)"],
            ["Eksik değer", "Yok"],
            ["Test kümesindeki pozitif", f"n=10.000: ~{int(raw[raw.n == 10_000].n_pos_test.mean())}; "
                                         f"n=284.807: ~{int(raw[raw.n == N_TOTAL].n_pos_test.mean())}"]]
    doc.table("Veri setinin özellikleri", ["Özellik", "Değer"], rows, widths=[1.2, 2.3])


def table_env(doc, info):
    lib = info["libraries"]
    rows = [["CPU", f"{info['cpu']} ({info['cpu_physical_cores']} çekirdek / "
                    f"{info['cpu_logical_cores']} iş parçacığı, TDP 45 W)"],
            ["RAM", f"{tr(info['ram_gb'], 1)} GB"],
            ["GPU", f"{info['gpu'].split(',')[0]} — deneylerde kullanılmadı"],
            ["İşletim sistemi", info["os"]],
            ["Yazılım", f"Python {info['python']}, scikit-learn {lib['scikit-learn']}, "
                        f"LightGBM {lib['lightgbm']}, XGBoost {lib['xgboost']}, NumPy {lib['numpy']}, "
                        f"CodeCarbon {lib['codecarbon']}, psutil {lib['psutil']}"],
            ["Paralellik", "Tek çekirdek (n_jobs=1, OMP/BLAS=1)"]]
    rows += [[LABEL_TR[m], HYPERPARAMS[m]] for m in MODELS]
    doc.table("Deney ortamı ve hiperparametreler", ["Bileşen", "Değer"], rows, widths=[0.95, 2.55])


def table_cost(doc, s):
    hdr = ["Model", "Eğitim (s)", "Tahmin (µs/örn.)", "ΔRSS eğt. (MB)", "E eğt. (J)",
           "E tahmin (J)"]
    rows = []
    for n in [50_000, N_TOTAL]:
        rows.append([f"n = {tr(n, 0)}", "", "", "", "", ""])
        for m, r in ref_rows(s, n).items():
            rows.append([ABBR[m], ms(r, "fit_time_s"), ms(r, "inf_latency_us"),
                         ms(r, "fit_delta_rss_mb"), ms(r, "fit_energy_j"), ms(r, "inf_energy_j")])
    doc.table("Hesaplama maliyeti (ortalama ± std, 10 tekrar)", hdr, rows,
              widths=[0.36, 0.63, 0.63, 0.63, 0.62, 0.63], size=6,
              note="E: CodeCarbon CPU+RAM enerjisi; E tahmin tüm test kümesi (0,2n örnek) içindir. "
                   "SVM yalnızca n ≤ 50.000 için koşturulmuştur. " + ABBR_NOTE)


def table_perf(doc, s):
    hdr = ["Model", "n", "Accuracy", "Precision", "Recall", "F1", "PR-AUC"]
    rows = []
    for m in MODELS:
        d = s[s.model == m]
        r = d[d.n == d.n.max()].iloc[0]
        rows.append([ABBR[m], tr(r.n, 0), sig(r.accuracy_mean, 4),
                     ms(r, "precision"), ms(r, "recall"), ms(r, "f1"), ms(r, "pr_auc")])
    doc.table("Sınıflandırma başarımı (en büyük n, ortalama ± std)", hdr, rows,
              widths=[0.4, 0.5, 0.45, 0.54, 0.54, 0.54, 0.54], size=6.5,
              note=ABBR_NOTE)


def table_slopes(doc, sl):
    hdr = ["Model", "k eğitim (deney)", "k eğitim (teori)", "k gecikme (deney)",
           "k gecikme (teori)", "k enerji (deney)"]
    rows = [[ABBR[r.model], tr(r.k_fit_time), tr(r.k_theory_fit, 1), tr(r.k_inf_latency),
             tr(r.k_theory_inf_latency, 1), tr(r.k_fit_energy)] for r in sl.itertuples()]
    doc.table("Ölçeklenme üsleri: T(n) ∝ n^k (log-log en küçük kareler)", hdr, rows,
              widths=[0.45, 0.61, 0.61, 0.61, 0.61, 0.61], size=6.5,
              note="Teorik k: d ve T sabitken n'e göre baskın terim; log n çarpanı ≈ 1,1 olarak "
                   "alınmıştır. SVM için teorik alt sınır 2 verilmiştir (üst sınır 3).")


def build():
    s, sl, info, raw = load()
    doc = IEEEDoc()
    doc.title(S.TITLE)
    doc.authors(load_authors())
    doc.start_two_columns()
    doc.abstract("Özet", abstract_text(s, sl))
    doc.keywords("Anahtar Kelimeler", S.KEYWORDS)

    doc.heading("Giriş")
    for p in S.INTRO:
        doc.para(p)

    doc.heading("İlgili Çalışmalar")
    for p in S.RELATED:
        doc.para(p)

    doc.heading("Teorik Arka Plan ve Karmaşıklık Analizi")
    doc.subheading("Modeller ve Karmaşıklıkları")
    doc.para(S.THEORY_INTRO)
    for p in S.THEORY_MODELS:
        doc.para(p)
    table_theory(doc)
    doc.subheading("Enerji Modeli ve Ölçeklenme Üssü")
    doc.para(S.THEORY_ENERGY)
    for e in S.EQUATIONS:
        doc.equation(e)

    doc.heading("Metodoloji ve Deney Ortamı")
    doc.subheading("Veri Seti")
    doc.para(S.METHOD_DATA)
    table_dataset(doc, raw)
    doc.subheading("Deney Protokolü")
    doc.bullets(S.METHOD_PROTOCOL)
    table_env(doc, info)
    doc.subheading("Ölçüm Yöntemi")
    doc.bullets(S.METHOD_MEASURE)

    doc.heading("Deneysel Sonuçlar ve Tartışma")
    tables = {"cost": lambda: table_cost(doc, s), "perf": lambda: table_perf(doc, s),
              "slopes": lambda: table_slopes(doc, sl)}
    for title, items in results_sections(s, sl, raw):
        doc.subheading(title)
        for kind, val in items:
            if kind == "p":
                doc.para(val)
            elif kind == "fig":
                doc.figure(FIGURES / val[0], val[1])
            elif kind == "tab":
                tables[val]()

    doc.heading("Sonuç ve Gelecek Çalışmalar")
    for p in conclusion_text(s, sl):
        doc.para(p)
    doc.para(S.CONCLUSION_FUTURE)

    doc.heading("Kaynaklar")
    doc.references(S.REFS)
    doc.save(OUT)
    print(f"Yazıldı: {OUT}")


if __name__ == "__main__":
    build()
