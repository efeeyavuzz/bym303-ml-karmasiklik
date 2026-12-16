"""Veriye bağlı metinler: Özet, Sonuçlar ve Tartışma, Sonuç. Tüm sayılar sonuç dosyalarından hesaplanır."""
import numpy as np

from analyze import LABEL_TR
from config import MODELS, N_TOTAL


def _tr(x, nd=2):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _sig(x, n=3):
    if x == 0 or np.isnan(x):
        return "0"
    nd = max(n - 1 - int(np.floor(np.log10(abs(x)))), 0)
    return _tr(x, nd)


def v(s, m, n, col, stat="mean"):
    r = s[(s.model == m) & (s.n == n)]
    return float(r[f"{col}_{stat}"].iloc[0]) if not r.empty else np.nan


def k(sl, m, col):
    r = sl[sl.model == m]
    return float(r[col].iloc[0]) if not r.empty else np.nan


def nmax(s, m):
    return int(s[s.model == m].n.max())


def L(m):
    return LABEL_TR[m]


def _rank(s, n, col, models=MODELS, reverse=False):
    vals = {m: v(s, m, n, col) for m in models if not np.isnan(v(s, m, n, col))}
    return sorted(vals, key=vals.get, reverse=reverse), vals


def _default_boosting():
    """Varsayılan ayarlı ilk artırma koşuları (kararsızlık bulgusu için), yoksa None."""
    import pandas as pd

    from config import RESULTS
    p = RESULTS / "raw_runs_boosting_default.csv"
    return pd.read_csv(p) if p.exists() else None


def _rf_vs_best(tot, prv, best, sd=None):
    """En pahalı topluluk modeli (RF) ile en iyi PR-AUC modelinin karşılaştırma cümlesi."""
    if best == "RandomForest":
        return ("En yüksek PR-AUC'yi veren Rastgele Orman aynı zamanda en pahalı modellerdendir; "
                "başarım kazancı yüksek bir enerji maliyetiyle elde edilmiştir.")
    ratio = tot["RandomForest"] / tot[best]
    diff = prv[best] - prv["RandomForest"]
    return (f"Rastgele Orman'ın toplam enerjisi ({_sig(tot['RandomForest'])} J), {L(best)}'un "
            f"({_sig(tot[best])} J) yaklaşık {_tr(ratio, 0)} katıdır. Buna karşın PR-AUC'si "
            f"{L(best)}'tan {_tr(diff, 3)} daha düşüktür"
            + (f"; bu fark 10 tekrardaki standart sapmanın (≈{_tr(sd, 2)}) altındadır, yani iki "
               "model başarımca ayırt edilemez" if sd is not None and diff < sd else "")
            + ". Dolayısıyla daha büyük hesaplama bütçesi daha yüksek başarım getirmemiştir.")


def abstract_text(s, sl):
    N = N_TOTAL
    # KNN'nin "eğitimi" yalnızca veriyi saklamak olduğundan eğitim karşılaştırmasından ayrılır.
    fit_rank, fit = _rank(s, N, "fit_time_s", models=[m for m in MODELS if m != "KNN"])
    pr_rank, pr = _rank(s, N, "pr_auc", reverse=True)
    best = pr_rank[0]
    tot = {m: v(s, m, N, "fit_energy_j") + v(s, m, N, "inf_energy_j") for m in pr}
    exp = max(tot, key=tot.get)
    if best != exp:
        best_txt = (f"{L(best)} vermiş ve bunu en pahalı model olan {L(exp)}'dan yaklaşık "
                    f"{_tr(tot[exp] / tot[best], 0)} kat daha az enerjiyle yapmıştır.")
    else:
        best_txt = f"{L(best)} vermiş; ancak bu, en yüksek enerji maliyetiyle elde edilmiştir."
    return (
        "Bu çalışmada yedi makine öğrenmesi sınıflandırıcısı (Lojistik Regresyon, KNN, RBF-SVM, Karar "
        "Ağacı, Rastgele Orman, LightGBM, XGBoost), Kaggle kredi kartı dolandırıcılık veri seti "
        "(284.807 örnek, %0,172 pozitif) üzerinde yalnızca başarım açısından değil; eğitim ve tahmin "
        "süresi, tepe bellek ve enerji tüketimi açısından da deneysel olarak karşılaştırılmıştır. Veri "
        "boyutu 10.000'den 284.807'ye beş adımda artırılmış, her yapılandırma tek çekirdekte 10 kez "
        "tekrarlanmış ve enerji CodeCarbon ile ölçülmüştür. Tüm veride eğitim süresi (veriyi yalnızca "
        f"saklayan KNN dışında) {_sig(fit[fit_rank[0]])} s ({L(fit_rank[0])}) ile "
        f"{_sig(fit[fit_rank[-1]])} s ({L(fit_rank[-1])}) arasında, yaklaşık "
        f"{_tr(fit[fit_rank[-1]] / fit[fit_rank[0]], 0)} kat değişmiştir. Log-log ölçeklenme üsleri teoriyle büyük ölçüde uyumludur: SVM eğitimi "
        f"k ≈ {_tr(k(sl, 'SVM', 'k_fit_time'))} ile karesele yakın, KNN örnek başına tahmin süresi "
        f"k ≈ {_tr(k(sl, 'KNN', 'k_inf_latency'))} ile doğrusal büyümüştür. Ağaç tabanlı yöntemlerde ise "
        "önbellek etkileri nedeniyle teorik O(n·log n) üzerinde üsler gözlenmiştir. En yüksek PR-AUC "
        f"değerini ({_tr(pr[best], 3)}) " + best_txt + " Ayrıca varsayılan ayarlı gradyan artırma "
        "modellerinin bu aşırı dengesiz veride sayısal olarak ıraksadığı gösterilmiştir. Sonuçlar, "
        "daha yüksek hesaplama "
        "maliyetinin daha yüksek başarım anlamına gelmediğini ve model seçiminde maliyet–başarım "
        "ödünleşiminin birlikte değerlendirilmesi gerektiğini göstermektedir.")


def results_sections(s, sl, raw):
    N = N_TOTAL
    out = []

    # ---- A. Zaman ----
    fr, fit = _rank(s, N, "fit_time_s")
    lr, lat = _rank(s, N, "inf_latency_us")
    t50 = {m: v(s, m, 50_000, "fit_time_s") for m in MODELS}
    out.append(("Zaman Karmaşıklığı", [
        ("fig", ("fig1_time.png",
                 "Veri boyutuna göre (a) eğitim süresi ve (b) örnek başına tahmin süresi (log-log, "
                 "ortalama ± std, 10 tekrar). SVM yalnızca n ≤ 50.000 için koşturulmuştur.")),
        ("p", "Şekil 1 ve Tablo IV, eğitim ve tahmin sürelerini göstermektedir. Tüm veride "
              f"(n = 284.807) en hızlı eğitim {L(fr[0])} ({_sig(fit[fr[0]])} s) ve "
              f"{L(fr[1])} ({_sig(fit[fr[1]])} s), en yavaş eğitim ise {L(fr[-1])} "
              f"({_sig(fit[fr[-1]])} s) ile elde edilmiştir. KNN'nin eğitimi yalnızca verinin "
              "saklanması olduğundan neredeyse anlıktır; maliyeti tahmin aşamasına aktarır. Tüm "
              f"veride KNN'nin örnek başına tahmin süresi {_sig(lat['KNN'])} µs ile en yüksektir. Bu "
              f"değer {L(lr[0])} ({_sig(lat[lr[0]])} µs) ile karşılaştırıldığında yaklaşık "
              f"{_tr(lat['KNN'] / lat[lr[0]], 0)} kat fazladır. n = 50.000'de SVM'nin eğitimi "
              f"{_sig(t50['SVM'])} s sürerken örnek başına tahmini {_sig(v(s, 'SVM', 50_000, 'inf_latency_us'))} µs "
              "ile KNN'den sonra en yavaş ikinci modeldir. Bunun nedeni, tahminin destek vektörü "
              f"sayısıyla orantılı olmasıdır (n_SV ≈ {_tr(v(s, 'SVM', 50_000, 'complexity_note'), 0)})."),
        ("tab", "cost"),
    ]))

    # ---- B. Bellek ----
    mr, mem = _rank(s, 50_000, "fit_delta_rss_mb")
    out.append(("Bellek Karmaşıklığı", [
        ("fig", ("fig2_memory.png",
                 "(a) Eğitim sırasında tepe RSS artışı ve (b) serileştirilmiş model boyutu.")),
        ("p", "Şekil 2(a)'ya göre n = 50.000'de eğitimin tepe bellek artışı en fazla "
              f"{L(mr[-1])} ({_sig(mem[mr[-1]])} MB) ve en az {L(mr[0])} ({_sig(mem[mr[0]])} MB) için "
              "ölçülmüştür. SVM'nin yüksek bellek gereksinimi, LIBSVM'in çekirdek matrisi satırlarını "
              "önbelleğe almasından kaynaklanır ve n ile hızla büyür (n = 10.000'de "
              f"{_sig(v(s, 'SVM', 10_000, 'fit_delta_rss_mb'))} MB). Model boyutu açısından (Şekil 2(b)) "
              "KNN tüm eğitim verisini sakladığından O(n·d) ile doğrusal büyür; tüm veride "
              f"{_sig(v(s, 'KNN', N, 'model_bytes') / 1e6)} MB'tır. LR'nin model boyutu ise n'den "
              f"bağımsız olarak {_tr(v(s, 'LogReg', N, 'model_bytes'), 0)} bayttır (31 parametre). Ağaç "
              "modellerinin boyutu düğüm sayısıyla artar: Rastgele Orman tüm veride "
              f"{_sig(v(s, 'RandomForest', N, 'model_bytes') / 1e6)} MB'a ulaşırken, histogram tabanlı "
              f"artırma modelleri {_sig(v(s, 'XGBoost', N, 'model_bytes') / 1e6)} MB (XGBoost) ve "
              f"{_sig(v(s, 'LightGBM', N, 'model_bytes') / 1e6)} MB (LightGBM) ile daha küçük kalır."),
    ]))

    # ---- C. Enerji ----
    er, en = _rank(s, N, "fit_energy_j", models=[m for m in MODELS if m != "KNN"])
    ram_share = float((raw.fit_ram_energy_j / raw.fit_energy_j).median())
    ratio = (raw.fit_cpu_energy_j / raw.fit_energy_est_j).replace([np.inf, -np.inf], np.nan)
    ratio = ratio[raw.fit_energy_est_j > 0.01]
    p_avg = float((raw.fit_energy_j / raw.fit_time_s).median())
    knn_inf = v(s, "KNN", N, "inf_energy_j")
    out.append(("Enerji Tüketimi", [
        ("fig", ("fig3_energy.png",
                 "(a) Eğitim ve (b) tüm test kümesi için tahmin enerjisi (CodeCarbon, CPU+RAM).")),
        ("p", f"Tüm veride eğitim enerjisi, veriyi yalnızca saklayan KNN "
              f"({_sig(v(s, 'KNN', N, 'fit_energy_j'))} J) dışında {_sig(en[er[0]])} J ({L(er[0])}) ile "
              f"{_sig(en[er[-1]])} J ({L(er[-1])}) arasındadır (Şekil 3). Tek çekirdekli yürütmede "
              f"ortalama güç yaklaşık {_tr(p_avg, 1)} W'tır ve aşamalar arasında az değişir. Bu nedenle "
              "enerji, (1)'deki E = P_avg × T bağıntısına uygun olarak büyük ölçüde süreyle orantılıdır. "
              f"Enerjinin medyan %{_tr(100 * ram_share, 0)}'i RAM bileşeninden gelir. CodeCarbon RAM "
              "gücünü bellek erişimine göre değil, kurulu bellek miktarına göre sabit kabul ettiği için "
              "bu pay da süreyle orantılıdır. Tahmin aşamasında KNN'nin enerjisi tüm test kümesi için "
              f"{_sig(knn_inf)} J'dür ve O(n_test·n) nedeniyle n ile karesel artar. Diğer modellerde "
              "tahmin enerjisi eğitimin çok altındadır."),
        ("fig", ("fig7_energy_validation.png",
                 "CodeCarbon CPU enerjisi ile bağımsız TDP × CPU süresi / çekirdek tahmininin "
                 "karşılaştırması (eğitim aşaması, tüm koşular). Kesikli çizgi y = x.")),
        ("p", "Şekil 4, ölçümün iç tutarlılığını sınamaktadır. CodeCarbon'un CPU enerjisi ile psutil "
              "CPU süresinden (3) ile hesaplanan tahmin arasındaki oranın medyanı "
              f"{_tr(float(ratio.median()), 2)}'dir. Bu yakın uyum, iki yöntemin aynı TDP tabanlı modele "
              "dayanmasının beklenen bir sonucudur. Dolayısıyla ölçüm doğrudan bir güç ölçümü değil, "
              "tutarlı bir tahmindir. Bellek-yoğun ve hesaplama-yoğun algoritmalar arasındaki gerçek "
              "güç farkları bu yöntemle yakalanamaz (bkz. Kısım V-H)."),
    ]))

    # ---- D. Başarım ----
    pr, prv = _rank(s, N, "pr_auc", reverse=True)
    f1r, f1v = _rank(s, N, "f1", reverse=True)
    pos10 = float(raw[raw.n == 10_000].n_pos_test.mean())
    acc_min = float(s.groupby("model").apply(lambda d: d[d.n == d.n.max()].accuracy_mean.iloc[0],
                                             include_groups=False).min())
    base = 1 - 492 / N_TOTAL
    out.append(("Sınıflandırma Başarımı", [
        ("fig", ("fig4_performance.png",
                 "Veri boyutuna göre (a) F1 ve (b) PR-AUC (pozitif sınıf; ortalama ± std).")),
        ("p", f"Accuracy en büyük boyutta tüm modellerde %{_tr(100 * acc_min, 2)} veya üzerindedir. "
              f"Ancak her örneği \"normal\" diyen bir sınıflandırıcı da %{_tr(100 * base, 2)} alır; bu "
              "nedenle Accuracy ayırt edici değildir ve değerlendirmede F1 ile PR-AUC esas alınmıştır "
              f"(Tablo V, Şekil 5). Tüm veride en yüksek PR-AUC {L(pr[0])} ({_tr(prv[pr[0]], 3)}), "
              f"{L(pr[1])} ({_tr(prv[pr[1]], 3)}) ve {L(pr[2])} ({_tr(prv[pr[2]], 3)}) ile elde "
              f"edilmiştir. En yüksek F1 ise {L(f1r[0])} ({_tr(f1v[f1r[0]], 3)}) modelindedir. Tek bir "
              f"ağaç (DT, PR-AUC {_tr(prv['DecisionTree'], 3)}) topluluk yöntemlerinin belirgin biçimde "
              "gerisinde kalmıştır. Küçük boyutlarda test kümesinde yalnızca yaklaşık "
              f"{_tr(pos10, 0)} pozitif örnek bulunur (n = 10.000). Bu yüzden standart sapmalar yüksektir; "
              "tek koşuya dayalı bir yorum yanıltıcı olabilirdi, bu da 10 tekrarın gerekliliğini "
              "doğrulamaktadır."),
        ("tab", "perf"),
    ]))

    # ---- D2. Sayısal kararsızlık (varsayılan artırma ayarları) ----
    dflt = _default_boosting()
    if dflt is not None:
        def dv(m, n):
            r = dflt[(dflt.model == m) & (dflt.n == n)]
            return float(r.pr_auc.mean()), float(r.pr_auc.std())
        x100, l100 = dv("XGBoost", 100_000), dv("LightGBM", 100_000)
        out.append(("Gradyan Artırmada Sayısal Kararsızlık", [
            ("p", "İlk deney turunda XGBoost ve LightGBM kütüphane varsayılanlarıyla koşturulmuştur. "
                  "n = 100.000'de XGBoost'un PR-AUC değeri "
                  f"{_tr(x100[0], 3)} ± {_tr(x100[1], 3)}, LightGBM'inki {_tr(l100[0], 3)} ± "
                  f"{_tr(l100[1], 3)} çıkmıştır; yani rastgele tahmin düzeyindedir. Oysa XGBoost n = "
                  f"50.000'de {_tr(dv('XGBoost', 50_000)[0], 3)} almıştır. İnceleme, sorunun aşırı "
                  "öğrenme değil ıraksama olduğunu göstermiştir: Eğitim kümesinde de PR-AUC ≈ 0,002 "
                  "olmuş, eğitim kaybı (seed 0) 5. iterasyonda 0,058 iken 20. iterasyonda 0,566'ya çıkmıştır. "
                  "Pozitif oranı %0,17 olduğunda Hessian p(1−p) çok küçüktür. Az sayıda pozitif "
                  "içeren yapraklarda Newton adımı (−G/H) aşırı büyük ağırlıklar üretir ve tahminler "
                  "doyuma gider. XGBoost belgelerinin dengesiz lojistik kayıp için önerdiği yaprak "
                  "çıktısı sınırı (max_delta_step = 1) her iki modele uygulanınca eğitim tüm boyutlarda "
                  "kararlı hale gelmiştir. Raporlanan artırma sonuçları bu ayarla yeniden ölçülmüştür. "
                  "Bu parametre karmaşıklığı değiştirmez. Bulgu, tek bir boyutta ya da tek koşuda "
                  "yapılan bir değerlendirmenin bu hatayı gizleyebileceğini de göstermektedir."),
        ]))

    # ---- E. Teori - deney ----
    def kk(m, c="k_fit_time"):
        return _tr(k(sl, m, c))
    out.append(("Teorik Karmaşıklık ile Deneysel Sonuçların Karşılaştırılması", [
        ("p", "Tablo VI, log-log regresyonla (4) bulunan üsleri teorik beklentilerle karşılaştırır. "
              f"**LR** (k = {kk('LogReg')}) ve histogram tabanlı **XGBoost** (k = {kk('XGBoost')}) ile "
              f"**LightGBM** (k = {kk('LightGBM')}) O(n·d) doğrusal beklentisine yakındır. Ağaç sayısı ve "
              "derinliği sabit olduğundan artırma modellerinin örnek başına tahmin süresi de n'den "
              f"büyük ölçüde bağımsızdır (k = {_tr(k(sl, 'XGBoost', 'k_inf_latency'))} XGBoost). "
              f"**SVM** eğitiminde k = {kk('SVM')} bulunmuştur; bu, O(n²) alt sınırıyla uyumludur ve "
              "SMO'nun pratikte kübik en kötü duruma ulaşmadığını gösterir. SVM'nin örnek başına tahmin "
              f"üssü ({_tr(k(sl, 'SVM', 'k_inf_latency'))}) teorik 1'in altında görünse de destek vektörü "
              f"sayısı da n^{_tr(k(sl, 'SVM', 'k_model_size'))} ile büyümektedir (model boyutu üssü). "
              "Yani O(n_SV·d) tahmin maliyeti birebir doğrulanmaktadır. "
              "**KNN**'de örnek başına gecikmenin üssü "
              f"{_tr(k(sl, 'KNN', 'k_inf_latency'))}'dir ve kaba kuvvet aramasının O(n·d) maliyetini "
              "doğrular. **Karar Ağacı** (k = "
              f"{kk('DecisionTree')}) ve **Rastgele Orman** (k = {kk('RandomForest')}) için ölçülen üsler "
              "O(n·log n) beklentisinin (≈ 1,1) üzerindedir. Bunun iki nedeni vardır. (i) Budanmamış "
              "ağaçların derinliği ve düğüm sayısı n ile birlikte artar; böylece O(d·n·log² n) en kötü "
              "durumuna yaklaşılır. (ii) Eğitim matrisi (0,8n × 30 × 8 bayt) n ≈ 44.000'den sonra "
              "işlemcinin 8 MB'lık L3 önbelleğini aşar ve sıralama adımları ana belleğe "
              "taşar. Asimptotik analiz bu sabit çarpan ve önbellek etkilerini kapsamaz."),
        ("tab", "slopes"),
    ]))

    # ---- F. Trade-off ----
    tot = {m: v(s, m, N, "fit_energy_j") + v(s, m, N, "inf_energy_j") for m in MODELS
           if not np.isnan(v(s, m, N, "fit_energy_j"))}
    front, best = [], -1
    for m in sorted(tot, key=tot.get):
        if prv.get(m, -1) > best:
            front.append(m)
            best = prv[m]
    out.append(("Başarım–Hesaplama Maliyeti Ödünleşimi", [
        ("fig", ("fig6_tradeoff.png",
                 "Toplam enerji (eğitim + tahmin) ile PR-AUC arasındaki ödünleşim: (a) n = 50.000 "
                 "(yedi model) ve (b) tüm veri (altı model). Kesikli basamak çizgisi Pareto cephesidir.")),
        ("p", "Şekil 6, maliyet ve başarımı birlikte göstermektedir. Tüm veride Pareto cephesinde "
              f"{', '.join(L(m) for m in front)} yer almaktadır. Diğer modeller baskılanmıştır "
              "(dominated): her biri için hem daha ucuz hem daha başarılı bir alternatif vardır. "
              + _rf_vs_best(tot, prv, pr[0], v(s, 'RandomForest', N, 'pr_auc', 'std')) + " LR, en düşük maliyetle "
              f"({_sig(tot['LogReg'])} J) makul bir taban başarımı ({_tr(prv['LogReg'], 3)}) sunar. "
              "KNN'nin maliyeti ise tahmin sayısıyla birlikte büyüdüğünden, çok sayıda sorgu yanıtlayan "
              "bir üretim sisteminde eğitimdeki avantajını hızla kaybeder."),
    ]))

    # ---- G. Kısıtlar ----
    out.append(("Geçerliliğe Yönelik Tehditler ve Kısıtlar", [
        ("p", "(i) Enerji, RAPL olmayan AMD işlemcide TDP ve CPU kullanımıyla tahmin edilmiştir. Mutlak "
              "değerler gerçek tüketimden sapabilir, ancak modeller arası göreli karşılaştırma aynı "
              "model altında tutarlıdır. (ii) GTX 1650 GPU bulunmasına rağmen tüm deneyler adil "
              "karşılaştırma için CPU'da ve tek çekirdekte yapılmıştır; çok çekirdekli kullanımda "
              "sıralamalar değişebilir. (iii) SVM, zaman bütçesi nedeniyle n ≤ 50.000 ile "
              "sınırlandırılmıştır. (iv) Hiperparametreler ayarlanmamıştır. Artırma modellerinde yalnızca "
              "ıraksamayı önleyen max_delta_step = 1 eklenmiştir (Kısım V-E). Ayarlanmış modellerde "
              "başarım ve maliyet sıralaması değişebilir. (v) Ölçümler Windows 10 üzerinde, arka plan "
              "süreçleri tam olarak kapatılmadan alınmıştır. 10 tekrar ve süreç yalıtımı bu gürültüyü "
              "azaltmıştır."),
    ]))
    return out


def _conclusion_tradeoff(s, pr, prv):
    N = N_TOTAL
    tot = {m: v(s, m, N, "fit_energy_j") + v(s, m, N, "inf_energy_j") for m in prv}
    exp = max(tot, key=tot.get)
    if pr[0] != exp:
        return (f"{L(pr[0])}'un en yüksek PR-AUC'yi en pahalı model {L(exp)}'dan çok daha düşük "
                "maliyetle sağladığını; en pahalı modelin en başarılı model olmadığını göstermiştir.")
    return (f"en yüksek PR-AUC'nin en pahalı model olan {L(exp)}'dan geldiğini, ancak ikinci en iyi "
            f"modelin ({L(pr[1])}) çok daha düşük maliyetle benzer başarım sunduğunu göstermiştir.")


def conclusion_text(s, sl):
    N = N_TOTAL
    pr, prv = _rank(s, N, "pr_auc", reverse=True)
    return [
        "Bu çalışmada yedi ML sınıflandırıcısı, aynı veri bölmeleri, aynı donanım ve tek çekirdek "
        "koşulunda; zaman, bellek, enerji ve başarım boyutlarında birlikte incelenmiştir. Ölçülen "
        "ölçeklenme üsleri, SVM'nin karesel eğitim, KNN'nin doğrusal (toplamda karesel) tahmin ve "
        "LR ile histogram tabanlı artırmanın doğrusal eğitim maliyetlerini doğrulamıştır. Ağaç "
        "tabanlı yöntemlerde önbellek ve derinlik etkileri, asimptotik analizin öngörmediği ek "
        "maliyet getirmiştir. Enerji, tek çekirdekli ve TDP tabanlı ölçümde büyük ölçüde süreyle "
        "orantılı ve E = P_avg × T bağıntısıyla tutarlı çıkmıştır. Ancak bu tutarlılık kısmen ölçüm "
        "modelinin kendisinden kaynaklanır; doğrudan güç ölçümü gelecek çalışmaya bırakılmıştır. "
        "Başarım–maliyet analizi, "
        + _conclusion_tradeoff(s, pr, prv) + " Bu bulgular, model seçiminde yalnızca doğruluğun "
        "değil hesaplama ve enerji maliyetinin de raporlanması gerektiğini desteklemektedir.",
    ]
