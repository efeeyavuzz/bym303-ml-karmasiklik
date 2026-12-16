"""Makalenin veriye bağlı olmayan bölümleri (Türkçe). Kaynak numaraları REFS sırasına göredir."""

TITLE = ("Kredi Kartı Dolandırıcılık Tespitinde Klasik ve Topluluk Tabanlı Makine Öğrenmesi "
         "Algoritmalarının Zaman, Bellek, Enerji ve Performans Karmaşıklığının Deneysel Analizi")

AUTHORS = [
    ("[Ad Soyad 1]", ["[Öğrenci No]", "[Bölüm], [Üniversite]", "[Şehir], Türkiye", "[e-posta]"]),
    ("[Ad Soyad 2]", ["[Öğrenci No]", "[Bölüm], [Üniversite]", "[Şehir], Türkiye", "[e-posta]"]),
    ("[Ad Soyad 3]", ["[Öğrenci No]", "[Bölüm], [Üniversite]", "[Şehir], Türkiye", "[e-posta]"]),
]

KEYWORDS = ("algoritma analizi, hesaplama karmaşıklığı, enerji verimliliği, yeşil yapay zekâ, "
            "makine öğrenmesi, dolandırıcılık tespiti, CodeCarbon")

INTRO = [
    "Makine öğrenmesi (ML) modelleri çoğunlukla yalnızca doğruluk gibi görev başarımı ölçütleriyle "
    "karşılaştırılır. Oysa bir modelin üretimde kullanılabilirliği; eğitim ve tahmin süresine, bellek "
    "gereksinimine ve tükettiği enerjiye de bağlıdır. Son yıllarda yapay zekânın karbon ayak izi "
    "üzerine yapılan çalışmalar [10]–[13], [17], hesaplama maliyetinin başarımla birlikte raporlanmasını "
    "önermektedir. Klasik algoritma analizindeki asimptotik karmaşıklık (örneğin O(n²)), maliyetin "
    "veri büyüklüğüyle nasıl ölçekleneceğini öngörür; ancak sabit çarpanlar, önbellek davranışı ve "
    "kütüphane gerçeklemeleri nedeniyle gerçek ölçümler teoriden sapabilir.",
    "Bu çalışmada, yüksek derecede dengesiz bir ikili sınıflandırma problemi olan kredi kartı "
    "dolandırıcılık tespiti [1] üzerinde yedi sınıflandırıcı karşılaştırılmıştır: Lojistik Regresyon "
    "(LR), k-En Yakın Komşu (KNN), Destek Vektör Makinesi (SVM, RBF çekirdek), Karar Ağacı (DT), "
    "Rastgele Orman (RF), LightGBM ve XGBoost. Her model için eğitim ve tahmin aşamalarında süre, "
    "tepe bellek (RSS) ve enerji ayrı ayrı ölçülmüş; veri boyutu 10.000'den 284.807 örneğe "
    "çıkarılarak ölçeklenme eğrileri elde edilmiş ve log-log eğimler teorik karmaşıklıkla "
    "karşılaştırılmıştır. Çalışmanın katkıları şunlardır: (i) tek çekirdek ve aynı veri bölmeleriyle "
    "adil, 10 tekrarlı ve tekrarlanabilir bir ölçüm protokolü; (ii) teorik ve deneysel ölçeklenme "
    "üslerinin nicel karşılaştırması; (iii) başarım–hesaplama maliyeti ödünleşiminin (trade-off) "
    "Pareto bakış açısıyla tartışılması.",
]

RELATED = [
    "Strubell ve diğ. [10], büyük dil modellerinin eğitiminin enerji ve karbon maliyetini ortaya "
    "koyarak alandaki tartışmayı başlatmıştır. Schwartz ve diğ. [11], verimliliğin doğrulukla "
    "birlikte bir değerlendirme ölçütü olması gerektiğini savunan \"Green AI\" kavramını önermiştir. "
    "Henderson ve diğ. [12] enerji ve karbon ölçümlerinin sistematik raporlanması için bir çerçeve "
    "sunmuş, Lacoste ve diğ. [13] ise donanım, süre ve bölgeye dayalı emisyon tahmin yöntemini "
    "tanımlamıştır. CodeCarbon [18] bu yaklaşımı Intel RAPL [21], NVML veya TDP tabanlı tahminlerle "
    "uygulayan açık kaynak bir araçtır.",
    "Klasik ML modellerinin enerji tüketimini inceleyen çalışmalar daha sınırlıdır. García-Martín ve "
    "diğ. [14], ML'de enerji tahmin yöntemlerini derlemiş ve ölçümün yazılım/donanım katmanlarına "
    "bağlılığını vurgulamıştır. Algoritmaların teorik maliyetleri kendi kaynaklarında verilmiştir: "
    "SVM eğitimi için O(n²)–O(n³) [6], [8], CART karar ağaçları için O(d·n·log n) [15], rastgele "
    "ormanlar için ağaç sayısıyla doğrusal maliyet [5] ve histogram tabanlı gradyan artırmada "
    "(gradient boosting) örnek ve öznitelik sayısıyla doğrusal maliyet [3], [4], [16]. Dengesiz "
    "veride ROC eğrisinin yanıltıcı olabileceği ve PR eğrisinin daha bilgilendirici olduğu [19]'da "
    "gösterilmiştir. Bu çalışma, bu teorik beklentileri aynı donanım ve protokol altında süre, bellek "
    "ve enerji için birlikte sınamaktadır.",
]

THEORY_INTRO = (
    "n eğitim örneği, d öznitelik (burada d = 30), T ağaç sayısı ve I optimizasyon iterasyonu olmak "
    "üzere, modellerin eğitim ve tahmin karmaşıklıkları Tablo I'de özetlenmiştir. Tahmin maliyeti "
    "örnek başınadır; tüm test kümesi için n_test ile çarpılır.")

THEORY_MODELS = [
    "**LR**, L-BFGS [22] ile lojistik kaybı en küçükler. Her iterasyonda gradyan O(n·d), toplam "
    "eğitim O(I·n·d) maliyetlidir. Model yalnızca d+1 katsayı saklar; tahmin O(d)'dir.",
    "**KNN** [9] bir \"tembel\" öğrenicidir. d > 15 olduğunda scikit-learn kaba kuvvet (brute) "
    "araması seçer; eğitim yalnızca verinin saklanmasıdır (O(n·d) bellek). Her sorgu tüm eğitim "
    "örneklerine uzaklık hesabı gerektirir: O(n·d). Bu nedenle tüm test kümesinin maliyeti "
    "O(n_test·n·d), yani n'e göre karesel büyür.",
    "**SVM** (RBF), LIBSVM [7] içindeki SMO tipi ayrıştırma ile çözülür. Eğitim maliyeti C, çekirdek "
    "önbelleği ve veri dağılımına bağlı olarak O(n²·d) ile O(n³) arasındadır [8]. Tahmin, destek "
    "vektörü sayısı n_SV ile doğrusal olan O(n_SV·d) maliyetlidir ve n_SV genellikle n ile büyür.",
    "**DT** (CART [15]), her düğümde öznitelikleri sıralayıp en iyi bölmeyi arar: O(d·n·log n) "
    "(en kötü durumda O(d·n·log² n)). Tahmin, ağaç derinliği kadar karşılaştırmadır.",
    "**RF** [5], önyüklemeli (bootstrap) örneklerle T ağaç eğitir ve her bölmede √d öznitelik dener: "
    "O(T·√d·n·log n). Tahmin O(T·derinlik), model boyutu toplam düğüm sayısıyla orantılıdır.",
    "**LightGBM** [3] ve **XGBoost** [4] histogram tabanlı gradyan artırmadır [16]. Öznitelikler bir "
    "kez B kutuya ayrılır; her ağaçta histogram oluşturma O(n·d), bölme araması O(B·d)'dir. Toplam "
    "eğitim O(T·n·d), tahmin O(T·derinlik)'tir. LightGBM yaprak-öncelikli (leaf-wise), XGBoost ise "
    "derinlik-öncelikli (depth-wise) büyütür.",
]

THEORY_ENERGY = (
    "Föydeki temel ilişkiye göre enerji, ortalama güç ile sürenin çarpımıdır (1). CodeCarbon'un süreç "
    "modu, RAPL bulunmayan işlemcilerde CPU gücünü işlemcinin ısıl tasarım gücü (TDP) ve sürecin CPU "
    "kullanım oranıyla tahmin eder (2). Bu durumda CPU enerjisi, CPU süresiyle doğru orantılıdır (3). "
    "Ölçeklenme üssü k, (4)'teki log-log regresyonla bulunur. k ≈ 1 doğrusal, k ≈ 2 karesel davranışa "
    "karşılık gelir.")

EQUATIONS = [
    "E(n) = P_avg × T(n)",
    "P_CPU ≈ TDP × Δt_CPU / (Δt × N_mantıksal)",
    "E_CPU ≈ (TDP / N_mantıksal) × t_CPU",
    "log T(n) = a + k · log n",
]

METHOD_DATA = (
    "Kaggle'daki \"Credit Card Fraud Detection\" veri seti [1], [20] kullanılmıştır (Tablo II). Veri, "
    "Avrupalı kart sahiplerinin Eylül 2013'te iki gün boyunca yaptığı 284.807 işlemden oluşur; "
    "bunların yalnızca 492'si (%0,172) dolandırıcılıktır. Gizlilik nedeniyle özniteliklerin 28'i "
    "(V1–V28) PCA bileşenidir. Ek olarak işlem zamanı (Time) ve tutarı (Amount) bulunur. Hedef "
    "değişken Class'tır (1: dolandırıcılık). Eksik değer yoktur.")

METHOD_PROTOCOL = [
    "**Veri boyutları ve tekrar:** n ∈ {10.000, 25.000, 50.000, 100.000, 284.807}. Her (model, n) "
    "çifti 10 farklı tohum (seed 0–9) ile koşturulmuş ve sonuçlar ortalama ± standart sapma olarak "
    "raporlanmıştır.",
    "**Bölme ve ön işleme:** Her tohum için sınıf oranını koruyan (stratified) alt örnek alınır ve "
    "%80/%20 eğitim/test bölmesi yapılır. Aynı tohum tüm modellere aynı bölmeyi verir. "
    "StandardScaler yalnızca eğitim kümesine uydurulur (veri sızıntısını önlemek için).",
    "**Adil donanım koşulu:** Tüm modeller tek çekirdekte çalıştırılmıştır (n_jobs=1, ayrıca OpenMP ve "
    "BLAS iş parçacığı sayısı 1). Ön denemelerde bu kısıt olmadan KNN'nin BLAS ve XGBoost'un OpenMP "
    "üzerinden 4–5 çekirdek kullandığı, bunun karşılaştırmayı bozduğu görülmüştür.",
    "**Süreç yalıtımı ve ısınma:** Her (model, n) çifti ayrı bir Python sürecinde koşturulmuştur. "
    "Böylece önceki modellerin bellek kalıntısı RSS ölçümünü etkilemez. Her süreçte kayda geçmeyen "
    "bir ısınma koşusu yapılmıştır.",
    "**Kısa işlemlerin ölçümü:** 1 s'den kısa süren aşamalar, toplam süre en az 1 s olacak şekilde "
    "tekrarlanmış ve süre, CPU süresi ve enerji tekrar sayısına bölünmüştür. Bu yöntem, ölçüm aracının "
    "sabit ek yükünü ve Windows'un 15,6 ms'lik CPU süresi çözünürlüğünü etkisizleştirir.",
    "**Üst sınır:** RBF-SVM, karesel/kübik eğitim maliyeti ve zaman bütçesi nedeniyle n ≤ 50.000 ile "
    "sınırlandırılmıştır. Diğer altı model tüm boyutlarda koşturulmuştur.",
    "**Hiperparametreler:** Modeller scikit-learn [2], LightGBM [3] ve XGBoost [4] gerçeklemeleriyle, "
    "kütüphane varsayılanlarına yakın, sabit hiperparametrelerle "
    "kullanılmıştır (Tablo III). Hiperparametre araması yapılmamıştır; amaç en iyi başarımı değil, "
    "aynı koşullarda maliyet–başarım ilişkisini ölçmektir. Tek istisna, artırma modellerinde "
    "varsayılan ayarların ıraksamasına yol açan sayısal kararsızlığı gidermek için eklenen "
    "max_delta_step = 1'dir (Kısım V-E).",
]

METHOD_MEASURE = [
    "**Zaman:** time.perf_counter ile duvar saati süresi; eğitim (fit) ve tahmin (predict_proba veya "
    "SVM için decision_function) ayrı ayrı ölçülmüştür. Tahmin için örnek başına gecikme de "
    "raporlanmıştır.",
    "**Bellek:** psutil ile 2 ms aralıklarla süreç RSS'i örneklenmiş; aşama süresince görülen tepe "
    "değerin aşama başındaki RSS'e göre artışı (ΔRSS) birincil bellek ölçütü olarak alınmıştır. Model "
    "boyutu, serileştirilmiş (pickle) bayt sayısıyla ölçülmüştür.",
    "**Enerji:** CodeCarbon 3.3.3 [18], süreç modunda ve her aşama için ayrı görev (start_task / "
    "stop_task) olarak kullanılmıştır. AMD Ryzen işlemcide Intel RAPL ve dolayısıyla pyRAPL "
    "kullanılamadığından CPU gücü TDP tabanlı olarak (45 W) tahmin edilmiştir. RAM enerjisi "
    "CodeCarbon'un bellek güç modelinden gelir. Raporlanan enerji CPU ve RAM toplamıdır. Deneylerde "
    "kullanılmayan GPU'nun boştaki tüketimi ayrı kaydedilmiş ve toplama katılmamıştır. Bağımsız bir "
    "çapraz kontrol için (3) ile psutil CPU süresinden ayrıca tahmin yapılmıştır.",
    "**Başarım:** Pozitif (dolandırıcılık) sınıfı için Accuracy, Precision, Recall, F1, ROC-AUC ve "
    "dengesiz veri nedeniyle PR-AUC (average precision) [19].",
]

CONCLUSION_FUTURE = (
    "Gelecek çalışmalarda (i) RAPL veya harici güç ölçer ile doğrudan enerji ölçümü, (ii) çok çekirdekli "
    "ve GPU hızlandırmalı gerçeklemelerin (ör. cuML, XGBoost-GPU) aynı protokolle karşılaştırılması, "
    "(iii) SVM için yaklaşık çekirdek yöntemleri (Nyström, doğrusal SVM) ve KNN için yaklaşık en yakın "
    "komşu indeksleri, (iv) hiperparametre ve sınıf dengesizliği yöntemlerinin (ağırlıklandırma, "
    "örnekleme) maliyet–başarım dengesine etkisi incelenebilir.")

REFS = [
    "A. Dal Pozzolo, O. Caelen, R. A. Johnson, and G. Bontempi, \"Calibrating probability with "
    "undersampling for unbalanced classification,\" in __Proc. IEEE Symp. Series on Computational "
    "Intelligence (SSCI)__, 2015, pp. 159–166.",
    "F. Pedregosa __et al.__, \"Scikit-learn: Machine learning in Python,\" __J. Mach. Learn. Res.__, "
    "vol. 12, pp. 2825–2830, 2011.",
    "G. Ke __et al.__, \"LightGBM: A highly efficient gradient boosting decision tree,\" in __Advances in "
    "Neural Information Processing Systems 30__, 2017, pp. 3146–3154.",
    "T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in __Proc. 22nd ACM SIGKDD "
    "Int. Conf. Knowledge Discovery and Data Mining__, 2016, pp. 785–794.",
    "L. Breiman, \"Random forests,\" __Machine Learning__, vol. 45, no. 1, pp. 5–32, 2001.",
    "C. Cortes and V. Vapnik, \"Support-vector networks,\" __Machine Learning__, vol. 20, no. 3, "
    "pp. 273–297, 1995.",
    "C.-C. Chang and C.-J. Lin, \"LIBSVM: A library for support vector machines,\" __ACM Trans. "
    "Intelligent Systems and Technology__, vol. 2, no. 3, art. 27, 2011.",
    "L. Bottou and C.-J. Lin, \"Support vector machine solvers,\" in __Large Scale Kernel Machines__, "
    "L. Bottou, O. Chapelle, D. DeCoste, and J. Weston, Eds. Cambridge, MA: MIT Press, 2007, "
    "pp. 301–320.",
    "T. Cover and P. Hart, \"Nearest neighbor pattern classification,\" __IEEE Trans. Information "
    "Theory__, vol. 13, no. 1, pp. 21–27, 1967.",
    "E. Strubell, A. Ganesh, and A. McCallum, \"Energy and policy considerations for deep learning in "
    "NLP,\" in __Proc. 57th Annu. Meeting of the Association for Computational Linguistics__, 2019, "
    "pp. 3645–3650.",
    "R. Schwartz, J. Dodge, N. A. Smith, and O. Etzioni, \"Green AI,\" __Communications of the ACM__, "
    "vol. 63, no. 12, pp. 54–63, 2020.",
    "P. Henderson, J. Hu, J. Romoff, E. Brunskill, D. Jurafsky, and J. Pineau, \"Towards the "
    "systematic reporting of the energy and carbon footprints of machine learning,\" __J. Mach. Learn. "
    "Res.__, vol. 21, no. 248, pp. 1–43, 2020.",
    "A. Lacoste, A. Luccioni, V. Schmidt, and T. Dandres, \"Quantifying the carbon emissions of "
    "machine learning,\" arXiv:1910.09700, 2019.",
    "E. García-Martín, C. F. Rodrigues, G. Riley, and H. Grahn, \"Estimation of energy consumption in "
    "machine learning,\" __J. Parallel and Distributed Computing__, vol. 134, pp. 75–88, 2019.",
    "L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, __Classification and Regression "
    "Trees__. Belmont, CA: Wadsworth, 1984.",
    "J. H. Friedman, \"Greedy function approximation: A gradient boosting machine,\" __Annals of "
    "Statistics__, vol. 29, no. 5, pp. 1189–1232, 2001.",
    "D. Patterson __et al.__, \"Carbon emissions and large neural network training,\" "
    "arXiv:2104.10350, 2021.",
    "CodeCarbon contributors, \"CodeCarbon: Estimate and track carbon emissions from your computer,\" "
    "software, v3.3.3. [Online]. Available: https://codecarbon.io",
    "T. Saito and M. Rehmsmeier, \"The precision-recall plot is more informative than the ROC plot "
    "when evaluating binary classifiers on imbalanced datasets,\" __PLoS ONE__, vol. 10, no. 3, "
    "e0118432, 2015.",
    "Machine Learning Group – ULB, \"Credit Card Fraud Detection,\" Kaggle dataset. [Online]. "
    "Available: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
    "H. David, E. Gorbatov, U. R. Hanebutte, R. Khanna, and C. Le, \"RAPL: Memory power estimation "
    "and capping,\" in __Proc. ACM/IEEE Int. Symp. Low-Power Electronics and Design (ISLPED)__, 2010, "
    "pp. 189–194.",
    "D. C. Liu and J. Nocedal, \"On the limited memory BFGS method for large scale optimization,\" "
    "__Mathematical Programming__, vol. 45, pp. 503–528, 1989.",
]
