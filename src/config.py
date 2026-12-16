"""Deney yapılandırması: tüm modüller bu sabitleri paylaşır (adil karşılaştırma için tek kaynak)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "creditcard.csv"
DATA_CACHE = ROOT / "data" / "creditcard.npz"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
RAW_CSV = RESULTS / "raw_runs.csv"
QUICK_CSV = RESULTS / "quick_runs.csv"

N_TOTAL = 284_807
SIZES = [10_000, 25_000, 50_000, 100_000, N_TOTAL]
SEEDS = list(range(10))
TEST_SIZE = 0.20

MODELS = ["LogReg", "KNN", "SVM", "DecisionTree", "RandomForest", "LightGBM", "XGBoost"]

# RBF-SVM eğitimi O(n^2)-O(n^3) olduğundan zaman bütçesi için üst sınır.
MAX_N = {"SVM": 50_000}

# Ryzen 5 4600H nominal TDP (W); CodeCarbon da aynı değeri kullanır, çapraz kontrol için.
CPU_TDP_W = 45.0
