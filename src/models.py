"""Sabit hiperparametreli model fabrikası, tek tip inference ve model büyüklüğü ölçüleri.

Tüm modeller n_jobs=1 ile tek çekirdekte çalışır: paralellik farkı karşılaştırmayı bozmasın.
"""
import pickle

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Aşırı dengesiz veride (%0,17 pozitif) Hessian p(1-p) çok küçük olduğundan Newton adımı
# büyük yaprak ağırlıkları üretip ıraksıyor (varsayılanla n=100k'da PR-AUC≈0,002; bkz.
# results/raw_runs_boosting_default.csv). XGBoost belgelerinin dengesiz lojistik kayıp için
# önerdiği yaprak çıktı sınırı uygulanır; karmaşıklığı değiştirmez.
MAX_DELTA_STEP = 1

HYPERPARAMS = {
    "LogReg": "solver=lbfgs, C=1.0, max_iter=1000",
    "KNN": "k=5, metric=euclidean, algorithm=auto",
    "SVM": "kernel=RBF, C=1.0, gamma=scale, cache=500MB",
    "DecisionTree": "criterion=gini, max_depth=None",
    "RandomForest": "T=100, max_features=sqrt, max_depth=None",
    "LightGBM": "T=100, num_leaves=31, lr=0.1, max_delta_step=1",
    "XGBoost": "T=100, max_depth=6, lr=0.3, hist, max_delta_step=1",
}


def build(name, seed):
    if name == "LogReg":
        return LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=1)
    if name == "SVM":
        return SVC(kernel="rbf", C=1.0, gamma="scale", cache_size=500, random_state=seed)
    if name == "DecisionTree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed)
    if name == "LightGBM":
        return LGBMClassifier(n_estimators=100, num_leaves=31, n_jobs=1, random_state=seed, verbose=-1,
                              max_delta_step=MAX_DELTA_STEP)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=100, max_depth=6, tree_method="hist", n_jobs=1,
                             random_state=seed, eval_metric="logloss",
                             max_delta_step=MAX_DELTA_STEP)
    raise ValueError(f"Bilinmeyen model: {name}")


def infer(model, X):
    """Tek inference çağrısı: (sürekli skor, 0/1 tahmin). Etiketler skordan türetilir."""
    if isinstance(model, SVC):
        s = model.decision_function(X)
        return s, (s > 0).astype(np.int8)
    p = model.predict_proba(X)[:, 1]
    return p, (p > 0.5).astype(np.int8)


def model_size_bytes(model):
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def param_count(model):
    """Modelin sakladığı öğrenilmiş/saklanan sayı adedi (yaklaşık 'parametre sayısı')."""
    if isinstance(model, LogisticRegression):
        return int(model.coef_.size + model.intercept_.size)
    if isinstance(model, KNeighborsClassifier):
        return int(model.n_samples_fit_ * model.n_features_in_)  # tüm eğitim verisi saklanır
    if isinstance(model, SVC):
        return int(model.support_vectors_.size + model.dual_coef_.size + 1)
    if isinstance(model, DecisionTreeClassifier):
        return int(model.tree_.node_count)
    if isinstance(model, RandomForestClassifier):
        return int(sum(e.tree_.node_count for e in model.estimators_))
    if isinstance(model, LGBMClassifier):
        d = model.booster_.dump_model()
        return int(sum(2 * t["num_leaves"] - 1 for t in d["tree_info"]))
    if isinstance(model, XGBClassifier):
        return int(len(model.get_booster().trees_to_dataframe()))
    return -1


def complexity_note(model):
    """Ağaç derinliği / destek vektörü gibi teorik yorum için ek bilgi."""
    if isinstance(model, SVC):
        return int(model.support_vectors_.shape[0])
    if isinstance(model, DecisionTreeClassifier):
        return int(model.get_depth())
    if isinstance(model, RandomForestClassifier):
        return float(np.mean([e.get_depth() for e in model.estimators_]))
    if isinstance(model, LogisticRegression):
        return int(model.n_iter_.max())
    return np.nan
