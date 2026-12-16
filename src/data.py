"""Veri yükleme, tabakalı alt örnekleme ve train/test bölme."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import DATA_CACHE, DATA_CSV, N_TOTAL, TEST_SIZE

N_FEATURES = 30  # Time, V1..V28, Amount


def load_full():
    """Tüm veri setini (X, y) döndürür; ilk çağrıda CSV'yi okuyup npz önbelleği yazar."""
    if DATA_CACHE.exists():
        d = np.load(DATA_CACHE)
        return d["X"], d["y"]
    if not DATA_CSV.exists():
        raise FileNotFoundError(
            f"{DATA_CSV} yok. İndirin: kaggle datasets download mlg-ulb/creditcardfraud -p data --unzip"
        )
    df = pd.read_csv(DATA_CSV)
    if df.shape != (N_TOTAL, N_FEATURES + 1) or "Class" not in df.columns:
        raise ValueError(f"Beklenmeyen veri biçimi: {df.shape}")
    X = df.drop(columns="Class").to_numpy(dtype=np.float64)
    y = df["Class"].to_numpy(dtype=np.int8)
    np.savez(DATA_CACHE, X=X, y=y)
    return X, y


def subsample(X, y, n, seed):
    """Sınıf oranını koruyan n örneklik alt küme (n tüm veriye eşitse olduğu gibi döner)."""
    if not 0 < n <= len(y):
        raise ValueError(f"n={n} geçersiz (1..{len(y)})")
    if n == len(y):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return Xs, ys


def get_split(X, y, n, seed):
    """Alt örnek + %80/%20 tabakalı bölme + yalnızca train'e fit edilen standardizasyon."""
    Xs, ys = subsample(X, y, n, seed)
    X_tr, X_te, y_tr, y_te = train_test_split(
        Xs, ys, test_size=TEST_SIZE, stratify=ys, random_state=seed
    )
    scaler = StandardScaler().fit(X_tr)
    return scaler.transform(X_tr), scaler.transform(X_te), y_tr, y_te
