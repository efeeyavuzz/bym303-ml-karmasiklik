import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import N_TOTAL  # noqa: E402
from data import get_split, load_full, subsample  # noqa: E402


@pytest.fixture(scope="module")
def full():
    return load_full()


def test_shape_and_labels(full):
    X, y = full
    assert X.shape == (N_TOTAL, 30)
    assert set(np.unique(y)) == {0, 1}
    assert y.sum() == 492  # veri setinin bilinen dolandırıcılık sayısı


def test_subsample_keeps_class_ratio(full):
    X, y = full
    Xs, ys = subsample(X, y, 50_000, seed=0)
    assert len(ys) == 50_000
    assert abs(ys.mean() - y.mean()) < 1e-4


def test_split_is_deterministic_and_scaled(full):
    X, y = full
    a = get_split(X, y, 10_000, seed=3)
    b = get_split(X, y, 10_000, seed=3)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    X_tr, X_te, y_tr, y_te = a
    assert len(y_tr) == 8_000 and len(y_te) == 2_000
    np.testing.assert_allclose(X_tr.mean(axis=0), 0, atol=1e-8)
    assert y_te.sum() >= 1


def test_invalid_n_rejected(full):
    X, y = full
    with pytest.raises(ValueError):
        subsample(X, y, 0, seed=0)
