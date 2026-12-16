"""Tek (model, n) için verilen seed'leri ayrı bir süreçte koşturur; her koşuyu CSV'ye ekler.

Her (model, n) çifti için yeni süreç: önceki modellerin bellek kalıntısı RSS ölçümünü kirletmesin.
"""
import os

# Tek çekirdek: OpenMP/BLAS havuzları numpy/sklearn import edilmeden önce 1'e sabitlenir,
# aksi halde KNN (BLAS) ve XGBoost (OpenMP) n_jobs=1'e rağmen tüm çekirdekleri kullanır.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,  # noqa: E402
                             precision_score, recall_score, roc_auc_score)
from threadpoolctl import threadpool_limits  # noqa: E402

from data import get_split, load_full  # noqa: E402
from measure import make_tracker, measure  # noqa: E402
from models import build, complexity_note, infer, model_size_bytes, param_count  # noqa: E402

threadpool_limits(1)

MIN_TIME = 1.0  # s; daha kısa aşamalar tekrarlanarak ölçülür (measure.measure)
PHASE_KEYS = ["reps", "time_s", "cpu_s", "peak_rss_mb", "delta_rss_mb", "energy_j",
              "cpu_energy_j", "ram_energy_j", "gpu_idle_energy_j", "energy_est_j"]
FIELDS = [
    "model", "n", "seed", "n_train", "n_test", "n_pos_test",
    *[f"fit_{k}" for k in PHASE_KEYS],
    *[f"inf_{k}" for k in PHASE_KEYS],
    "inf_latency_us",
    "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc",
    "model_bytes", "param_count", "complexity_note",
]


def _phase(prefix, m):
    m = dict(m, cpu_s=m["cpu_time_s"])
    return {f"{prefix}_{k}": m.get(k, np.nan) for k in PHASE_KEYS}


def run_one(name, n, seed, X, y, tracker):
    X_tr, X_te, y_tr, y_te = get_split(X, y, n, seed)
    model = build(name, seed)
    _, fm = measure(lambda: model.fit(X_tr, y_tr), tracker, f"fit_{name}_{n}_{seed}", MIN_TIME)
    (scores, pred), im = measure(lambda: infer(model, X_te), tracker,
                                 f"inf_{name}_{n}_{seed}", MIN_TIME)
    row = {"model": name, "n": n, "seed": seed, "n_train": len(y_tr), "n_test": len(y_te),
           "n_pos_test": int(y_te.sum())}
    row.update(_phase("fit", fm))
    row.update(_phase("inf", im))
    row["inf_latency_us"] = im["time_s"] / len(y_te) * 1e6
    row.update({
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred, zero_division=0),
        "f1": f1_score(y_te, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_te, scores),
        "pr_auc": average_precision_score(y_te, scores),
        "model_bytes": model_size_bytes(model),
        "param_count": param_count(model),
        "complexity_note": complexity_note(model),
    })
    return row


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    X, y = load_full()
    tracker = make_tracker()
    # Isınma (kaydedilmez): import, önbellek ve ilk tahsis maliyetleri ilk seed'i bozmasın.
    run_one(a.model, 2_000, 999, X, y, tracker)
    for seed in a.seeds:
        row = run_one(a.model, a.n, seed, X, y, tracker)
        append_row(a.out, row)
        print(f"{a.model:12s} n={a.n:>7d} seed={seed} fit={row['fit_time_s']:.3f}s "
              f"inf={row['inf_time_s']:.3f}s f1={row['f1']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
