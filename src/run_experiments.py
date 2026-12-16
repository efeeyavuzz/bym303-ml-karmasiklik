"""Deney ızgarasını (model x n x seed) koşturur; kesilirse kaldığı yerden devam eder.

Kullanım:
  python run_experiments.py           # tam ızgara -> results/raw_runs.csv
  python run_experiments.py --quick   # duman testi -> results/quick_runs.csv
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from config import MAX_N, MODELS, QUICK_CSV, RAW_CSV, RESULTS, SEEDS, SIZES

WORKER = Path(__file__).resolve().parent / "worker.py"


def done_seeds(path, model, n):
    if not Path(path).exists():
        return set()
    df = pd.read_csv(path, usecols=["model", "n", "seed"])
    return set(df[(df.model == model) & (df.n == n)].seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()

    sizes, seeds, out = (([5_000], [0, 1], QUICK_CSV) if a.quick else (SIZES, SEEDS, RAW_CSV))
    RESULTS.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for n in sizes:
        for model in a.models:
            if n > MAX_N.get(model, n):
                print(f"[atla] {model} n={n} > üst sınır {MAX_N[model]}")
                continue
            todo = [s for s in seeds if s not in done_seeds(out, model, n)]
            if not todo:
                continue
            t0 = time.time()
            cmd = [sys.executable, str(WORKER), "--model", model, "--n", str(n),
                   "--seeds", *map(str, todo), "--out", str(out)]
            r = subprocess.run(cmd, cwd=WORKER.parent)
            status = "ok" if r.returncode == 0 else f"HATA rc={r.returncode}"
            print(f"[{status}] {model} n={n} {len(todo)} seed {time.time() - t0:.0f}s "
                  f"(toplam {(time.time() - t_start) / 60:.1f} dk)", flush=True)
    print("Bitti.")


if __name__ == "__main__":
    main()
