import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from measure import make_tracker, measure  # noqa: E402


def test_time_of_sleep():
    _, m = measure(lambda: time.sleep(0.3))
    assert 0.28 < m["time_s"] < 0.36
    assert m["cpu_time_s"] < 0.1  # uyku CPU harcamaz


def test_memory_peak_detects_allocation():
    def alloc():
        a = np.ones(50 * 1024 * 1024 // 8)  # ~50 MB
        time.sleep(0.05)
        return a.sum()

    _, m = measure(alloc)
    assert m["delta_rss_mb"] > 35


def test_energy_positive_for_busy_work():
    tracker = make_tracker()

    def busy():
        x = np.random.default_rng(0).random((800, 800))
        for _ in range(20):
            x = x @ x / 800
        return x

    _, m = measure(busy, tracker=tracker, task_name="busy")
    assert m["energy_j"] > 0
    assert m["energy_est_j"] > 0
    assert m["cpu_time_s"] > 0
