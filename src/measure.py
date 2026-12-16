"""Zaman, tepe bellek, CPU süresi ve enerji ölçümü.

- Zaman: time.perf_counter (duvar saati).
- Bellek: psutil ile 2 ms aralıklı RSS örneklemesi -> aşamanın tepe RSS'i ve başlangıca göre artışı.
- Enerji: CodeCarbon (process modu) start_task/stop_task ile aşama bazında; ayrıca
  E ~= (TDP / çekirdek sayısı) x CPU süresi bağıntısıyla bağımsız çapraz tahmin.
"""
import gc
import threading
import time

import psutil

from config import CPU_TDP_W

_PROC = psutil.Process()
_N_LOGICAL = psutil.cpu_count(logical=True)
MB = 1024 * 1024


class PeakRSSSampler(threading.Thread):
    """Arka planda süreç RSS'ini örnekleyip en yüksek değeri tutar."""

    def __init__(self, interval=0.002):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = _PROC.memory_info().rss
        self._stop_evt = threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            rss = _PROC.memory_info().rss
            if rss > self.peak:
                self.peak = rss
            time.sleep(self.interval)

    def stop(self):
        self._stop_evt.set()
        self.join()
        self.peak = max(self.peak, _PROC.memory_info().rss)
        return self.peak


def _cpu_seconds():
    t = _PROC.cpu_times()
    return t.user + t.system


def _timed(fn, reps, tracker, task_name):
    if tracker is not None:
        tracker.start_task(task_name)
    cpu0 = _cpu_seconds()
    t0 = time.perf_counter()
    for _ in range(reps):
        out = fn()
    t1 = time.perf_counter()
    cpu1 = _cpu_seconds()
    ed = tracker.stop_task() if tracker is not None else None
    return out, t1 - t0, max(cpu1 - cpu0, 0.0), ed


def measure(fn, tracker=None, task_name="task", min_time=0.0):
    """fn()'i çalıştırır; (sonuç, metrik sözlüğü) döndürür.

    Tek çağrı min_time'dan kısaysa ölçüm, toplam süre >= min_time olacak kadar tekrarlanır ve
    zaman/CPU/enerji tekrar sayısına bölünür: ölçüm aracının sabit ek yükü ve Windows'un
    15,6 ms CPU-süresi çözünürlüğü kısa işlemleri bozmasın. Bellek tepesi tüm çağrılardan alınır.
    """
    gc.collect()
    base_rss = _PROC.memory_info().rss
    sampler = PeakRSSSampler()
    sampler.start()
    out, wall, cpu_s, ed = _timed(fn, 1, tracker, task_name)
    reps = 1
    if wall < min_time:
        reps = int(min_time / max(wall, 1e-6)) + 1
        out, wall, cpu_s, ed = _timed(fn, reps, tracker, task_name + "_rep")
    peak = sampler.stop()

    m = {
        "reps": reps,
        "time_s": wall / reps,
        "cpu_time_s": cpu_s / reps,
        "peak_rss_mb": peak / MB,
        "delta_rss_mb": max(peak - base_rss, 0) / MB,
        # Bağımsız tahmin: E = P_avg x T, P_avg = TDP x (CPU süresi / (T x çekirdek))
        "energy_est_j": CPU_TDP_W * cpu_s / reps / _N_LOGICAL,
    }
    if ed is not None:
        kwh_to_j = 3.6e6 / reps
        m["cpu_energy_j"] = ed.cpu_energy * kwh_to_j
        m["ram_energy_j"] = ed.ram_energy * kwh_to_j
        m["gpu_idle_energy_j"] = ed.gpu_energy * kwh_to_j  # GPU kullanılmadı; ayrı tutulur
        m["energy_j"] = m["cpu_energy_j"] + m["ram_energy_j"]
    return out, m


def make_tracker():
    """Çevrimdışı, süreç düzeyinde CodeCarbon izleyicisi (dosya yazmaz)."""
    from codecarbon import OfflineEmissionsTracker

    return OfflineEmissionsTracker(
        country_iso_code="TUR",
        tracking_mode="process",
        measure_power_secs=1,
        log_level="error",
        output_methods=[],
        allow_multiple_runs=True,
    )
