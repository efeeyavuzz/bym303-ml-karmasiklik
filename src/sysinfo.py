"""Donanım ve yazılım sürümlerini results/system_info.json'a yazar (föy: Donanım raporlama)."""
import json
import platform
import subprocess
from importlib.metadata import version

import psutil

from config import RESULTS

LIBS = ["numpy", "pandas", "scikit-learn", "lightgbm", "xgboost", "codecarbon", "psutil", "matplotlib"]


def _ps(cmd):
    try:
        return subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _gpu():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        return out or "yok"
    except (OSError, subprocess.SubprocessError):
        return "nvidia-smi yok"


def collect():
    return {
        "cpu": _ps("(Get-CimInstance Win32_Processor).Name") or platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
        "gpu": _gpu(),
        "gpu_used_in_experiments": False,
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "libraries": {lib: version(lib) for lib in LIBS},
    }


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    info = collect()
    (RESULTS / "system_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
