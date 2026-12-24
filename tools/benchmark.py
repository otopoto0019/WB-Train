"""Run the benchmark preset with optional CLI overrides."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    raise SystemExit(subprocess.call([sys.executable, str(root / "train.py"), "--config",
                                      str(root / "configs/benchmark.yaml"), *sys.argv[1:]]))
