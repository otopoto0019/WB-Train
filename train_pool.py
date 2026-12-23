"""Windows向け実験I。引数は train_policy.py と共通。指定した引数が既定値より優先。"""
import sys
from multiprocessing import freeze_support
from pathlib import Path

import train_policy

PT = Path(__file__).resolve().parent / "pt"
BASE = "policy1000000_I_G_3l"
SUFFIXES = ("", "_repo2")


def options(argv):
    flags = {s.partition("=")[0] for s in argv}
    defaults = {
        "--games": 500000, "--device": "cuda", "--workers": 6,
        "--batch-size": 32, "--train-chunk": 512, "--seed": 0,
        "--depth": 2, "--candidate-features": "h2",
        "--policy-clip": 10, "--value-clip": 50,
        "--entropy-coef": 0.01, "--target-entropy": 0.3,
        "--self-rate": 0.5, "--opponent-action": "argmax",
        "--output": PT / "policy_I_pool.pt",
    }
    args = ["--card-embedding", "--value-baseline"]
    for key, value in defaults.items():
        if key not in flags:
            args.extend([key, str(value)])
    if "--opponents" not in flags:
        args.extend(["--opponents", *(str(PT / (BASE + tag + ".pt")) for tag in SUFFIXES)])
    return args + argv


if __name__ == "__main__":
    freeze_support()
    sys.argv[1:] = options(sys.argv[1:])
    train_policy.main()
