"""Summarize trusted local cProfile results from WB_WORKER_PROFILE."""
import argparse
import pstats
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    files = sorted(args.directory.glob("worker-*.prof"))
    if not files:
        parser.error("no worker profiles found")
    pstats.Stats(*map(str, files)).strip_dirs().sort_stats("cumulative").print_stats(args.limit)


if __name__ == "__main__":
    main()
