"""Mixed self-play with optional YAML presets and a separate directory per run."""
import argparse
import os
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path
import yaml
from tempfile import mkdtemp

from wb.paths import RUNS
from wb.training.config import resolve


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", type=Path, action="append", default=[])
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    parser.add_argument("--resume", type=Path)
    settings, rest = parser.parse_known_args()
    if "-h" in rest or "--help" in rest:
        print("train.py [--config FILE ...] [--runs-dir DIR] [training options]")
    try:
        base = {}
        logging = False
        if settings.resume:
            from wb.training.state import read
            saved = read(settings.resume)
            base = saved["config"]
            logging = saved["contract"]["logging"]
            for key, value in saved["contract"]["environment"].items():
                os.environ.setdefault(key, value)
            del saved
        argv = resolve(settings.config, rest, base=base)
    except (ValueError, OSError, yaml.YAMLError, RuntimeError) as exc:
        parser.error(str(exc))
    # Import only after config has selected the simulation backend.
    from wb.training import cli, pool
    if "-h" in rest or "--help" in rest:
        cli.main(["--help"])
        return
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=settings.runs_dir))
    (run / "checkpoints").mkdir()
    if not any(arg.partition("=")[0] == "--output" for arg in argv):
        argv.extend(["--output", str(run / "checkpoints" / "final.pt")])
    print(f"Run: {run}", flush=True)
    if settings.resume:
        argv.extend(["--resume", str(settings.resume.resolve())])
        if logging and not any(arg.partition("=")[0] == "--log" for arg in argv):
            argv.extend(["--log", str(run / "play.log")])
    cli.main(pool.options(argv), run_dir=run)


if __name__ == "__main__":
    freeze_support()
    main()
