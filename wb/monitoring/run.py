"""Run metadata for the new train.py command. Legacy commands retain their layout."""
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from time import perf_counter

from wb.paths import ROOT, deck_path


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def start(args):
    import torch
    import yaml
    from wb.features.schema import schema
    from wb.training.config import ENV, OPTIONS

    run = args.run_dir
    config = {}
    for section, names in OPTIONS.items():
        values = {k: getattr(args, k) for k in sorted(names) if getattr(args, k) is not None}
        config[section] = json.loads(json.dumps(values, default=str))
    # Do not include the just-created checkpoint as a future output path.
    config["training"].pop("output", None)
    for key in ("p1", "p2"):
        config["self_play"][key] = str(deck_path(getattr(args, key)).resolve())
    config["self_play"]["opponents"] = [str(p.resolve()) for p in args.opponents]
    for section, names in ENV.items():
        config[section] = {k: os.environ[v] for k, v in names.items() if v in os.environ}
    (run / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf8")
    info = dict(commit=revision(), started=datetime.now(timezone.utc).isoformat(),
                torch=str(torch.__version__), cpu=platform.processor() or platform.machine(),
                gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                schema=schema()["sha256"], options=vars(args))
    save(run, info)
    return info, perf_counter()


def save(run, info):
    (run / "metadata.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf8")


def finish(args, record):
    info, begin = record
    seconds = perf_counter() - begin
    info.update(completed=datetime.now(timezone.utc).isoformat(),
                elapsed_s=seconds, games_s=(args.games - args.resumed_games) / seconds)
    save(args.run_dir, info)
