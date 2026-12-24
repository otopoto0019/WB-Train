import csv
import gc
import os
import time
from time import perf_counter

import torch

from wb.common.settings import _setting


class _Monitor:
    """バッチ終了後の同じ位置で測定し、CPU上の数値だけを書き出す。"""
    def __init__(self, args, device):
        from pathlib import Path
        from tempfile import mkdtemp

        self.device = device
        self.cuda = device.type == "cuda"
        self.interval = _setting("WB_VRAM_EVERY", 4)
        self.trim = _setting("WB_TRIM_MIB", 1536)
        self.probe = _setting("WB_PROBE_GAMES", 8192)
        self.save = _setting("WB_SAVE_GAMES", 100000)
        self.rows = self.retries = self.games = 0
        self.directory = None
        self.csv = None
        if hasattr(args, "output") and (self.interval or self.save):
            path = Path(args.output)
            path.parent.mkdir(exist_ok=True, parents=True)
            if getattr(args, "run_dir", None) is None:
                self.directory = Path(mkdtemp(prefix=path.stem + "_run_", dir=path.parent))
                self.csv = self.directory / "memory.csv"
            else:
                self.directory = args.run_dir / "checkpoints"
                self.csv = args.run_dir / "profiles" / "memory.csv"
                self.csv.parent.mkdir(parents=True, exist_ok=True)
            print(f"計測・中間保存先 {self.directory}   PID={os.getpid()}", flush=True)
        if self.interval and self.cuda:
            torch.cuda.reset_peak_memory_stats(device)
            self.retries = torch.cuda.memory_stats(device).get("num_alloc_retries", 0)
        self.at = perf_counter()

    @staticmethod
    def crossed(prev, games, interval):
        return interval > 0 and games // interval > prev // interval

    def checkpoint(self, model, games):
        # 既存の --load / compare.py と同じ形式。書きかけのファイルは公開しない。
        from wb.models.checkpoint import save_policy
        width = model.input_width if hasattr(model, "card_embedding") else model.net[0].in_features
        dest = self.directory / f"weights_{games:08d}.pt"
        temp = dest.with_suffix(".part")
        try:
            save_policy(model, width, temp)
            os.replace(temp, dest)
        except (OSError, RuntimeError) as exc:
            print(f"警告: 中間保存に失敗 {dest} {exc}", flush=True)
        else:
            print(f"中間保存 {dest}", flush=True)

    def report(self, step, prev, games, last, model):
        if self.directory and self.crossed(prev, games, self.save) and not last:
            self.checkpoint(model, games)
        probe = self.cuda and self.crossed(prev, games, self.probe)
        if not self.interval or (step != 1 and step % self.interval and not probe and not last):
            return ""
        now = perf_counter()
        speed = (games - self.games) / max(1e-9, now - self.at)
        self.at, self.games = now, games
        data = dict(time_local=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(),
                    games=games, updates=step, recent_games_s=round(speed, 3),
                    max_rows=self.rows)
        msg = f" | 直近={speed:.2f} 局/秒"
        self.rows = 0
        if self.cuda:
            dev = self.device
            mib = 1024 ** 2
            stats = torch.cuda.memory_stats(dev)
            live = torch.cuda.memory_allocated(dev) / mib
            reserved = torch.cuda.memory_reserved(dev) / mib
            peak = torch.cuda.max_memory_allocated(dev) / mib
            split = stats.get("inactive_split_bytes.all.current", 0) / mib
            retries = stats.get("num_alloc_retries", 0)
            data.update(allocated_MiB=round(live, 3), reserved_MiB=round(reserved, 3),
                        peak_MiB=round(peak, 3), split_MiB=round(split, 3),
                        live_blocks=stats.get("allocation.all.current", ""),
                        retries=retries-self.retries, after_gc_MiB="", after_trim_MiB="")
            msg += (f" | VRAM pid={os.getpid()} games={games} MiB allocated={live:.3f}"
                    f" reserved={reserved:.1f} peak={peak:.1f} split={split:.1f}"
                    f" retries={retries-self.retries} max_rows={data['max_rows']}")
            if probe:
                gc.collect()
                data["after_gc_MiB"] = round(torch.cuda.memory_allocated(dev) / mib, 3)
                msg += f" after_gc={data['after_gc_MiB']}"
            if probe or (self.trim and reserved - live >= self.trim):
                with torch.cuda.device(dev):
                    torch.cuda.empty_cache()
                data["after_trim_MiB"] = round(torch.cuda.memory_reserved(dev) / mib, 3)
                msg += f" after_trim={data['after_trim_MiB']}"
            torch.cuda.reset_peak_memory_stats(dev)
            self.retries = retries
        if self.csv is not None:
            try:
                with self.csv.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(data))
                    if f.tell() == 0:
                        writer.writeheader()
                    writer.writerow(data)
            except OSError as exc:
                print(f"警告: CSV書き込み失敗 {self.csv} {exc}", flush=True)
        return msg
