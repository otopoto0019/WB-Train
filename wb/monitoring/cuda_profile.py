"""Bounded Kineto capture for the training process, including side streams."""
import json
from pathlib import Path
from tempfile import mkdtemp

import torch


def union_ms(intervals):
    end = float("-inf")
    duration = 0.
    for left, right in sorted(intervals):
        duration += max(0., right - max(left, end))
        end = max(end, right)
    return duration / 1000.


def summarize(events, games, device):
    complete = [e for e in events if e.get("ph") == "X" and "dur" in e]
    window = next(e for e in complete if e.get("name") == "WB measured updates")
    start = window["ts"]
    end = start + window["dur"]
    spans = {k: [] for k in ("kernel", "gpu_memcpy", "gpu_memset", "h2d", "d2h", "host_sync", "worker_join", "rollout")}
    kernels = {}
    for event in complete:
        cat = event.get("cat", "")
        name = event.get("name", "")
        if name == "WB backward join":
            cat = "worker_join"
        elif name == "WB rollout":
            cat = "rollout"
        elif cat in ("cuda_runtime", "cuda_driver") and "Synchronize" in name:
            cat = "host_sync"
        elif cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        elif int(event.get("args", {}).get("device", device)) != device:
            continue
        left = max(start, event["ts"])
        right = min(end, event["ts"] + event["dur"])
        if right <= left:
            continue
        spans[cat].append((left, right))
        if cat == "gpu_memcpy":
            for key, direction in (("h2d", "htod"), ("d2h", "dtoh")):
                if direction in name.lower():
                    spans[key].append((left, right))
        if cat == "kernel":
            kernels[name] = kernels.get(name, 0.) + (right - left)/1000
    if not kernels:
        raise RuntimeError("No CUDA kernels in trace. Check CUPTI availability and permissions.")
    busy = union_ms(spans["kernel"] + spans["gpu_memcpy"] + spans["gpu_memset"])
    wall = window["dur"]/1000
    return dict(games=games, games_s=1000*games/wall, wall_ms=wall,
                **{key+"_ms": union_ms(v) for key,v in spans.items()},
                busy_ms=busy, gap_ms=max(0., wall-busy), busy_pct=100*busy/wall,
                kernel_count=len(spans["kernel"]), copy_count=len(spans["gpu_memcpy"]),
                top_kernel_sum_ms=sorted(kernels.items(), key=lambda item: -item[1])[:15])


class Capture:
    def __init__(self, device, output, skip, updates, total, run_dir=None):
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("WB_CUDA_PROFILE requires CUDA PyTorch and a GPU")
        if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
            raise RuntimeError("CUDA profiling requires Kineto with CUPTI")
        if skip >= total:
            raise ValueError("WB_CUDA_WARMUP must be smaller than the number of updates")
        self.first = skip
        self.stop = min(total, skip + updates)
        self.device = device
        self.games = 0
        self.profiler = None
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        if run_dir is None:
            self.directory = Path(mkdtemp(prefix=path.stem+"_cuda_", dir=path.parent))
        else:
            self.directory = run_dir / "profiles" / "cuda"
            self.directory.mkdir(parents=True)

    def begin(self, step):
        if step != self.first:
            return
        torch.cuda.synchronize(self.device)
        activity = torch.profiler.ProfilerActivity
        profile = torch.profiler.profile(activities=[activity.CPU, activity.CUDA])
        profile.start()
        self.profiler = profile
        self.marker = torch.profiler.record_function("WB measured updates")
        self.marker.__enter__()

    def region(self, label):
        from contextlib import nullcontext
        return torch.profiler.record_function(label) if self.profiler is not None else nullcontext()

    def close(self):
        if self.profiler is not None:
            profile, self.profiler = self.profiler, None
            try:
                self.marker.__exit__(None, None, None)
            finally:
                profile.stop()

    def finish(self, step, count):
        if self.profiler is None:
            return
        self.games += count
        if step + 1 != self.stop:
            return
        torch.cuda.synchronize(self.device)
        profile = self.profiler
        self.close()
        trace = self.directory / "trace.json"
        profile.export_chrome_trace(str(trace))
        data = json.loads(trace.read_text(encoding="utf-8"))
        index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        result = summarize(data["traceEvents"], self.games, index)
        result.update(gpu=torch.cuda.get_device_name(index), torch_version=str(torch.__version__),
                      warmup_updates=self.first, measured_updates=self.stop-self.first)
        dest = self.directory / "summary.json"
        dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"CUDA計測 {dest}  {result['games_s']:.1f}局/秒 "
              f"転送 {result['gpu_memcpy_ms']:.2f} ms  カーネル {result['kernel_ms']:.2f} ms "
              f"GPU空白 {result['gap_ms']:.2f} ms  CPU同期 {result['host_sync_ms']:.2f} ms",
              flush=True)
