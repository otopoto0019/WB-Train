"""Per-process CPU and native profiling for mixed rollout jobs."""
import os


def start():
    _profile = None
    directory = os.getenv("WB_WORKER_PROFILE")
    if directory:
        import cProfile
        from multiprocessing.util import Finalize
        from pathlib import Path
        path = Path(directory)
        path.mkdir(exist_ok=True, parents=True)
        from wb.monitoring.native_profile import profile_native
        profile_native(path)
        _profile = cProfile.Profile()
        Finalize(None, _profile.dump_stats, args=(str(path / f"worker-{os.getpid()}.prof"),),
                 exitpriority=10)
    return _profile
