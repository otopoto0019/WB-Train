"""Write per-thread counters exported by the simulator."""
import ctypes as ct
import os
from wb.environment.native_env import lib


def profile_native(directory):
    """Collect inclusive native stages on the worker's simulation thread."""
    if not hasattr(lib, "wb_timing"):
        return
    import csv
    from multiprocessing.util import Finalize
    counters = ct.c_uint64 * 4
    lib.wb_timing.argtypes = [ct.c_int, ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64)]
    lib.wb_timing.restype = None
    lib.wb_timing(1, None, None)

    def save():
        calls, ns = counters(), counters()
        lib.wb_timing(0, calls, ns)
        with (directory / f"native-{os.getpid()}.csv").open("w", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["stage", "calls", "total_ns"])
            writer.writerows(zip(("step", "apply", "legal", "features"), calls, ns))
    Finalize(None, save, exitpriority=11)
