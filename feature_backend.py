"""H2 rollout backend. Snapshot and legacy encoders remain available."""
import os
import torch
import worker_h2

mode = os.environ.get("WB_FEATURES", "auto")
if mode not in ("auto", "python", "cpp"):
    raise ValueError("WB_FEATURES must be auto, python or cpp")
parts = worker_h2.parts
if mode != "python":
    try:
        import _wb_features
    except ModuleNotFoundError as exc:
        if exc.name != "_wb_features" or mode == "cpp":
            raise
    else:
        def parts(state):
            context, moves = _wb_features.parts(state)
            return torch.from_numpy(context), torch.from_numpy(moves)
