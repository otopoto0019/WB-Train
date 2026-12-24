"""H2 rollout backend. Snapshot and legacy encoders remain available."""
import os
import torch
import wb.features.h2.worker as worker_h2
from wb.environment.native_env import BinaryFeatures

mode = os.environ.get("WB_FEATURES", "auto")
if mode not in ("auto", "python", "cpp"):
    raise ValueError("WB_FEATURES must be auto, python or cpp")

def direct(state):
    return isinstance(state.observation, (BinaryFeatures, worker_h2.LiveView))


def parts(state):
    obs = state.observation
    if isinstance(obs, BinaryFeatures):
        return torch.from_numpy(obs.context), torch.from_numpy(obs.moves)
    if mode != "python":
        try:
            import _wb_features
        except ModuleNotFoundError as exc:
            if exc.name != "_wb_features" or mode == "cpp":
                raise
        else:
            context, moves = _wb_features.parts(state)
            return torch.from_numpy(context), torch.from_numpy(moves)
    return worker_h2.parts(state)
