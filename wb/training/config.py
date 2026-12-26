"""Translate mixed-training presets before importing the simulator or Torch."""
import os
from pathlib import Path

ENV = {
    "simulator": {"backend": "WB_SIMULATOR", "direct_rows": "WB_DIRECT_ROWS"},
    "performance": {key: "WB_" + key.upper() for key in (
        "overlap", "cpu_sample", "prefetch", "sparse_transfer", "active_games",
        "pack_weights", "copy_stream", "flat_loss", "inference", "fused_adam",
    )},
    "monitoring": {"cuda_profile": "WB_CUDA_PROFILE", "cuda_warmup": "WB_CUDA_WARMUP",
                   "memory_interval": "WB_VRAM_EVERY", "worker_profile": "WB_WORKER_PROFILE"},
}
OPTIONS = {
    "training": {"algorithm", "gae_lambda", "ppo_clip", "ppo_epochs", "value_metrics",
                 "games", "device", "workers", "batch_size", "train_chunk", "seed", "lr",
                 "rollout_jobs", "entropy_coef", "entropy_lr", "entropy_min", "entropy_max",
                 "search_data", "search_batch", "search_coef",
                 "lethal_data", "lethal_coef", "lethal_batch", "state_every", "target_entropy", "policy_clip", "value_clip", "load", "output"},
    "model": {"fusion_count", "card_encoder", "depth", "hidden", "candidate_features", "hierarchical_fusion"},
    "self_play": {"opponent_sampling", "pfsp_uniform", "self_rate", "opponent_action", "p1", "p2", "opponents"},
}


def resolve(paths, argv, *, base=None):
    import yaml
    options, environment = {}, {}
    for path in [None, *paths]:
        data = (base or {}) if path is None else yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping")
        for section, settings in data.items():
            if section not in ENV and section not in OPTIONS or not isinstance(settings, dict):
                raise ValueError(f"{path}: invalid section {section}")
            for key, value in settings.items():
                if key in ENV.get(section, {}):
                    if not isinstance(value, (str, int)):
                        raise ValueError(f"{path}: invalid {key}")
                    environment[ENV[section][key]] = str(int(value) if isinstance(value, bool) else value)
                elif key in OPTIONS.get(section, set()):
                    options[key] = value
                else:
                    raise ValueError(f"{path}: unknown option {section}.{key}")
    flags = {arg.partition("=")[0] for arg in argv}
    extra = []
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if flag in flags:
            continue
        if key in ("hierarchical_fusion", "fusion_count", "value_metrics"):
            if not isinstance(value, bool):
                raise ValueError(f"{key} requires a boolean")
            if value:
                extra.append(flag)
        elif key == "opponents":
            if not isinstance(value, list) or not value or not all(isinstance(p,str) for p in value):
                raise ValueError("opponents requires a list of paths")
            extra.extend([flag, *value])
        elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
            extra.append(f"{flag}={value}")
        else:
            raise ValueError(f"invalid value for {key}")
    for key, value in environment.items():
        os.environ.setdefault(key, value)
    return extra + argv
