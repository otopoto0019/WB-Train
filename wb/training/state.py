"""Batch-boundary checkpoints for train.py. Inference checkpoints remain independent."""
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch

from wb.features.schema import PHASE_ONE, PHASE_TWO, compatible, schema
from wb.paths import deck_path

FORMAT = "wb-mixed-v1"


def read(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("再開用の状態ファイルを指定してください。重みだけの復元は --load を使用します")
    if not compatible(data["schema"], legacy=True):
        raise ValueError("入力スキーマまたはカード語彙が保存時と異なります")
    if data["schema"] == PHASE_ONE:
        data["contract"].update(card_encoder="off", lethal_sha256=None, lethal_coef=1.0, lethal_batch=32)
    if data["schema"] in (PHASE_ONE, PHASE_TWO):
        from wb.training.experiments import DEFAULTS
        data["contract"].update(DEFAULTS)
    data["contract"].setdefault("fusion_count", False)
    data["contract"].setdefault("search_sha256", None)
    data["contract"].setdefault("search_batch", 32)
    data["contract"].setdefault("search_coef", .5)
    return data


def contract(args):
    from wb.environment.native_env import lib
    from wb.training.config import OPTIONS

    options = {key: getattr(args, key) for section in OPTIONS.values() for key in section
               if key not in ("search_data", "lethal_data", "games", "output", "load", "state_every", "opponents", "p1", "p2")}
    options["search_sha256"] = (hashlib.sha256(args.search_data.read_bytes()).hexdigest()
                                if args.search_data else None)
    options["lethal_sha256"] = (hashlib.sha256(args.lethal_data.read_bytes()).hexdigest()
                                if args.lethal_data else None)
    files = [deck_path(args.p1), deck_path(args.p2), *args.opponents]
    options["files"] = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files]
    options["engine"] = "cpp" if lib else "python"
    options["logging"] = args.log is not None
    options["environment"] = environment()
    return options


def environment():
    # Only settings affecting sampling, gradients, or the simulation backend.
    names = ("INFERENCE", "FEATURES", "CPU_SAMPLE", "DIRECT_ROWS", "GROUP_MATCHES",
             "ACTIVE_GAMES", "OVERLAP", "PREFETCH", "PRECISION", "MAX_ROWS", "PACK_WEIGHTS",
             "SPARSE_HISTORY", "SHARE_FUSION", "FLAT_LOSS", "FUSED_ADAM", "SPARSE_TRANSFER",
             "SCRIPT_MLP", "NATIVE_PREPARE")
    return {"WB_" + k: os.environ["WB_" + k] for k in names if "WB_" + k in os.environ}


def get_rng(device):
    method, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(method, keys.tolist(), pos, has_gauss, cached),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def set_rng(rng, device):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["cpu"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"], device)


class TrainingState:
    def __init__(self, args, model, optimizer, plan, results):
        import yaml
        self.model, self.optimizer = model, optimizer
        self.plan, self.results = plan, results
        self.device = next(model.parameters()).device
        self.contract = contract(args)
        self.directory = args.run_dir / "checkpoints"
        self.config = yaml.safe_load((args.run_dir / "config.yaml").read_text(encoding="utf8"))
        self.config["training"].pop("load", None)
        self.config["model"]["hierarchical_fusion"] = model.hierarchical
        self.contract["hierarchical_fusion"] = model.hierarchical
        self.interval = args.state_every
        self.games = self.updates = 0
        self.beta = args.entropy_coef
        if args.resume:
            saved = read(args.resume)
            diff = [k for k, v in self.contract.items() if saved["contract"].get(k) != v]
            if diff:
                raise ValueError("再開条件が異なります: " + ", ".join(diff))
            self.games, self.updates = saved["games"], saved["updates"]
            if args.games <= self.games:
                raise ValueError(f"--games は保存済みの {self.games} 局を超える累計局数にしてください")
            if saved["schedule"]["position"] != self.games:
                raise ValueError("保存済みの対戦相手の抽選位置と累計局数が一致しません")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            self.beta = saved["entropy_coef"]
            plan.load_state_dict(saved["schedule"])
            results.update(saved["results"])
            # Opponent initialization consumes RNG. Restore only after it has finished.
            set_rng(saved["rng"], self.device)
            print(f"学習再開 {self.games}局 / {self.updates}更新 beta={self.beta:.8g}")

    def advance(self, games, beta, updates, last):
        previous = self.games
        self.games, self.beta = games, beta
        self.updates = updates
        if not last and not (self.interval and previous // self.interval < games // self.interval):
            return
        data = dict(format=FORMAT, schema=schema()["sha256"], config=self.config,
                    contract=self.contract, games=games, updates=self.updates,
                    model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                    entropy_coef=beta, rng=get_rng(self.device),
                    schedule=self.plan.state_dict(), results=dict(self.results))
        name = "resume.pt" if last else f"resume_{games:08d}.pt"
        path = self.directory / name
        temp = path.with_suffix(".part")
        try:
            torch.save(data, temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        print(f"再開用状態 {path}", flush=True)
