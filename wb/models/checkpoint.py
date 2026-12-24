import hashlib
import io
from pathlib import Path

import torch

from wb.models import policy


def expand_candidate_weights(state, model, count):
    """同じexinモデルからの追加学習用。既存のカード詳細の直前にゼロ列を挿入する。"""
    weights = state["net.0.weight"]
    if count == 0 or weights.shape[1] == model.net[0].in_features:
        return
    if weights.shape[1] + count != model.net[0].in_features:
        raise ValueError("候補入力の幅が不一致です。元のexinまたは同じ候補設定の重みを指定してください。")
    tail = 10 * (model.card_embedding.embedding_dim + 3) if hasattr(model, "card_embedding") else 40
    zeros = weights.new_zeros(weights.shape[0], count)
    state["net.0.weight"] = torch.cat((weights[:, :-tail], zeros, weights[:, -tail:]), dim=1)


def save_policy(model, width, path):
    """方策を保存し、価値モデルがある場合はその重みも保存する。"""
    policy_state = {
        f"net.{name}": tensor
        for name, tensor in model.net.state_dict().items()
    }

    from wb.features.schema import schema
    checkpoint = {
        "input_schema_sha256": schema()["sha256"],
        "width": width,
        "hierarchical_fusion": getattr(model, "hierarchical", False),
        "state_dict": policy_state,
    }

    if hasattr(model, "card_embedding"):
        checkpoint["embedding_dim"] = model.card_embedding.embedding_dim
        policy_state["card_embedding.weight"] = model.card_embedding.weight.detach()

    if hasattr(model, "value_net"):
        checkpoint["value_state_dict"] = model.value_net.state_dict()
        checkpoint["context_width"] = model.context_width

    for key in ("state_dict", "value_state_dict"):
        if key in checkpoint:
            checkpoint[key] = {k: v.cpu() for k, v in checkpoint[key].items()}
    torch.save(checkpoint, path)


def load_model(path):
    from wb.paths import checkpoint_path
    path = checkpoint_path(path)
    raw = Path(path).read_bytes()
    data = torch.load(
        io.BytesIO(raw),
        map_location="cpu",
        weights_only=True,
    )

    state = data["state_dict"]

    hidden, linear_width = state["net.0.weight"].shape
    dim = data.get("embedding_dim", 0)

    # Linear層の数から出力層1層を引く
    depth = sum(
        key.startswith("net.") and key.endswith(".weight")
        for key in state
    ) - 1

    if dim:
        model = policy.EmbeddingPolicy(
            data["width"],
            hidden=hidden,
            dim=dim,
            depth=depth,
        )
    else:
        model = policy.Policy(
            linear_width,
            hidden=hidden,
            depth=depth,
        )

    model.load_state_dict(state, strict=True)
    model.hierarchical = data.get("hierarchical_fusion", False)

    print(
        f"{path}: Linear入力={linear_width}, "
        f"隠れ層={hidden}×{depth}, "
        f"埋め込み次元={dim}"
    )

    model.audit_file = Path(path).name
    model.audit_file_sha256 = hashlib.sha256(raw).hexdigest()
    model.audit_schema_sha256 = data.get("input_schema_sha256")
    return model.eval()
