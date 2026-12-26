import hashlib
import io
from pathlib import Path

import torch

from wb.models import policy
from wb.environment.python_env import HISTORY_SIZE, VOCAB


def upgrade_rotation_weights(state):
    """Keep old H2 weights for retained IDs, zero new cards and their history counts."""
    key = "card_embedding.weight"
    if key not in state or state[key].shape[0] != HISTORY_SIZE:
        return
    new = [n for i, n in VOCAB.items() if n < HISTORY_SIZE and
           (i // 100000 == 111 or i in {10221120, 90001120, 90001130, 90001140,
                                         90032110, 90054110, 90054120, 90064220, 90074120, 90074130})]
    state[key] = torch.nn.functional.pad(state[key], (0, 0, 0, len(VOCAB)+1-HISTORY_SIZE))
    state[key][new] = 0
    for name in ("net.0.weight", "value_net.0.weight"):
        if name in state:
            state[name][:, [415+n for n in new]] = 0

    # The bundled checkpoints have one hidden value layer. The two
    # additional ReLU layers are identities on its nonnegative output.
    last = state.get("value_net.2.weight")
    if last is not None and last.shape == (1, 64) and "value_net.4.weight" not in state:
        state["value_net.6.weight"] = last
        state["value_net.6.bias"] = state["value_net.2.bias"]
        for layer in (2, 4):
            state[f"value_net.{layer}.weight"] = torch.eye(64, dtype=last.dtype, device=last.device)
            state[f"value_net.{layer}.bias"] = last.new_zeros(64)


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

    if hasattr(model, "fusion_count"):
        checkpoint["fusion_count"] = True
        policy_state.update({f"fusion_count.{k}": v for k, v in model.fusion_count.state_dict().items()})

    if hasattr(model, "cards"):
        checkpoint["card_encoder"] = model.cards.mode
        checkpoint["card_table_sha256"] = model.cards.table_sha256
        policy_state.update({f"cards.{k}": v for k, v in model.cards.state_dict().items()})

    if hasattr(model, "value_net"):
        checkpoint["value_state_dict"] = model.value_net.state_dict()
        checkpoint["context_width"] = model.context_width

    for key in ("state_dict", "value_state_dict"):
        if key in checkpoint:
            checkpoint[key] = {k: v.cpu() for k, v in checkpoint[key].items()}
    torch.save(checkpoint, path)


def restore_encoder(model, data):
    from wb.models.cards import attach
    if data.get("fusion_count"):
        from wb.models.count import attach_count
        attach_count(model)
    if "card_encoder" in data:
        attach(model, data["card_encoder"])
        if data["card_table_sha256"] != model.cards.table_sha256:
            raise ValueError("カードの印刷情報または語彙が保存時と異なります")


def load_model(path, *, with_value=False):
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

    if with_value:
        from wb.models.value import init_value_net
        if "value_state_dict" not in data:
            raise ValueError(f"価値モデルが保存されていません: {path}")
        init_value_net(model, data["context_width"])
        state.update({f"value_net.{k}": v for k, v in data["value_state_dict"].items()})
    restore_encoder(model, data)
    upgrade_rotation_weights(state)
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
