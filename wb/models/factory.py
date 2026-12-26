"""Construct the policy, restore optional weights and validate the input layout."""
import torch

from wb.environment.python_env import encode_model_input
from wb.features.action import EXTRA_WIDTH
from wb.features.encoder import history_features, inputs
from wb.models.cards import attach
from wb.models.checkpoint import expand_candidate_weights, restore_encoder, upgrade_rotation_weights
from wb.models.policy import EmbeddingPolicy, Policy
from wb.models.value import EmbeddingPolicyWithBaseline, PolicyWithBaseline


def create_model(first, args, parser):
    width = inputs(first).shape[1]
    if args.candidate_features != "off":
        width += EXTRA_WIDTH[args.candidate_features]
        print(f"候補情報={args.candidate_features}, API入力={width}")

    if args.value_baseline:
        state, history = encode_model_input(first)
        context_width = len(state) + len(history_features(history))
        if args.card_embedding:
            model = EmbeddingPolicyWithBaseline(width, context_width, hidden=args.hidden, dim=8, depth=args.depth)
            print(f"埋め込み＋価値モデル: API入力={width}, "
                  f"Linear入力={model.net[0].in_features}, 価値入力={context_width}, "
                  f"埋め込み次元={model.card_embedding.embedding_dim}")
        else:
            model = PolicyWithBaseline(width, context_width, hidden=args.hidden, depth=args.depth)
            print(f"価値モデルあり: 方策入力={width}, 価値入力={context_width}")

    elif args.card_embedding:
        model = EmbeddingPolicy(width, hidden=args.hidden, dim=8, depth=args.depth)
        print(
            f"埋め込み版: API入力={width}, "
            f"Linear入力={model.net[0].in_features}, "
            f"埋め込み次元={model.card_embedding.embedding_dim}"
        )

    else:
        model = Policy(width, hidden=args.hidden, depth=args.depth)
        print(f"従来版: 方策入力={width}")

    checkpoint = {}
    mode = getattr(args, "card_encoder", None)
    if args.load is not None:
        checkpoint = torch.load(args.load, map_location="cpu", weights_only=True)
        if "state_dict" in checkpoint:
            # save_policy() は方策と価値を別の辞書に保存する。
            state = dict(checkpoint["state_dict"])
            state.update({f"value_net.{k}": v
                          for k, v in checkpoint.get("value_state_dict", {}).items()})
        else:
            # 生の state_dict を保存した従来ファイルにも対応する。
            state = checkpoint
        restore_encoder(model, checkpoint)
        if hasattr(model, "cards"):
            mode = mode or model.cards.mode
            if mode != model.cards.mode and (model.cards.mode, mode) not in (
                    ("static", "shared"), ("static", "transformer"), ("shared", "transformer")):
                parser.error("指定したカードエンコーダーと保存済みモデルが一致しません")
        upgrade_rotation_weights(state)
        expand_candidate_weights(state, model, EXTRA_WIDTH[args.candidate_features])
        model.load_state_dict(state, strict=True)

    args.card_encoder = mode or "off"
    if args.card_encoder != checkpoint.get("card_encoder", "off"):
        attach(model, mode, migrate=args.load is not None)
    if hasattr(model, "cards"):
        print(f"カードエンコーダー={model.cards.mode}")
    args.fusion_count = getattr(args, "fusion_count", False) or hasattr(model, "fusion_count")
    if args.fusion_count or args.hierarchical_fusion or checkpoint.get("hierarchical_fusion", False):
        if not args.card_embedding or width != 1288:
            parser.error("hierarchical fusion requires H2 with card embedding")
        args.hierarchical_fusion = model.hierarchical = True
        if args.fusion_count and not hasattr(model, "fusion_count"):
            from wb.models.count import attach_count
            attach_count(model)
    if hasattr(model, "fusion_count") and hasattr(model, "cards"):
        # Adam uses registration order. A count checkpoint upgraded with a
        # card encoder must have the same order as a fresh --resume model.
        count = model.fusion_count
        del model.fusion_count
        model.fusion_count = count
    return model, width
