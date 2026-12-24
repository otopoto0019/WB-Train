import argparse
import hashlib, io
from collections import Counter
from math import ceil, isfinite
from lethal import search
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.distributions import Categorical
import train_policy
from play_log import LoggedEnv
from rl_api import ROOT, ShadowverseEnv


def load_model(path):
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
        model = train_policy.EmbeddingPolicy(
            data["width"],
            hidden=hidden,
            dim=dim,
            depth=depth,
        )
    else:
        model = train_policy.Policy(
            linear_width,
            hidden=hidden,
            depth=depth,
        )

    train_policy.upgrade_rotation_weights(state)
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


"""def load_model(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    state = data["state_dict"]

    # 最初のLinearの重みは (隠れ層の幅, 入力幅) の順。
    # 例: 64ノード版は (64, 1188)、128ノード版は (128, 1188)。
    hidden, width = state["net.0.weight"].shape

    model = train_policy.Policy(width, hidden=hidden)
    model.load_state_dict(state)
    model.eval()

    print(f"{path}: 入力幅={width}, 隠れ層={hidden}")
    return model"""


"""def load_model(path):
    #保存した重みからモデルを復元する。
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = train_policy.Policy(data["width"])
    model.load_state_dict(data["state_dict"])
    return model.eval()"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path, help="学習前の重み")
    parser.add_argument("after", type=Path, help="学習後の重み")
    parser.add_argument("--deck", default=ROOT / "w_zikkentai.json")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=10000000)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--audit-dir", type=Path, help="Phase 0: 新規フォルダに監査JSONを保存")
    parser.add_argument("--audit-limit", type=int, default=20)
    parser.add_argument("--audit-stride", type=int, default=10)
    parser.add_argument("--lethal", choices=("off","before","after","both"), default="off",
                        help="確定リーサル探索の使用側。after は第2引数のモデル")
    parser.add_argument("--lethal-nodes", type=int, default=64)
    parser.add_argument("--lethal-depth", type=int, default=10)
    parser.add_argument("--lethal-ms", type=float, default=20, help="0で時間制限なし")
    args = parser.parse_args()
    if (args.lethal_nodes < 1 or not 1 <= args.lethal_depth <= 64
            or not isfinite(args.lethal_ms) or args.lethal_ms < 0):
        parser.error("探索数は1以上、深さは1～64、時間は0以上にしてください")
    if args.audit_limit < 1 or args.audit_stride < 1:
        parser.error("audit-limit/stride は1以上")
    if args.audit_dir:
        from input_audit import reference, save
        args.audit_dir.mkdir(parents=True, exist_ok=False)
    audit_count = 0
    stats = {side: Counter() for side in ("before","after")}
    times = {side: [] for side in stats}

    if args.pairs < 1:
        parser.error("--pairs には1以上を指定してください。")

    torch.set_num_threads(1)
    before = load_model(args.before)
    after = load_model(args.after)

    # wins[0] は学習後モデルが先攻で勝った数、wins[1] は後攻で勝った数。
    wins = [0, 0]
    log_context = args.log.open("x", encoding="utf-8") if args.log else nullcontext()

    with log_context as stream:
        if stream is None:
            env = ShadowverseEnv(args.deck, args.deck)
        else:
            env = LoggedEnv(args.deck, args.deck, stream)

        with torch.inference_mode():
            for seed in range(args.seed, args.seed + args.pairs):
                for after_seat in (0, 1):
                    if stream is not None:
                        names = [args.before.name, args.before.name]
                        names[after_seat] = args.after.name
                        env.seats = names

                    started = time.perf_counter()
                    t = env.reset(seed)

                    pending = ()
                    action_history = [] if args.audit_dir else None
                    while not t.done:
                        model = after if t.player == after_seat else before
                        #scores = model(train_policy.inputs(t, width=model.net[0].in_features))
                        scores = model(train_policy.policy_inputs(t, model))

                        if (args.audit_dir and audit_count < args.audit_limit
                                and len(action_history) % args.audit_stride == 0):
                            save(args.audit_dir / f"{audit_count:04d}.json", reference(env,t,model,seed,action_history,scores))
                            audit_count += 1

                        if stream and len(t.actions) > 1:
                            env.record_entropy(Categorical(logits=scores), len(t.actions))

                        choice = scores.argmax().item()
                        side = "after" if t.player == after_seat else "before"
                        if (args.lethal in (side, "both") and not t.observation["mulligan"]
                                and not pending and t.actions != (("end",),)):
                            result = search(env._game, nodes=args.lethal_nodes,
                                            depth=args.lethal_depth, ms=args.lethal_ms)
                            times[side].append(result.ms)
                            stats[side][result.status] += 1
                            stats[side]["skipped"] += result.skipped
                            pending = result.line
                            if pending and pending[0] != t.actions[choice]:
                                stats[side]["changed"] += 1
                            if pending and stream:
                                print(f"# 確定リーサル {side} NN={t.actions[choice]} 手順={pending}", file=stream)
                        forced = bool(pending)
                        actor = t.player
                        if forced:
                            choice = t.actions.index(pending[0])
                            pending = pending[1:]
                        if action_history is not None:
                            action_history.append(t.actions[choice])
                        t = env.step(choice)
                        if forced and not pending and t.winner != actor:
                            raise RuntimeError("探索手順と実戦結果が一致しません")

                    if stream:
                        env.record_episode_time(time.perf_counter() - started)
                    wins[after_seat] += int(t.winner == after_seat)

        if stream:
            env.write_summary(training=False)
    for side, values in times.items():
        if not values:
            continue
        values.sort()
        n = len(values)
        c = stats[side]
        print(f"{side} 探索={n} 発見={c['found']} 初手変更={c['changed']} "
              f"未発見={n-c['found']} (時間={c['time']} 手数上限={c['depth']} "
              f"探索数上限={c['nodes']}) 未知分岐除外={c['skipped']} "
              f"平均={sum(values)/n:.2f}ms p95={values[ceil(.95*n)-1]:.2f}ms")
    total = args.pairs * 2
    print(f"学習後・先攻: {wins[0]}/{args.pairs} 勝")
    print(f"学習後・後攻: {wins[1]}/{args.pairs} 勝")
    print(f"学習後の総合勝率: {sum(wins)}/{total} = {sum(wins) / total:.1%}")


if __name__ == "__main__":
    main()