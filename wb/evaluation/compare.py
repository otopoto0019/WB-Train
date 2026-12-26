import argparse
import json
from collections import Counter
from math import ceil, isfinite
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.distributions import Categorical
from wb.paths import DECKS
from wb.evaluation.diagnostics import Diagnostics
from wb.evaluation.lethal import search
from wb.features import encoder
from wb.monitoring.play_log import LoggedEnv
from wb.environment.python_env import ShadowverseEnv

from wb.models.checkpoint import load_model

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path, help="学習前の重み")
    parser.add_argument("after", type=Path, help="学習後の重み")
    parser.add_argument("--deck", default=DECKS / "w_zikkentai.json")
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
    parser.add_argument("--lethal-ms", type=float, help="0で時間制限なし。通常20、計測時0")
    parser.add_argument("--measure-lethal", action="store_true", help="指し手を変えず両者のリーサル見逃し率を計測")
    parser.add_argument("--lethal-hp", type=int, default=10, help="計測する相手の残り体力の上限")
    parser.add_argument("--report", type=Path, help="勝敗・融合・計測結果を新規JSONに保存")
    args = parser.parse_args(argv)
    if args.measure_lethal and args.lethal != "off":
        parser.error("--measure-lethal とリーサル手順の強制は同時に使えません")
    if args.lethal_hp < 1:
        parser.error("--lethal-hp は1以上です")
    if args.report and args.log and args.report.resolve() == args.log.resolve():
        parser.error("--report と --log には別のファイル名を指定してください")
    if args.report and args.report.exists():
        parser.error("--report は新規ファイルを指定してください")
    if args.lethal_ms is None:
        args.lethal_ms = 0 if args.measure_lethal else 20
    if (args.lethal_nodes < 1 or not 1 <= args.lethal_depth <= 64
            or not isfinite(args.lethal_ms) or args.lethal_ms < 0):
        parser.error("探索数は1以上、深さは1～64、時間は0以上にしてください")
    if args.audit_limit < 1 or args.audit_stride < 1:
        parser.error("audit-limit/stride は1以上")
    if args.audit_dir:
        from wb.monitoring.input_audit import reference, save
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
    diagnostics = Diagnostics(args) if args.measure_lethal or args.report else None
    outcomes = []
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

                    if diagnostics:
                        diagnostics.begin(seed)
                    pending = ()
                    action_history = [] if args.audit_dir else None
                    while not t.done:
                        model = after if t.player == after_seat else before
                        scores = model(encoder.policy_inputs(t, model))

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
                        if diagnostics:
                            diagnostics.observe(env._game, t, side, choice, scores)
                        action = t.actions[choice]
                        if action_history is not None:
                            action_history.append(action)
                        t = env.step(choice)
                        if diagnostics:
                            diagnostics.advance(action, t)
                        if forced and not pending and t.winner != actor:
                            raise RuntimeError("探索手順と実戦結果が一致しません")

                    if stream:
                        env.record_episode_time(time.perf_counter() - started)
                    wins[after_seat] += int(t.winner == after_seat)
                    if diagnostics:
                        outcomes.append(dict(seed=seed, after_seat=after_seat, winner=t.winner))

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

    if diagnostics:
        report = dict(games=total, seed=args.seed, deck=str(args.deck), outcomes=outcomes,
                      search=dict(measure=args.measure_lethal, override=args.lethal,
                                  hp=args.lethal_hp, nodes=args.lethal_nodes,
                                  depth=args.lethal_depth, ms=args.lethal_ms),
                      misses=diagnostics.misses)
        for side, model, path, by_seat in (
            ("before", before, args.before, [args.pairs - wins[1], args.pairs - wins[0]]),
            ("after", after, args.after, wins),
        ):
            report[side] = dict(model=str(path), sha256=model.audit_file_sha256,
                                hierarchical=model.hierarchical, wins_by_seat=by_seat,
                                win_rate=sum(by_seat) / total, **diagnostics.report(side))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf8") as stream:
                json.dump(report, stream, indent=2, ensure_ascii=False)
        return report


if __name__ == "__main__":
    main()
