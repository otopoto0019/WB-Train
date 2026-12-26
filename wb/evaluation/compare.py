import argparse
import json
from collections import Counter
from itertools import product
from math import ceil, isfinite
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.distributions import Categorical
from wb.paths import DECKS
from wb.evaluation.diagnostics import Diagnostics
from wb.evaluation.beam import plan_turn
from wb.evaluation.matchups import by_deck, paired_interval
from wb.game.catalog import deck
from wb.evaluation.lethal import search
from wb.features import encoder
from wb.monitoring.play_log import LoggedEnv
from wb.environment.python_env import ShadowverseEnv

from wb.models.checkpoint import load_model
from wb.models.cards import value_scores
from wb.monitoring.value import ValueErrors

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("before", type=Path, help="学習前の重み")
    parser.add_argument("after", type=Path, help="学習後の重み")
    parser.add_argument("--deck", default=DECKS / "w_zikkentai.json")
    parser.add_argument("--other-deck", type=Path, help="別デッキと先後・モデルを入れ替えて各seedで4局")
    parser.add_argument("--pairs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=10000000)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--audit-dir", type=Path, help="Phase 0: 新規フォルダに監査JSONを保存")
    parser.add_argument("--audit-limit", type=int, default=20)
    parser.add_argument("--audit-stride", type=int, default=10)
    parser.add_argument("--beam", choices=("off", "before", "after", "both"), default="off")
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--beam-branch", type=int, default=3)
    parser.add_argument("--beam-depth", type=int, default=6)
    parser.add_argument("--beam-nodes", type=int, default=48)
    parser.add_argument("--beam-turn", type=int, default=5)
    parser.add_argument("--beam-margin", type=float, default=.02)
    parser.add_argument("--lethal", choices=("off","before","after","both"), default="off",
                        help="確定リーサル探索の使用側。after は第2引数のモデル")
    parser.add_argument("--lethal-nodes", type=int, default=64)
    parser.add_argument("--lethal-depth", type=int, default=10)
    parser.add_argument("--lethal-ms", type=float, help="0で時間制限なし。通常20、計測時0")
    parser.add_argument("--value-metrics", action="store_true", help="価値予測と終局報酬の誤差をターン帯ごとに集計")
    parser.add_argument("--measure-lethal", action="store_true", help="指し手を変えず両者のリーサル見逃し率を計測")
    parser.add_argument("--lethal-hp", type=int, default=10, help="計測する相手の残り体力の上限")
    parser.add_argument("--report", type=Path, help="勝敗・融合・計測結果を新規JSONに保存")
    args = parser.parse_args(argv)
    limits = dict(width=args.beam_width, branch=args.beam_branch, depth=args.beam_depth,
                  nodes=args.beam_nodes, margin=args.beam_margin)
    if (min(args.beam_width, args.beam_branch, args.beam_depth, args.beam_nodes, args.beam_turn) < 1
            or not 0 <= args.beam_margin <= 2):
        parser.error("探索幅、分岐、深さ、ノード数、開始ターンは正、marginは0〜2です")
    beam_times = {side: [] for side in ("before", "after")}
    beam_stats = {side: Counter() for side in beam_times}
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
    before = load_model(args.before, with_value=args.value_metrics or args.beam in ("before", "both"))
    after = load_model(args.after, with_value=args.value_metrics or args.beam in ("after", "both"))
    errors = {side: ValueErrors() for side in stats}

    # wins[0] は学習後モデルが先攻で勝った数、wins[1] は後攻で勝った数。
    diagnostics = Diagnostics(args) if args.measure_lethal or args.report or args.other_deck or args.value_metrics else None
    decks = [args.deck, args.other_deck or args.deck]
    orders = (0, 1) if args.other_deck else (0,)
    per_seat = args.pairs * len(orders)
    outcomes = []
    wins = [0, 0]
    log_context = args.log.open("x", encoding="utf-8") if args.log else nullcontext()

    with log_context as stream:
        if stream is None:
            env = ShadowverseEnv(args.deck, args.deck)
        else:
            env = LoggedEnv(args.deck, args.deck, stream)

        original = env._decks
        if args.other_deck:
            original = (original[0], deck(args.other_deck, False))
        with torch.inference_mode():
            for seed in range(args.seed, args.seed + args.pairs):
                for order, after_seat in product(orders, (0, 1)):
                    env._decks = original[::-1] if order else original
                    after_deck = order ^ after_seat
                    if stream is not None:
                        names = [args.before.name, args.before.name]
                        names[after_seat] = args.after.name
                        if args.other_deck:
                            for seat in (0, 1):
                                names[seat] += f" ({Path(decks[order ^ seat]).name})"
                        env.seats = names

                    started = time.perf_counter()
                    t = env.reset(seed)

                    if diagnostics:
                        diagnostics.begin(seed, env._decks, order if args.other_deck else None)
                    pending = ()
                    estimates = []
                    action_history = [] if args.audit_dir else None
                    while not t.done:
                        model = after if t.player == after_seat else before
                        rows = encoder.policy_inputs(t, model)
                        scores = model(rows)

                        if (args.audit_dir and audit_count < args.audit_limit
                                and len(action_history) % args.audit_stride == 0):
                            save(args.audit_dir / f"{audit_count:04d}.json", reference(env,t,model,seed,action_history,scores))
                            audit_count += 1

                        if stream and len(t.actions) > 1:
                            env.record_entropy(Categorical(logits=scores), len(t.actions))

                        choice = scores.argmax().item()
                        side = "after" if t.player == after_seat else "before"
                        if args.value_metrics and len(t.actions) > 1:
                            context = rows[:1, :model.context_width].clone()
                            estimates.append((side, t.player, context[0], value_scores(model, context).item()))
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
                        if (not pending and args.beam in (side, "both") and not t.observation["mulligan"]
                                and t.observation["self"]["turn"] >= args.beam_turn and len(t.actions) > 1):
                            plan = plan_turn(env, t, model, scores, **limits)
                            beam_times[side].append(plan.ms)
                            beam_stats[side].update(nodes=plan.nodes, skipped=plan.skipped, wins=int(plan.won))
                            if plan.line:
                                proposed = t.actions.index(plan.line[0])
                                beam_stats[side]["changed"] += int(proposed != choice)
                                choice = proposed
                                if plan.won:
                                    pending = plan.line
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
                    for side, seat, context, prediction in estimates:
                        errors[side].add(context, prediction, t.rewards[seat])
                    wins[after_seat] += int(t.winner == after_seat)
                    if diagnostics:
                        outcome = dict(seed=seed, after_seat=after_seat, winner=t.winner)
                        if args.other_deck:
                            outcome.update(first_deck=order, after_deck=after_deck)
                        outcomes.append(outcome)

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
    for side, timings in beam_times.items():
        if timings:
            c = beam_stats[side]
            c.update(searches=len(timings), p95_ms=sorted(timings)[ceil(.95 * len(timings))-1])
            print(f"{side} ビーム探索={len(timings)} 初手変更={c['changed']} 確定勝利={c['wins']} "
                  f"未知分岐={c['skipped']} p95={c['p95_ms']:.2f}ms")
    total = per_seat * 2
    print(f"学習後・先攻: {wins[0]}/{per_seat} 勝")
    print(f"学習後・後攻: {wins[1]}/{per_seat} 勝")
    print(f"学習後の総合勝率: {sum(wins)}/{total} = {sum(wins) / total:.1%}")

    if diagnostics:
        report = dict(games=total, seed=args.seed, deck=str(args.deck), outcomes=outcomes,
                      search=dict(measure=args.measure_lethal, override=args.lethal,
                                  hp=args.lethal_hp, nodes=args.lethal_nodes,
                                  depth=args.lethal_depth, ms=args.lethal_ms),
                      misses=diagnostics.misses)
        for side, model, path, by_seat in (
            ("before", before, args.before, [per_seat - wins[1], per_seat - wins[0]]),
            ("after", after, args.after, wins),
        ):
            report[side] = dict(model=str(path), sha256=model.audit_file_sha256,
                                hierarchical=model.hierarchical, fusion_count=hasattr(model, "fusion_count"),
                                card_encoder=getattr(getattr(model, "cards", None), "mode", "off"),
                                wins_by_seat=by_seat,
                                win_rate=sum(by_seat) / total, **diagnostics.report(side))
            if args.value_metrics:
                report[side]["value_errors"] = errors[side].report()
                print(f"{side} 価値予測の平均二乗誤差 " + " ".join(
                    f"{band}={v['mse']:.4f}" for band, v in errors[side].report().items()))
        if args.beam != "off":
            report["beam"] = dict(side=args.beam, turn=args.beam_turn, limits=limits, stats=beam_stats)
        report["after"]["seed_win_rate_ci95"] = paired_interval(outcomes)
        if args.other_deck:
            report["decks"] = list(map(str, decks))
            report["after"]["by_deck_and_seat"] = by_deck(outcomes, decks)
            for cell in report["after"]["by_deck_and_seat"]:
                seat = ("先攻", "後攻")[cell["seat"]]
                print(f"学習後 {cell['deck']} {seat} {cell['wins']}/{cell['games']} 勝")
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf8") as stream:
                json.dump(report, stream, indent=2, ensure_ascii=False)
        return report


if __name__ == "__main__":
    main()
