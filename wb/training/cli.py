"""シャドウバース自己対戦。実行例: python train_policy.py --games 10"""
import argparse
import math
import time
from pathlib import Path

import torch

from wb.environment.python_env import ShadowverseEnv
from wb.features.action import EXTRA_WIDTH
from wb.models.checkpoint import save_policy
from wb.models.factory import create_model
from wb.paths import DECKS
from wb.training.episode import play_episode
from wb.training.optimizer import create_optimizer


def main(argv=None, *, run_dir=None):
    from contextlib import nullcontext

    from wb.monitoring.play_log import LoggedEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hierarchical-fusion", action="store_true")
    parser.add_argument("--card-encoder", choices=("off", "static", "shared", "transformer"),
                        help="H2のカード表現。static=候補の印刷情報、shared=手札・盤面でも共有、transformer=候補との注意機構")
    parser.add_argument("--lethal-data", type=Path, help="collect_lethal.py の教師データ")
    parser.add_argument("--lethal-batch", type=int, default=32, help="各更新の教師局面数")
    parser.add_argument("--lethal-coef", type=float, default=1.0, help="リーサル補助損失の係数")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--p1", default=DECKS / "w_zikkentai.json")
    parser.add_argument("--p2", default=DECKS / "w_zikkentai.json")
    parser.add_argument("--output", type=Path, default=Path("policy.pt"))
    parser.add_argument("--before", type=Path, help="学習前の重みを保存するファイル")
    parser.add_argument("--log", type=Path, help="プレイログを保存する新規ファイル")
    parser.add_argument("--audit-dir", type=Path, help="CPU単体学習の最初の1局の監査JSONを保存")
    parser.add_argument("--audit-limit", type=int, default=20)
    parser.add_argument("--audit-stride", type=int, default=10)
    parser.add_argument("--rollout-jobs", type=int, default=0,
                        help="CPU対戦を分けるジョブ数。0でワーカー数と同じ。分割変更時は抽選列も変わります")
    parser.add_argument("--workers", type=int, default=1, help="同時に実行する自己対戦数。例: 8 または 16")
    parser.add_argument("--profile", action="store_true", help="並列学習の処理時間を測定")
    parser.add_argument("--value-baseline", action="store_true", help="手番プレイヤー視点の価値予測を使って学習する")
    parser.add_argument("--clip-stats", action="store_true", help="方策と（存在する場合）価値モデルのクリップ前勾配を集計する")
    parser.add_argument("--card-embedding", action="store_true", help="候補手のカードIDに共有8次元埋め込みを使う")
    parser.add_argument("--batch-size", type=int, default=1, help="各ワーカーで一度に採点する対局数（既定は1）")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--train-chunk", type=int, default=128, help="GPU逆伝播1回の局面数")
    parser.add_argument("--resume", type=Path, help="train.py の再開用状態から続行。--games は累計局数")
    parser.add_argument("--state-every", type=int, default=None,
                        help="train.py の再開用状態の保存間隔（局、既定10000、0で最終のみ）")
    parser.add_argument("--load", type=Path, default=None, help="読み込むモデルのファイル")
    parser.add_argument("--entropy-coef", type=float, default=0.0, help="エントロピー正則化係数")
    parser.add_argument("--target-entropy", type=float, default=None, help="目標正規化エントロピー。指定時は係数を自動調整")
    parser.add_argument("--entropy-lr", type=float, default=0.01, help="エントロピー係数の更新率")
    parser.add_argument("--entropy-min", type=float, default=0.0001, help="エントロピー係数の下限")
    parser.add_argument("--entropy-max", type=float, default=1.0, help="エントロピー係数の上限")
    parser.add_argument("--policy-clip", type=float, default=1.0, help="方策ネットワークの勾配クリップ閾値")
    parser.add_argument("--value-clip", type=float, default=1.0, help="価値ネットワークの勾配クリップ閾値")
    parser.add_argument("--depth", type=int, default=1, choices=[1, 2, 3, 4], help="方策ネットワークの隠れ層数")
    parser.add_argument("--candidate-features", choices=tuple(EXTRA_WIDTH), default="off", help="off=従来、h1=使用元、h2=使用元と全対象")
    parser.add_argument("--opponents", nargs="+", type=Path, help="固定する相手の .pt を空白区切りで指定")
    parser.add_argument("--self-rate", type=float, default=None, help="混合時の自己対戦割合（既定0.5）")
    parser.add_argument("--opponent-action", choices=["argmax", "sample"], default=None, help="固定相手の手の選択（既定argmax）")
    parser.add_argument("--hidden", type=int, default=64, help="方策ネットワークの隠れ層ユニット数")
    from wb.training import experiments
    experiments.add_options(parser)
    args = parser.parse_args(argv)
    args.run_dir = run_dir
    experiments.validate(args, parser)
    from wb.paths import checkpoint_path
    if run_dir is None and (args.resume or args.state_every is not None):
        parser.error("--resume / --state-every は train.py を使用してください")
    if args.lethal_batch < 1 or not 0 <= args.lethal_coef < math.inf:
        parser.error("lethal-batch は1以上、lethal-coef は有限の非負数を指定してください")
    if args.lethal_data:
        if run_dir is None or not args.lethal_data.is_file():
            parser.error("--lethal-data は train.py で既存の教師ファイルを指定してください")
        args.lethal_data = args.lethal_data.resolve()
    if args.card_encoder in ("static", "shared", "transformer") or args.lethal_data:
        if not args.card_embedding or args.candidate_features != "h2":
            parser.error("カードエンコーダーとリーサル蒸留には H2 とカード埋め込みが必要です")
    if args.resume and (args.load or args.before):
        parser.error("--resume は --load / --before と同時に指定できません")
    if args.state_every is None:
        args.state_every = 10000
    if args.state_every < 0:
        parser.error("--state-every は0以上です")
    if args.load:
        args.load = checkpoint_path(args.load)
    if args.opponents:
        args.opponents = [checkpoint_path(p) for p in args.opponents]
    if args.opponents:
        from wb.rollout.opponent_pool import prepare
        prepare(args, parser)
    elif args.self_rate is not None or args.opponent_action is not None:
        parser.error("--self-rate / --opponent-action には --opponents が必要です。")

    if args.audit_limit<1 or args.audit_stride<1:
        parser.error("audit-limit/stride は1以上")
    if args.audit_dir and (args.device!="cpu" or args.workers!=1 or args.batch_size!=1 or args.opponents):
        parser.error("学習監査はCPU・workers=1・batch-size=1・固定相手なし専用")
    if args.train_chunk < 1:
        parser.error("--train-chunk must be positive")

    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA対応のPyTorchとGPUが必要です")
        if args.profile:
            parser.error("--profile はCPU並列学習用です。")

    if args.batch_size < 1:
        parser.error("--batch-size には1以上を指定してください。")

    if args.rollout_jobs < 0:
        parser.error("--rollout-jobs は0以上です")
    if args.workers < 1:
        parser.error("--workers には1以上を指定してください。")

    if args.games < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("games と lr には正の値を指定してください。")

    paths = [p.resolve() for p in (args.before, args.output, args.log) if p]
    if args.lethal_data in paths:
        parser.error("教師データと出力ファイルには別のパスを指定してください")
    if len(paths) != len(set(paths)):
        parser.error("--before、--output、--log には別々のファイルを指定してください。")
    if args.before and args.before.exists():
        parser.error("--before には新しいファイル名を指定してください。")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    # 入力幅を調べるための初期化は、対戦ログには数えない。
    env = ShadowverseEnv(args.p1, args.p2)
    first = env.reset(args.seed)
    model, width = create_model(first, args, parser)
    if run_dir is not None:
        from wb.monitoring import run
        record = run.start(args)
    optimizer = create_optimizer(model, args, parser)
    from wb.training.gradient import ClipStats, clip_model_gradients
    clip_stats = ClipStats(max_norm=args.policy_clip) if args.clip_stats else None

    # "x" は新規作成。既存のログを誤って上書きすることを防ぐ。
    log_context = args.log.open("x", encoding="utf-8") if args.log else nullcontext()

    with log_context as stream:
        if stream is not None:
            env = LoggedEnv(args.p1, args.p2, stream)

        if args.before:
            save_policy(model, width, args.before)

        if args.opponents:
            from wb.rollout.opponent_pool import train
            train(args, model, optimizer, env, stream, clip_stats)
        elif args.device == "cuda":
            from wb.training.trainer import train_gpu
            train_gpu(args, model, optimizer, env, stream, clip_stats)
        elif args.workers > 1 or args.batch_size > 1:
            from wb.training.parallel import train_parallel
            train_parallel(args, model, optimizer, env, stream, clip_stats=clip_stats)
        else:
            # --workers 1 は従来どおり、1局ごとに重みを更新する。
            from time import perf_counter

            if args.audit_dir:
                import hashlib

                from wb.monitoring.input_audit import reference, save
                args.audit_dir.mkdir(parents=True,exist_ok=False)
                checkpoint=args.audit_dir / "reference-policy.pt"
                save_policy(model,width,checkpoint)
                model.audit_file=checkpoint.name
                model.audit_file_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                from wb.features.schema import schema
                model.audit_schema_sha256=schema()["sha256"]
                saved_count=0
                def phase0_hook(e,t,seed,actions,scores):
                    nonlocal saved_count
                    if len(actions)%args.audit_stride==0 and saved_count<args.audit_limit:
                        save(args.audit_dir / f"{saved_count:04d}.json",reference(e,t,model,seed,actions,scores,source="train_policy"))
                        saved_count+=1
                env._phase0_audit=phase0_hook
            started = time.perf_counter()
            for game in range(args.games):
                if args.audit_dir and game==1:
                    del env._phase0_audit
                    del model.audit_file,model.audit_file_sha256,model.audit_schema_sha256
                episode_started = perf_counter()
                optimizer.zero_grad()

                # entropyを引数に追加する予定
                winner, loss = play_episode(env, model, args.seed + game)

                if loss is not None:
                    loss.backward()
                    if clip_stats is not None:
                        clip_stats.record(model)

                    clip_model_gradients(model, max_norm=args.policy_clip)
                    optimizer.step()

                if stream is not None and hasattr(env, "record_episode_time"):
                    env.record_episode_time(perf_counter() - episode_started)

                print(f"{game + 1}/{args.games} 局目 勝者=P{winner + 1}")

            elapsed = time.perf_counter() - started
            print(f"学習全体 {elapsed:.1f}秒、{args.games / elapsed:.2f} 局/秒")
        if clip_stats is not None:
            summary = clip_stats.report()
            print(summary)
            if stream is not None:
                print(summary, file=stream, flush=True)
    save_policy(model, width, args.output)
    if run_dir is not None:
        run.finish(args, record)


if __name__ == "__main__":
    main()
