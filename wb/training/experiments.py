"""Opt-in mixed training experiments. Defaults also describe pre-experiment runs."""
import math
from pathlib import Path

DEFAULTS = dict(algorithm="reinforce", gae_lambda=.95, ppo_clip=.2, ppo_epochs=3,
                value_metrics=False, opponent_sampling="uniform", pfsp_uniform=.2)


def add_options(parser):
    group = parser.add_argument_group("混合学習の比較実験")
    group.add_argument("--fusion-count", action="store_true", help="融合元ごとに合法な素材枚数を学習")
    group.add_argument("--search-data", type=Path, help="collect_search.py の探索教師")
    group.add_argument("--search-batch", type=int, default=32)
    group.add_argument("--search-coef", type=float, default=.5)
    group.add_argument("--algorithm", choices=("reinforce", "gae", "ppo"))
    group.add_argument("--gae-lambda", type=float, help="同じ席の次の意思決定への重み（既定0.95）")
    group.add_argument("--ppo-clip", type=float, help="PPOの確率比クリップ幅（既定0.2）")
    group.add_argument("--ppo-epochs", type=int, help="PPOの1バッチあたりの更新回数（既定3）")
    group.add_argument("--value-metrics", action="store_true", help="ターン帯別の価値予測誤差を保存")
    group.add_argument("--opponent-sampling", choices=("uniform", "pfsp"))
    group.add_argument("--pfsp-uniform", type=float, help="PFSPに混ぜる一様抽選の割合（既定0.2）")
    parser.set_defaults(**DEFAULTS)


def validate(args, parser):
    if args.run_dir is None and any(getattr(args, k) != v for k, v in DEFAULTS.items()):
        parser.error("混合学習の比較実験には train.py を使用してください")
    if args.search_batch < 1 or not 0 <= args.search_coef < math.inf:
        parser.error("search-batch は正の整数、search-coef は有限の非負数です")
    if args.search_data:
        if args.run_dir is None or not args.search_data.is_file():
            parser.error("--search-data は train.py で既存の探索教師ファイルを指定してください")
        if not args.card_embedding or args.candidate_features != "h2":
            parser.error("探索蒸留には H2 とカード埋め込みが必要です")
        args.search_data = args.search_data.resolve()
        if any(p and args.search_data == p.resolve()
               for p in (args.output, args.before, args.log, args.lethal_data)):
            parser.error("探索教師には出力やリーサル教師とは別のファイルを指定してください")
    if not 0 < args.pfsp_uniform <= 1:
        parser.error("pfsp-uniform は0より大きく1以下です")
    if not 0 <= args.gae_lambda <= 1:
        parser.error("gae-lambda は0以上1以下です")
    if args.ppo_epochs < 1 or not 0 < args.ppo_clip < 1:
        parser.error("ppo-epochs は1以上、ppo-clip は0より大きく1未満です")
