"""シャドウバース自己対戦。実行例: python train_policy.py --games 10"""
from functools import lru_cache

from action_context import action_context, EXTRA_WIDTH, attacking_units, resolve_action, slot_features
import numpy as np
from struct import Struct
import argparse
import os
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from rl_api import HISTORY_SIZE, OPS, ROOT, VOCAB, ShadowverseEnv, encode_action, encode_model_input


# 履歴は全件をカード別に数え、さらに直近4件の順番と詳細も残す。
# カード番号はカテゴリなので履歴では各ビットに分け、数の大小を強さに見立てない。
RECENT = 4
MODE_BY_OFFSET = {size: name for name, size in EXTRA_WIDTH.items()}
CARD_BITS = max(VOCAB.values()).bit_length()


def bits(number):
    """例: 下位ビットから見ると 5 は [1, 0, 1, ...]。"""
    return [(number >> shift) & 1 for shift in range(CARD_BITS)]


@lru_cache(maxsize=4096)
def compress(value):
    """体力、PP、墓場などスケールの違う整数を小さくし、符号と0を保つ。"""
    return math.copysign(math.log1p(abs(value)), value)


def history_features(history):
    """# 使用形態のIDで集計。別の形態で使えば別の欄が増える。0番は空き用。
    counts = [0] * HISTORY_SIZE
    for original, played, form, pp in history:
        counts[played] += 1
    result = [compress(n) for n in counts]"""

    # 未使用カードの値は compress(0) = 0.0 なので、最初から0で埋める。
    result = [0.0] * HISTORY_SIZE

    # 直前の相手ターンに実際に登場したカードだけ数える。
    counts = {}
    for _, played, _, _ in history:
        counts[played] = counts.get(played, 0) + 1

    # 同じカードを複数回使った場合も、以前と同じ値になる。
    for played, count in counts.items():
        result[played] = compress(count)

    # 最新を常に先頭に置く。空き枠にはゼロを入れて入力幅をそろえる。
    for original, played, form, pp in reversed(history[-RECENT:]):
        result.extend(bits(original) + bits(played))
        result.extend(int(form == code) for code in range(1, 5))
        result.append(compress(pp))
    row_width = 2 * CARD_BITS + 4 + 1
    result.extend([0] * ((RECENT - min(len(history), RECENT)) * row_width))
    return result


@lru_cache(maxsize=4096)
def _action_prefix(action):
    # 盤面に依存しない部分だけを保存。返値は変更しない。
    code, *args = encode_action(action)
    kind = [0.0] * len(OPS)
    kind[code - 1] = 1.0
    return kind + list(map(compress, args))


@lru_cache(maxsize=512)
def _history_array(key):
    # 前の相手ターンの情報は同一ターン中に変化しない。キャッシュ本体は公開しない。
    return np.asarray(history_features(key), dtype=np.float32)


_SLOT_EXTRA = Struct("=8f")
_SLOT_DETAIL = Struct("=4f")
_PREFIX = Struct(f"={len(OPS)+18}f")
_PADDING = [(bytes(32*(10-n)), bytes(16*(10-n))) for n in range(11)]


@lru_cache(maxsize=4096)
def _prefix_bytes(action):
    return _PREFIX.pack(*_action_prefix(action))


def _h2_moves(t, raw_ids):
    # 同じカードIDでも、融合・攻撃可否・手札補正は個体ごとに異なる。
    # この局面だけ辞書を共有し、一時的な形態の辞書も参照を保持してid再利用を防ぐ。
    attackers = attacking_units(t)
    turn = t.observation["self"]["turn"]
    cache = {}
    rows = []
    for action in t.actions:
        source, targets = resolve_action(t, action, keep_empty=True)
        left = [_prefix_bytes(tuple(action))]
        right = []
        for obj in (source, *targets):
            key = id(obj) if obj else None
            pair = cache.get(key)
            if pair is None:
                extra, detail = slot_features(obj, turn, attackers, True)
                cid, cost, atk, hp = detail
                pair = (obj, _SLOT_EXTRA.pack(*map(compress, extra)),
                        _SLOT_DETAIL.pack(cid if raw_ids else compress(cid),
                                          compress(cost), compress(atk), compress(hp)))
                cache[key] = pair
            left.append(pair[1])
            right.append(pair[2])
        pad_extra, pad_detail = _PADDING[len(right)]
        # 枠の順序は、追加情報10枠、次に既存カード情報10枠。
        rows.append(b"".join((*left, pad_extra, *right, pad_detail)))
    buf = bytearray().join(rows)
    return torch.from_numpy(np.frombuffer(buf, dtype=np.float32).reshape(len(rows), -1))


def input_parts(t, width=None, raw_ids=False):
    state, history = encode_model_input(t, legacy=width in (1148, 1188))
    past = _history_array(tuple(map(tuple, history)))
    values = np.empty(len(state) + len(past), dtype=np.float32)
    values[:len(state)] = list(map(compress, state))
    values[len(state):] = past
    context = torch.from_numpy(values)
    if width == len(values) + _PREFIX.size // 4 + EXTRA_WIDTH["h2"] + 40:
        return context, _h2_moves(t, raw_ids)
    candidates = [_action_prefix(tuple(action)) for action in t.actions]
    move_width = len(candidates[0])
    if width == context.numel() + move_width:
        return context, torch.from_numpy(np.asarray(candidates, dtype=np.float32))

    # API入力幅から判定。ワーカーや比較時にも学習時と同じ配置を使う。
    base_width = context.numel() + move_width + 40
    offset = 0 if width is None else width - base_width
    mode = MODE_BY_OFFSET.get(offset)
    if mode is None:
        raise ValueError(f"未対応のAPI入力幅 {width} (基本幅 {base_width})")
    attackers = attacking_units(t) if mode == "h2" else None
    rows = []
    for prefix, action in zip(candidates, t.actions):
        slots = action_context(t, action, mode, attackers)
        details = list(map(compress, slots))
        if raw_ids:
            details[offset::4] = slots[offset::4]
        rows.append(prefix + details)
    moves = torch.from_numpy(np.asarray(rows, dtype=np.float32))
    return context, moves


def inputs(t, width=None, raw_ids=False):
    """通常学習・評価・比較では、従来と同じ入力行列を返す。"""
    context, moves = input_parts(t, width, raw_ids)
    return torch.cat((context.expand(len(moves), -1), moves), dim=1)


class Policy(nn.Module):
    def __init__(self, width, hidden=64, depth=2):
        super().__init__()

        self.depth = depth

        layers = [
            nn.Linear(width, hidden),
            nn.ReLU(),
        ]

        for _ in range(depth - 1):
            layers.extend([
                nn.Linear(hidden, hidden),
                nn.ReLU(),
            ])

        layers.append(nn.Linear(hidden, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, rows):
        return self.net(rows).squeeze(-1)


class EmbeddingPolicy(Policy):
    """使用元と対象が同じカード埋め込み表を使う方策。"""

    def __init__(self, width, hidden=64, dim=8, depth=2):
        # 元の入力では、10枠のカードIDは各1要素。
        # それぞれを8要素にすると、最初のLinearの幅は70増える。
        super().__init__(width + 10 * (dim - 1), hidden, depth=depth)

        # inputs() が返す幅と、Linearが受け取る幅は区別する。
        self.input_width = width
        self.card_embedding = nn.Embedding(
            num_embeddings=max(VOCAB.values()) + 1,
            embedding_dim=dim,
            padding_idx=0,
        )

    hierarchical = False

    def hierarchical_scores(self, moves, groups, count, predict):
        """Score single materials, then marginalize into original legal order.

        A source gets the mean singleton score. Its probability is split
        among valid nonempty subsets by their mean material scores.
        """
        fuse = moves[:, 5] == 1
        if moves.device.type == "cpu" and not fuse.any():
            return predict(slice(None))
        single = fuse & (moves[:, 14] == 0)
        keep = ~fuse | single
        base = predict(keep).float()
        scores = base.new_zeros(len(moves)).masked_scatter(keep, base)
        # Arguments are (tag, log1p(hand index)) pairs. Each source has
        # every legal singleton exactly once, even for duplicate card IDs.
        args = moves[fuse, 10:28].reshape(-1, 9, 2)
        ids = args[:, :, 1].expm1().round().long()
        source = groups[fuse] * 9 + ids[:, 0]
        one = single[fuse]
        table = base.new_zeros(count * 9, 9)
        table[source[one], ids[one, 1]] = scores[single]
        counts = torch.zeros(count * 9, device=moves.device, dtype=torch.long)
        counts.scatter_add_(0, source[one], torch.ones_like(source[one]))
        active = (counts > 0).view(count, 9).sum(1).clamp_min(1)
        source_score = table.sum(1) / counts.clamp_min(1)
        valid = args[:, 1:, 0] != 0
        subset = (table[source[:, None], ids[:, 1:]] * valid).sum(1) / valid.sum(1).clamp_min(1)
        peak = base.new_full((count * 9,), -torch.inf)
        peak.scatter_reduce_(0, source, subset.detach(), reduce="amax")
        shifted = subset - peak[source]
        total = base.new_zeros(count * 9).scatter_add_(0, source, shifted.exp())
        conditional = shifted - total[source].log()
        # Log-mean-exp across sources avoids a larger fusion mass just
        # because there are more fusion cards in hand.
        joint = source_score[source] - active[groups[fuse]].float().log() + conditional
        return scores.masked_scatter(fuse, joint)

    def forward(self, rows):
        if self.hierarchical:
            groups = torch.zeros(len(rows), device=rows.device, dtype=torch.long)
            return self.hierarchical_scores(rows[:, -148:], groups, 1,
                                            lambda keep: self.dense_scores(rows[keep]))
        return self.dense_scores(rows)

    def dense_scores(self, rows):
        # 最後の40要素を [候補数, 10枠, 4項目] に戻す。
        slots = rows[:, -40:].reshape(-1, 10, 4)

        # 各枠の先頭が語彙番号。Embeddingの添字には整数型を使う。
        ids = slots[:, :, 0].long()
        vectors = self.card_embedding(ids)

        # 各枠を [埋め込み8要素, コスト, 攻撃力, 体力] にする。
        details = torch.cat((vectors, slots[:, :, 1:]), dim=2).flatten(1)

        # 元の40要素を新しい110要素で置換し、既存の採点処理に渡す。
        return super().forward(torch.cat((rows[:, :-40], details), dim=1))


def policy_inputs(t, model):
    """使用する方策に合わせて、従来形式または埋め込み形式を選ぶ。"""
    use_embedding = hasattr(model, "card_embedding")
    width = model.input_width if use_embedding else model.net[0].in_features
    return inputs(t, width=width, raw_ids=use_embedding)


def init_value_net(model, context_width):
    """局面共通の特徴だけから手番側の最終報酬を予測する。"""
    model.context_width = context_width
    # 価値モデルの初期化で方策の行動サンプリング用乱数を進めない。
    with torch.random.fork_rng(devices=[]):
        model.value_net = nn.Sequential(
            nn.Linear(context_width, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64,1),
            nn.Tanh(),
        )
        nn.init.zeros_(model.value_net[-2].weight)
        nn.init.zeros_(model.value_net[-2].bias)


class PolicyWithBaseline(Policy):
    def __init__(
        self, width, context_width,
        hidden=64, depth=2
    ):
        super().__init__(
            width,
            hidden=hidden,
            depth=depth,
        )

        init_value_net(self, context_width)


class EmbeddingPolicyWithBaseline(EmbeddingPolicy):
    """候補手のカード埋め込みと、独立した局面価値予測を併用する。"""

    def __init__(self, width, context_width, hidden=64, dim=8, depth=2):
        super().__init__(width, hidden=hidden, dim=dim, depth=depth)
        init_value_net(self, context_width)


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

    from input_schema import schema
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


def play_episode(env, model, seed, entropy_coef=0.0):
    episode = episode_steps(env, model, seed, entropy_coef)
    scores = None
    while True:
        try:
            rows = episode.send(scores)
        except StopIteration as finished:
            return finished.value
        scores = model(rows)


def episode_steps(env, model, seed, entropy_coef=0.0):
    """候補手の入力を渡し、その局のスコアを受け取って対局を進める。"""
    t = env.reset(seed)
    audit_hook = getattr(env, "_phase0_audit", None)
    audit_actions = [] if audit_hook else None

    seats = []
    log_probs = []
    contexts = []
    entropies = []

    """use_baseline = isinstance(model, PolicyWithBaseline)"""
    use_baseline = hasattr(model, "value_net")

    while not t.done:
        if len(t.actions) == 1:
            # 強制手の選択確率は1。方策を更新する材料はない。
            k = 0
        else:
            rows = policy_inputs(t, model)
            scores = yield rows
            if audit_hook:
                audit_hook(env,t,seed,audit_actions,scores)
            dist = Categorical(logits=scores)
            selected = dist.sample()

            # 候補ごとに局面部分は共通なので、先頭行から1つだけ保存する。
            # clone() により、価値モデル用には候補行列全体を保持しない。
            if use_baseline:
                context = rows[0, :model.context_width].detach().clone()
                contexts.append(context)

            seats.append(t.player)
            log_probs.append(dist.log_prob(selected))

            if entropy_coef != 0.0:
                entropies.append(dist.entropy() / math.log(len(t.actions)))

            if hasattr(env, "record_entropy"):
                with torch.no_grad():
                    env.record_entropy(dist, len(t.actions))

            k = selected.item()

        if audit_actions is not None:
            audit_actions.append(t.actions[k])
        t = env.step(k)

    if not log_probs:
        return t.winner, None

    log_probs = torch.stack(log_probs)

    # 各手を「選んだ席」の報酬に対応付ける。
    # 先攻が勝った局なら、先攻が選んだ手は +1、後攻の手は -1。
    rewards = log_probs.new_tensor([t.rewards[seat] for seat in seats])

    if use_baseline:
        # 終局後にまとめて計算する。各行の入力は行動選択前の観測だけ。
        values = model.value_net(torch.stack(contexts)).squeeze(-1)

        # 方策側では、価値予測を定数として扱う。
        advantages = rewards - values.detach()
        policy_loss = -(log_probs * advantages).sum()

        # 価値モデルは、その席の最終報酬を予測するように学習する。
        value_loss = (values - rewards).square().sum()
        loss = policy_loss + 0.5 * value_loss
    else:
        # 従来版。比較条件として残す。
        loss = -(log_probs * rewards).sum()

    if entropies:
        loss = loss - entropy_coef * torch.stack(entropies).sum()

    return t.winner, loss


def main():
    from contextlib import nullcontext
    from play_log import LoggedEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hierarchical-fusion", action="store_true")
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--p1", default=ROOT / "w_zikkentai.json")
    parser.add_argument("--p2", default=ROOT / "w_zikkentai.json")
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
    args = parser.parse_args()
    if args.opponents:
        from opponent_pool import prepare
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
    if len(paths) != len(set(paths)):
        parser.error("--before、--output、--log には別々のファイルを指定してください。")
    if args.before and args.before.exists():
        parser.error("--before には新しいファイル名を指定してください。")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    # 入力幅を調べるための初期化は、対戦ログには数えない。
    env = ShadowverseEnv(args.p1, args.p2)
    first = env.reset(args.seed)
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
        upgrade_rotation_weights(state)
        expand_candidate_weights(state, model, EXTRA_WIDTH[args.candidate_features])
        model.load_state_dict(state, strict=True)

    if args.hierarchical_fusion or (args.load and checkpoint.get("hierarchical_fusion", False)):
        if not args.card_embedding or width != 1288:
            parser.error("hierarchical fusion requires H2 with card embedding")
        model.hierarchical = True
    model.to(args.device)
    optim_options = {}
    if args.device == "cuda":
        precision = os.getenv("WB_PRECISION", "fp32")
        if precision not in ("fp32", "tf32", "bf16"):
            parser.error("WB_PRECISION must be fp32, tf32 or bf16")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            parser.error("BF16 unavailable on this GPU")
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        if os.getenv("WB_FUSED_ADAM") == "1":
            optim_options["fused"] = True
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, **optim_options)
    from clip_stats import ClipStats, clip_model_gradients
    clip_stats = ClipStats(max_norm=args.policy_clip) if args.clip_stats else None

    # "x" は新規作成。既存のログを誤って上書きすることを防ぐ。
    log_context = args.log.open("x", encoding="utf-8") if args.log else nullcontext()

    with log_context as stream:
        if stream is not None:
            env = LoggedEnv(args.p1, args.p2, stream)

        if args.before:
            save_policy(model, width, args.before)

        if args.opponents:
            from opponent_pool import train
            train(args, model, optimizer, env, stream, clip_stats)
        elif args.device == "cuda":
            from gpu_train import train_gpu
            train_gpu(args, model, optimizer, env, stream, clip_stats)
        elif args.workers > 1 or args.batch_size > 1:
            from parallel_train import train_parallel
            train_parallel(args, model, optimizer, env, stream, clip_stats=clip_stats)
        else:
            # --workers 1 は従来どおり、1局ごとに重みを更新する。
            from time import perf_counter

            if args.audit_dir:
                import hashlib
                from input_audit import reference,save
                args.audit_dir.mkdir(parents=True,exist_ok=False)
                checkpoint=args.audit_dir / "reference-policy.pt"
                save_policy(model,width,checkpoint)
                model.audit_file=checkpoint.name
                model.audit_file_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                from input_schema import schema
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


if __name__ == "__main__":
    main()
