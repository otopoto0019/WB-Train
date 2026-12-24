"""学習入力を変更せず、対戦を人が読めるUTF-8テキストに記録する。"""
from collections import defaultdict
import math

from wb.environment.python_env import ShadowverseEnv
from wb.game.catalog import CARDS


# ログの平均を正しく計算するため、各局の合計値と件数を親で合算する。
TOTALS = (
    "completed", "turn_total", "entropy_total",
    "normalized_entropy_total", "entropy_count",
)
PAIRS = ("hp_total", "rights_used", "rights_available")


def game_log(env):
    values = {key: getattr(env, key) for key in TOTALS + PAIRS}
    return env.stream.getvalue(), (values, dict(env.pp_stats))


def merge_stats(env, stats):
    """1局分のログ集計を、親が持つ全対局の集計に加える。"""
    values, pp = stats

    for key in TOTALS:
        setattr(env, key, getattr(env, key) + values[key])

    for key in PAIRS:
        for i, value in enumerate(values[key]):
            getattr(env, key)[i] += value

    for key, (total, count) in pp.items():
        env.pp_stats[key][0] += total
        env.pp_stats[key][1] += count


class LogMixin:
    def __init__(self, p1, p2, stream, seats=("学習モデル", "学習モデル"), *, _decks=None):
        super().__init__(p1, p2, _decks=_decks)
        self.stream = stream
        self.seats = seats
        self.game_number = 0
        # 全試合の集計。PPは自分のターン番号と先後で分ける。
        self.completed = 0
        self.turn_total = 0
        self.pp_stats = defaultdict(lambda: [0, 0])
        self.hp_total = [0, 0]  # 勝者、敗者
        self.rights_used = [0, 0]  # EP、SEP
        self.rights_available = [0, 0]
        self.entropy_total = 0.0
        self.normalized_entropy_total = 0.0
        self.entropy_count = 0
        self.time_total = 0.0
        self.time_count = 0

    def reset(self, seed=None):
        t = super().reset(seed)
        self.game_number += 1
        self.move_number = 0
        self.previous = t
        self._used = [0, 0]
        self._available = [sum(p.ep for p in self._game.players),
                           sum(p.sep for p in self._game.players)]
        print(f"第{self.game_number}局  seed={self._game.seed}  "
              f"P1={self.seats[0]}  P2={self.seats[1]}", file=self.stream)
        return t

    def step(self, action_index):
        t = self.previous
        # 対象の番号や手札の位置は、行動を実行すると移動し得る。
        # 表示名を実行前に取得し、成功した行動だけを出力する。
        if t.done or not 0 <= action_index < len(t.actions):
            return super().step(action_index)
        move = t.actions[action_index]
        hand = t.observation["hand"]
        if move[0] == "replace":
            names = [f"{k+1}.{CARDS[hand[k]['id']]['name']}" for k in move[1:]]
            label = "引き直し " + ("、".join(names) if names else "全キープ")
        else:
            label = " ".join(self._game.label(move).splitlines())
            if move[0] in ("play", "alternative"):
                source = CARDS[hand[move[1]]["id"]]["name"]
                if source not in label:
                    label = source + " " + label

        # ターン終了でPPが更新される前に、実際の残りPPを保存する。
        own = t.observation["self"]
        rights_before = [(p.ep, p.sep) for p in self._game.players]
        result = super().step(action_index)
        if move[0] == "end" and not t.observation["mulligan"]:
            entry = self.pp_stats[(own["turn"], t.player)]
            entry[0] += own["pp"]
            entry[1] += 1

        # 現行エンジンでは evo/super が各1権利を消費する。
        # 回復を伴う進化でも、消費を加味した残量差から回復量を求める。
        for seat, player in enumerate(self._game.players):
            for i, (old, new) in enumerate(zip(rights_before[seat], (player.ep, player.sep))):
                spent = int(seat == t.player and move[0] == ("evo", "super")[i])
                self._used[i] += spent
                self._available[i] += max(0, new - old + spent)
        self.previous = result
        self.move_number += 1
        phase = "初手" if t.observation["mulligan"] else f"T{t.observation['self']['turn']}"
        p1, p2 = self._game.players
        print(f"{self.move_number:03} {phase} P{t.player+1} {label}  "
              f"| 行動={move!r} | 実行後 HP(P1/P2)={p1.hp}/{p2.hp} "
              f"PP(P1/P2)={p1.pp}/{p2.pp}", file=self.stream)
        if result.done:
            self.completed += 1
            # Tは各席自身のターン番号。大きい方を決着ターンとする。
            self.turn_total += max(p1.turn, p2.turn)
            self.hp_total[0] += self._game.players[result.winner].hp
            self.hp_total[1] += self._game.players[1-result.winner].hp
            for i in range(2):
                self.rights_used[i] += self._used[i]
                self.rights_available[i] += self._available[i]
            print(f"勝者 P{result.winner+1} ({self.seats[result.winner]})\n",
                  file=self.stream, flush=True)
        return result

    def record_entropy(self, dist, candidates):
        """合法手が複数ある場合のみ、方策分布のエントロピーを記録。"""
        if candidates > 1:
            self.add_entropy(dist.entropy().detach().item(), candidates)

    def add_entropy(self, h, candidates):
        self.entropy_total += h
        self.normalized_entropy_total += h / math.log(candidates)
        self.entropy_count += 1

    def record_episode_time(self, seconds):
        self.time_total += seconds
        self.time_count += 1

    def write_summary(self, training=True):
        """既存の対戦ログと同じストリームの末尾に集計を出力する。"""
        def avg(total, count, suffix=""):
            return f"{total / count:.4f}{suffix}" if count else "N/A"

        def rate(i):
            used, available = self.rights_used[i], self.rights_available[i]
            return f"{used / available:.2%} ({used}/{available})" if available else "N/A"

        def line(text=""):
            print(text, file=self.stream)

        line("=" * 60)
        line("全対局の集計")
        line(f"対局数: {self.completed}")
        line(f"平均決着ターン数: {avg(self.turn_total, self.completed)}")
        line("各ターンの平均未使用PP（ターン終了手の実行直前、終了手を選ばず決着したターンは除外）")
        line("ターン | 先攻 平均(件数) | 後攻 平均(件数) | 全体 平均(件数)")
        for turn in sorted({turn for turn, seat in self.pp_stats}):
            a, b = (self.pp_stats.get((turn, seat), (0, 0)) for seat in (0, 1))
            line(f"T{turn:02} | {avg(*a)} ({a[1]}) | {avg(*b)} ({b[1]}) | "
                 f"{avg(a[0]+b[0], a[1]+b[1])} ({a[1]+b[1]})")
        line(f"勝利時のリーダー残りHP（平均）: {avg(self.hp_total[0], self.completed)}")
        line(f"敗北時のリーダー残りHP（平均・負値も保持）: {avg(self.hp_total[1], self.completed)}")
        line(f"進化権使用率: {rate(0)}")
        line(f"超進化権使用率: {rate(1)}")
        line("権利使用率の分母: 両席の初期権利と実際の回復分の合計（進化可能ターン前の決着も含む）")
        line(f"行動選択確率の平均エントロピー（自然対数）: {avg(self.entropy_total, self.entropy_count)}")
        line(f"平均正規化エントロピー: {avg(self.normalized_entropy_total, self.entropy_count)}")
        line(f"エントロピー集計対象: {self.entropy_count} 選択（合法手が1個の手を除く、初手交換を含む）")
        if not training:
            line("比較時のエントロピーはスコアのsoftmax分布。実際の行動はargmaxで選択。")
        label = "学習処理" if training else "評価処理"
        line(f"1試合あたりの{label}時間: {avg(self.time_total, self.time_count, ' 秒')}")
        line("処理時間はログ書き込みを含む。学習時は逆伝播と重み更新も含む。")
        line("=" * 60)
        self.stream.flush()


class LoggedEnv(LogMixin, ShadowverseEnv):
    pass
