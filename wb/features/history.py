"""History encoding shared by dense and worker feature paths."""
import math
from functools import lru_cache

import numpy as np

from wb.environment.python_env import HISTORY_SIZE, VOCAB

# 履歴は全件をカード別に数え、さらに直近4件の順番と詳細も残す。
# カード番号はカテゴリなので履歴では各ビットに分け、数の大小を強さに見立てない。
RECENT = 4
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


@lru_cache(maxsize=512)
def _history_array(key):
    # 前の相手ターンの情報は同一ターン中に変化しない。キャッシュ本体は公開しない。
    return np.asarray(history_features(key), dtype=np.float32)
