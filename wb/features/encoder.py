from functools import lru_cache
from struct import Struct

import numpy as np
import torch

from wb.environment.python_env import OPS, encode_action, encode_model_input
from wb.features.action import (
    EXTRA_WIDTH,
    action_context,
    attacking_units,
    resolve_action,
    slot_features,
)

from wb.features.history import compress, history_features, _history_array

MODE_BY_OFFSET = {size: name for name, size in EXTRA_WIDTH.items()}


@lru_cache(maxsize=4096)
def _action_prefix(action):
    # 盤面に依存しない部分だけを保存。返値は変更しない。
    code, *args = encode_action(action)
    kind = [0.0] * len(OPS)
    kind[code - 1] = 1.0
    return kind + list(map(compress, args))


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


def policy_inputs(t, model):
    """使用する方策に合わせて、従来形式または埋め込み形式を選ぶ。"""
    use_embedding = hasattr(model, "card_embedding")
    width = model.input_width if use_embedding else model.net[0].in_features
    return inputs(t, width=width, raw_ids=use_embedding)
