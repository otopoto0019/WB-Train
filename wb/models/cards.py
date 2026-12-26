"""Optional card semantics on the existing H2 layout, shared by all rollout paths."""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from wb.environment.python_env import RESOURCES, UNIT_FIELDS, VOCAB
from wb.game.catalog import CARDS

KINDS = ("フォロワー", "スペル", "アミュレット")
CLASSES = ("ニュートラル", "エルフ", "ロイヤル", "ウィッチ", "ドラゴン", "ナイトメア", "ビショップ", "ネメシス")
# Printed text mentions, including conditional and granted effects. These are not
# assertions about the active state of a card or the outcome of a random effect.
TAGS = ("【疾走】", "【突進】", "【守護】", "【必殺】", "【ドレイン】", "【バリア】", "【潜伏】",
        "【融合】", "【ファンファーレ】", "【ラストワード】", "【進化時】", "【超進化時】",
        "【エンハンス", "【スペルブースト", "【アクト】", "【オーラ】", "【カウントダウン",
        "引く", "回復", "ダメージ", "破壊", "消滅", "場に出す", "手札に加える", "選ぶ", "ランダム")
STATIC_WIDTH = 3 + len(KINDS) + len(CLASSES) + len(TAGS)
UNIT_WIDTH = 2 + len(UNIT_FIELDS)
PLAYER_WIDTH = len(RESOURCES) + 3 + 5 * (UNIT_WIDTH + 4 + 2)
HAND = 2 + 2 * PLAYER_WIDTH
ENTITY_WIDTH = 16
POOL_WIDTH = 3 * 2 * ENTITY_WIDTH


def static_table():
    table = torch.zeros(len(VOCAB) + 1, STATIC_WIDTH)
    for cid, card in CARDS.items():
        row = [v / 10 for v in (card["cost"], *card["stats"])]
        row.extend(card["type"] == kind for kind in KINDS)
        row.extend(card["class"] == craft for craft in CLASSES)
        row.extend(tag in card["abilities"] for tag in TAGS)
        table[VOCAB[cid]] = torch.tensor(row)
    return table


def slots(contexts):
    """Hand, own field, opposing field. Dynamic fields occupy disjoint columns."""
    hand = contexts[:, HAND:HAND+63].reshape(-1, 9, 7)
    fields = [F.pad(hand[:, :, 1:], (0, UNIT_WIDTH - 1 + 3))]
    ids = [hand[:, :, 0]]
    for seat in range(2):
        start = 2 + seat * PLAYER_WIDTH + len(RESOURCES) + 3
        end = start + 5 * UNIT_WIDTH
        units = contexts[:, start:end].reshape(-1, 5, UNIT_WIDTH)
        amulets = contexts[:, end:end+20].reshape(-1, 5, 4)
        fields.extend((F.pad(units[:, :, 1:], (6, 3)),
                       F.pad(amulets[:, :, 1:], (6 + UNIT_WIDTH - 1, 0))))
        ids.extend((units[:, :, 0], amulets[:, :, 0]))
    # H2 stores log1p(vocabulary index). Decode in float32 even under autocast.
    indices = torch.cat(ids, 1).float().expm1().round().long()
    return indices, torch.cat(fields, 1)


class CardEncoder(nn.Module):
    def __init__(self, mode, hidden):
        super().__init__()
        if mode not in ("static", "shared", "transformer"):
            raise ValueError(f"unknown card encoder: {mode}")
        self.mode = mode
        self.register_buffer("printed", static_table(), persistent=False)
        identity = hashlib.sha256(str(sorted(VOCAB.items())).encode())
        identity.update(self.printed.numpy().tobytes())
        self.table_sha256 = identity.hexdigest()
        self.static = nn.Linear(STATIC_WIDTH, 8, bias=False)
        if mode != "static":
            self.entity = nn.Sequential(nn.Linear(8 + 6 + UNIT_WIDTH - 1 + 3, 32),
                                        nn.ReLU(), nn.Linear(32, ENTITY_WIDTH), nn.ReLU())
            self.policy = nn.Linear(POOL_WIDTH, hidden, bias=False)

            if mode == "transformer":
                self.add_attention()

    def add_attention(self):
        from wb.models.attention import CardAttention
        self.attention = CardAttention(ENTITY_WIDTH, self.policy.out_features)
        self.mode = "transformer"

    def forward(self, contexts, embedding):
        table = embedding.weight + self.static(self.printed)
        if self.mode == "static":
            return table, None
        ids, dynamic = slots(contexts)
        cards = F.embedding(ids, table, padding_idx=0)
        encoded = self.entity(torch.cat((cards, dynamic), dim=2))
        if self.mode == "transformer":
            encoded, memory = self.attention(encoded, ids == 0)
        encoded = encoded.masked_fill(ids.unsqueeze(-1) == 0, 0)
        # Entity activations are nonnegative, so empty slots never dominate maxima.
        pooled = []
        for zone in encoded.split((9, 10, 10), dim=1):
            pooled.extend((zone.sum(1), zone.amax(1)))
        features = (table, torch.cat(pooled, dim=1))
        return (*features, memory) if self.mode == "transformer" else features


class PooledValue(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.zone = nn.Linear(POOL_WIDTH, base[0].out_features, bias=False)

    def forward(self, contexts, pooled):
        x = self.base[0](contexts) + self.zone(pooled)
        for layer in list(self.base.children())[1:]:
            x = layer(x)
        return x


def attach(model, mode, *, migrate=False):
    if (getattr(model, "input_width", None) != 1288
            or getattr(getattr(model, "card_embedding", None), "embedding_dim", None) != 8):
        raise ValueError("カードエンコーダーには H2 と8次元のカード埋め込みが必要です")
    previous = getattr(model, "cards", None)
    if previous is not None:
        if previous.mode == "shared" and mode == "transformer":
            previous.add_attention()
            return
        if previous.mode != "static" or mode not in ("shared", "transformer"):
            raise ValueError("カードエンコーダーは static → shared → transformer の順で拡張できます")
    model.cards = CardEncoder(mode, model.net[0].out_features)
    if previous is not None:
        model.cards.static = previous.static
    if mode != "static" and hasattr(model, "value_net"):
        model.value_net = PooledValue(model.value_net)
    if migrate:
        # Start a legacy checkpoint at exactly the same logits and baseline.
        if previous is None:
            nn.init.zeros_(model.cards.static.weight)
        if mode != "static":
            nn.init.zeros_(model.cards.policy.weight)
            if hasattr(model, "value_net"):
                nn.init.zeros_(model.value_net.zone.weight)


def encode(model, contexts):
    if hasattr(model, "cards"):
        return model.cards(contexts, model.card_embedding)
    return None


def value_scores(model, contexts, features=None):
    if isinstance(model.value_net, PooledValue):
        if features is None:
            features = encode(model, contexts)
        return model.value_net(contexts, features[1])
    return model.value_net(contexts)
