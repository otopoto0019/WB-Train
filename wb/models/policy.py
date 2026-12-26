import torch
from torch import nn

from wb.environment.python_env import VOCAB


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

    def hierarchical_scores(self, moves, groups, count, predict, contexts=None):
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
        if hasattr(self, "fusion_count"):
            conditional = self.fusion_count(contexts, self.card_embedding, moves[single], source[one],
                                            counts, source, valid.sum(1), subset)
        else:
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
                                            lambda keep: self.dense_scores(rows[keep]), rows[:1, :1140])
        return self.dense_scores(rows)

    def dense_scores(self, rows):
        # 最後の40要素を [候補数, 10枠, 4項目] に戻す。
        slots = rows[:, -40:].reshape(-1, 10, 4)

        # 各枠の先頭が語彙番号。Embeddingの添字には整数型を使う。
        ids = slots[:, :, 0].long()
        if hasattr(self, "cards"):
            features = self.cards(rows[:, :1140], self.card_embedding)
            table, pooled = features[:2]
            vectors = nn.functional.embedding(ids, table, padding_idx=0)
        else:
            pooled = None
            vectors = self.card_embedding(ids)

        # 各枠を [埋め込み8要素, コスト, 攻撃力, 体力] にする。
        details = torch.cat((vectors, slots[:, :, 1:]), dim=2).flatten(1)

        # 元の40要素を新しい110要素で置換し、既存の採点処理に渡す。
        inputs = torch.cat((rows[:, :-40], details), dim=1)
        if pooled is None:
            return super().forward(inputs)
        x = self.net[0](inputs) + self.cards.policy(pooled)
        if self.cards.mode == "transformer":
            x = x + self.cards.attention.cross(inputs[:, 1140:], features[2], None)
        for layer in list(self.net.children())[1:]:
            x = layer(x)
        return x.squeeze(-1)
