import torch
from torch import nn

from wb.models.policy import EmbeddingPolicy, Policy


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
