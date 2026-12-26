"""Single-episode policy learning."""
import math

import torch
from torch.distributions import Categorical

from wb.features.encoder import policy_inputs
from wb.models.cards import value_scores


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
        values = value_scores(model, torch.stack(contexts)).squeeze(-1)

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
