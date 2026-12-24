import torch

def group_metadata(scores, sizes, count=None):
    lengths = torch.as_tensor(sizes, device=scores.device, dtype=torch.long)
    offsets = lengths.cumsum(0) - lengths
    groups = torch.repeat_interleave(torch.arange(len(sizes), device=scores.device),
                                     lengths, output_size=scores.shape[0] if count is None else count)
    return offsets, lengths, groups


def flat_log_probs(scores, sizes, choices, metadata=None):
    # 各局面の候補を連続して並べてある。選択手の番号は局面内で0始まり。
    offsets, lengths, groups = metadata or group_metadata(scores, sizes)
    maxima = scores.new_full((len(sizes),), -float("inf"))
    maxima.scatter_reduce_(0, groups, scores.detach(), reduce="amax")
    shifted = scores - maxima[groups]
    sums = scores.new_zeros(len(sizes)).scatter_add_(0, groups, shifted.exp())
    return shifted[offsets + choices] - sums.log()


def flat_log_probs_and_entropy(scores, sizes, choices, metadata=None):
    """
    パディングなしで以下を同時に計算する。

    log_probs:
        選択した行動の対数確率

    entropy:
        各局面のエントロピー

    normalized_entropy:
        各局面の正規化エントロピー
    """

    offsets, lengths, groups = metadata or group_metadata(scores, sizes)
    maxima = scores.new_full(
        (len(sizes),),
        -float("inf"),
    )

    maxima.scatter_reduce_(
        0,
        groups,
        scores.detach(),
        reduce="amax",
    )

    shifted = scores - maxima[groups]

    exp_scores = shifted.exp()

    # 局面ごとに exp(score) の総和を求める。
    sums = scores.new_zeros(len(sizes)).scatter_add_(
        0,
        groups,
        exp_scores,
    )

    log_sums = sums.log()

    # 全合法手の対数確率
    all_log_probs = shifted - log_sums[groups]

    # 全合法手の選択確率
    probs = exp_scores / sums[groups]

    # 実際に選択された行動の対数確率
    log_probs = all_log_probs[offsets + choices]

    # H = -Σ p log(p)
    entropy = scores.new_zeros(len(sizes)).scatter_add_(
        0,
        groups,
        -(probs * all_log_probs),
    )

    # H_norm = H / log(N)
    # 合法手が1種類の場合はエントロピーを0とする。
    max_entropy = lengths.clamp_min(2).to(
        dtype=scores.dtype
    ).log()

    normalized_entropy = entropy / max_entropy

    return log_probs, entropy, normalized_entropy


class FlatPolicyLoss(torch.autograd.Function):
    """First-order learner loss. Advantages are detached training targets."""
    @staticmethod
    def forward(ctx, scores, offsets, lengths, groups, choices, advantage, coef):
        maxima = scores.new_full(lengths.shape, -float("inf"))
        maxima.scatter_reduce_(0, groups, scores, reduce="amax")
        shifted = scores - maxima[groups]
        weights = shifted.exp()
        sums = scores.new_zeros(lengths.shape).scatter_add_(0, groups, weights)
        probs = weights / sums[groups]
        selected = offsets + choices
        logs = sums.log()
        loss = ((logs - shifted[selected]) * advantage).sum()
        normalized = scores.new_zeros(())
        if coef:
            logp = shifted - logs[groups]
            entropy = scores.new_zeros(lengths.shape).scatter_add_(0, groups, -probs * logp)
            scale = lengths.clamp_min(2).to(scores.dtype).log()
            normalized = (entropy / scale).sum()
            loss = loss - coef * normalized
            # d(-H)/dz = p * (log p + H). Combine with policy gradient.
            factor = torch.addcmul(advantage[groups], logp + entropy[groups], (coef / scale)[groups])
        else:
            factor = advantage[groups]
        grad = (probs * factor).scatter_add_(0, selected, -advantage)
        ctx.save_for_backward(grad)
        ctx.mark_non_differentiable(normalized)
        return loss, normalized

    @staticmethod
    def backward(ctx, upstream, unused):
        return upstream * ctx.saved_tensors[0], None, None, None, None, None, None


class TrainingScores:
    """
    パディングなしで方策勾配と
    エントロピー正則化を計算する。
    """

    def __init__(self, scores, sizes, metadata=None):
        self.metadata = metadata
        self.scores = scores
        self.sizes = sizes

    def log_prob(self, choices):
        # 従来の高速計算
        return flat_log_probs(
            self.scores,
            self.sizes,
            choices, self.metadata,
        )

    def log_prob_and_entropy(self, choices):
        # エントロピー正則化を使用する場合
        return flat_log_probs_and_entropy(
            self.scores,
            self.sizes,
            choices, self.metadata,
        )
