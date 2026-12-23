"""全学習経路で同じパラメータ集合を計測・クリップする。"""
import math

import torch


def policy_parameters(model):
    """価値モデルを除く方策パラメータ（カード埋め込みも含む）。"""
    value_ids = {id(p) for p in model.value_net.parameters()} if hasattr(model, "value_net") else set()
    return tuple(p for p in model.parameters() if id(p) not in value_ids)


def clip_model_gradients(model, max_norm=1.0):
    """方策と価値を独立にL2ノルムで制限する。"""
    torch.nn.utils.clip_grad_norm_(policy_parameters(model), max_norm)
    if hasattr(model, "value_net"):
        torch.nn.utils.clip_grad_norm_(model.value_net.parameters(), max_norm)


@torch.no_grad()
def grad_norm(parameters):
    """モジュールまたはパラメータ集合のクリップ前L2ノルム。"""
    if isinstance(parameters, torch.nn.Module):
        parameters = parameters.parameters()
    norms = [p.grad.detach().norm(2) for p in parameters if p.grad is not None]
    return torch.stack(norms).norm(2).item() if norms else 0.0


class NormStats:
    """Welford法で更新間の平均と標準偏差を蓄積する。"""
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.maximum = 0.0
        self.clips = 0
        self.scale_sum = 0.0

    def add(self, norm, limit):
        self.count += 1
        delta = norm - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (norm - self.mean)
        self.maximum = max(self.maximum, norm)
        self.clips += int(norm > limit)
        self.scale_sum += min(1.0, limit / (norm + 1e-6))

    def report(self, label):
        n = self.count
        return [
            f"{label}の平均ノルム: {self.mean:.4f}",
            f"{label}のノルム標準偏差: {math.sqrt(max(0.0, self.m2 / n)):.4f}",
            f"{label}の最大ノルム: {self.maximum:.4f}",
            f"{label}の閾値超過: {self.clips}/{n} ({self.clips / n:.1%})",
            f"{label}の平均クリップ係数: {self.scale_sum / n:.4f}",
        ]


class ClipStats:
    def __init__(self, max_norm=1.0):
        self.max_norm = max_norm
        self.policy = NormStats()
        self.value = NormStats()
        self.joint_clips = 0
        self.extra_clips = 0
        self.extra_scale_sum = 0.0

    def record(self, model):
        """勾配を変更せず、平均化後・クリップ直前に計測する。"""
        policy = grad_norm(policy_parameters(model))
        has_value = hasattr(model, "value_net")
        value = grad_norm(model.value_net) if has_value else 0.0
        joint = math.hypot(policy, value)
        if not math.isfinite(joint):
            raise FloatingPointError(f"有限でない勾配を検出: policy={policy}, value={value}")
        self.policy.add(policy, self.max_norm)
        if has_value:
            self.value.add(value, self.max_norm)
            # 参考値: 方策と価値を仮に一括クリップした場合。
            if joint > self.max_norm:
                self.joint_clips += 1
                if 0.0 < policy <= self.max_norm:
                    self.extra_clips += 1
                    self.extra_scale_sum += self.max_norm / (joint + 1e-6)

    def report(self):
        n = self.policy.count
        if n == 0:
            return "勾配クリップ統計: 更新なし"
        lines = ["--- 勾配クリップ統計（更新単位） ---", f"測定した更新数: {n}"]
        lines += self.policy.report("方策（Embeddingがあれば含む）")
        if self.value.count:
            lines += self.value.report("価値")
            lines += [
                "--- 参考: 仮に方策と価値を一括クリップした場合（実際には個別） ---",
                f"合算で閾値超過: {self.joint_clips}/{n} ({self.joint_clips / n:.1%})",
                f"方策単独なら不要だったクリップ: {self.extra_clips}/{n} ({self.extra_clips / n:.1%})",
            ]
            if self.extra_clips:
                lines.append(f"その場合の仮想平均倍率: {self.extra_scale_sum / self.extra_clips:.3f}")
        return "\n".join(lines)
