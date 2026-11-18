"""按视网膜位置排列的 FlyVis 读出。"""
from dataclasses import dataclass
from torch import Tensor

@dataclass(frozen=True)
class RetinalTokens:
    """特征 [B,P,D]，单位视线 [B,P,3]，当前测量覆盖率 [B,P]。

    每个 token 对应一个视网膜位置，方向为该位置的单位视线。
    coverage=0 表示当前缺测，历史特征仍然存在。
    """

    features: Tensor
    directions: Tensor
    coverage: Tensor
