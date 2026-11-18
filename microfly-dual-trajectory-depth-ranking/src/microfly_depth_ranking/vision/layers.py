"""模型共用的轻量前馈层。"""
from torch import Tensor, nn

class FeedForward(nn.Module):
    """SwiGLU 前馈层：SiLU(门控投影) × 内容投影，再映射到输出维度。"""

    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int | None = None,
    ) -> None:
        super().__init__()
        output_dim = input_dim if output_dim is None else output_dim
        self.gate_projection = nn.Linear(input_dim, hidden_dim)
        self.value_projection = nn.Linear(input_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.SiLU()

    def forward(self, features: Tensor) -> Tensor:
        # 两条分支都由当前输入产生；门控权重不是限定在 [0,1] 的概率。
        gated = self.activation(self.gate_projection(features))
        content = self.value_projection(features)
        return self.output_projection(gated * content)
