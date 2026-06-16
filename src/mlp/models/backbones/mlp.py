from functools import partial
import torch.nn as nn
from einops import rearrange

from src.common.models.backbones import BaseBackbone
from src.common.models.layers import init_activation


class LowRankLinear(nn.Module):
    def __init__(self, in_features, out_features, rank, bias=True):
        super(LowRankLinear, self).__init__()
        self.rank = rank
        self.linear_u = nn.Linear(in_features, rank, bias=False)
        self.linear_v = nn.Linear(rank, out_features, bias=bias)

    def forward(self, x):
        x = self.linear_u(x)
        x = self.linear_v(x)
        return x


class MLP(BaseBackbone):
    name = "mlp"

    def __init__(self,
                 in_shape,
                 hidden_dim,
                 bias=True,
                 activ_type='relu',
                 low_rank=None):

        super(MLP, self).__init__(in_shape)
        c, h, w = self.in_shape
        in_channel = c * h * w

        linear_cls = partial(LowRankLinear, rank=low_rank) if low_rank is not None else nn.Linear
        self.layer1 = nn.Sequential(
            linear_cls(in_channel, hidden_dim, bias=bias),
            init_activation(activ_type=activ_type),
        )
        self.layer2 = nn.Sequential(
            linear_cls(hidden_dim, hidden_dim, bias=bias),
            init_activation(activ_type=activ_type),
        )

    def forward(self, x):
        n, c, h, w = x.shape
        x = rearrange(x, 'n c h w -> n (c h w)')
        x = self.layer1(x)
        x = self.layer2(x)
        return x