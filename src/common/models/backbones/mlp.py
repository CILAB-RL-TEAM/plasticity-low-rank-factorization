from functools import partial
import torch.nn as nn
from einops import rearrange

from src.common.models.backbones import BaseBackbone
from src.common.models.layers import init_activation


class MLP(BaseBackbone):
    name = "mlp"

    def __init__(self,
                 in_shape,
                 hidden_dim,
                 bias=True,
                 activ_type='relu'):

        super(MLP, self).__init__(in_shape)
        c, h, w = self.in_shape
        in_channel = c * h * w

        self.layer1 = nn.Sequential(
            nn.Linear(in_channel, hidden_dim, bias=bias),
            init_activation(activ_type=activ_type),
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=bias),
            init_activation(activ_type=activ_type),
        )

    def forward(self, x):
        n, c, h, w = x.shape
        x = rearrange(x, 'n c h w -> n (c h w)')
        x = self.layer1(x)
        x = self.layer2(x)
        return x