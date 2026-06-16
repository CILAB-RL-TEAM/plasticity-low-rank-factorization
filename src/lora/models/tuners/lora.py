import math
import torch.nn as nn


class LoraLayer(nn.Module):
    def __init__(
        self,
        base_layer: nn.Module,
        rank: int,
        lora_alpha: int = 8,
        lora_dropout: float = 0.0,
        lora_bias: bool = False,
    ):
        super(LoraLayer, self).__init__()
        self.base_layer = base_layer

        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        in_features, out_features = base_layer.in_features, base_layer.out_features
        self.in_features = in_features
        self.out_features = out_features

        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=lora_bias)
        self.scaling = lora_alpha / rank

        if lora_dropout > 0.0:
            self.dropout = nn.Dropout(p=lora_dropout)
        else:
            self.dropout = nn.Identity()

        self.reset_lora_parameters()

    def forward(self, x):
        result = self.base_layer(x)
        result = result + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return result

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        if self.lora_B.bias is not None:
            nn.init.zeros_(self.lora_B.bias)