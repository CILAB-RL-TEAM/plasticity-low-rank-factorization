import torch.nn as nn

from src.common.models.heads.base import BaseHead


class LinearHead(BaseHead):
    name = 'linear'

    def __init__(self,
                 in_shape,
                 output_size):

        in_shape = in_shape if isinstance(in_shape, int) else in_shape[0]
        super().__init__(in_shape, output_size)
        self.fc = nn.Linear(in_shape, output_size)

    def forward(self, x):
        """
        [params] x (torch.Tensor: (n, in_features))
        [returns] x (torch.Tensor: (n, output_size))
        """
        x = self.fc(x)
        return x