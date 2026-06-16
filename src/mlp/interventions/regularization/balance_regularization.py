import torch

from src.mlp.models.backbones.mlp import LowRankLinear


def balance_regularization(model):
    loss = 0.0
    for m in model.modules():
        if isinstance(m, LowRankLinear):
            U = m.linear_u.weight
            V = m.linear_v.weight
            left_gram = torch.matmul(U, U.t())
            right_gram = torch.matmul(V.t(), V)
            deviation = left_gram - right_gram
            loss += torch.norm(deviation, p='fro') ** 2
    return loss