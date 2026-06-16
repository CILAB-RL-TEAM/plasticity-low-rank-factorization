import torch

from src.lora.models.tuners.lora import LoraLayer


def imbalance_regularization(model):
    loss = 0.0
    for m in model.modules():
        if isinstance(m, LoraLayer):
            A = m.lora_A.weight  # (rank, dim_in)
            B = m.lora_B.weight  # (dim_out, rank)
            outdim, r = B.shape
            A_gram = torch.matmul(A, A.t())
            B_gram = torch.matmul(B.t(), B)
            deviation = A_gram - B_gram * r / outdim
            loss += (deviation ** 2).sum()
    return loss