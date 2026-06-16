import torch

from src.common.models.backbones.vit import Attention


def balance_regularization(model):
    loss = 0.0
    for m in model.modules():
        if isinstance(m, Attention):
            Q = m.to_q.weight  # (heads * dim_head, dim)
            K = m.to_k.weight  # (heads * dim_head, dim)

            heads = m.heads
            dim_head = Q.shape[0] // heads

            Q_heads = Q.view(heads, dim_head, -1)   # (heads, dim_head, dim)
            K_heads = K.view(heads, dim_head, -1)   # (heads, dim_head, dim)

            # per-head left Gram: Q_h Q_h^T and K_h K_h^T  →  (heads, dim_head, dim_head)
            Q_gram = torch.bmm(Q_heads, Q_heads.transpose(1, 2))
            K_gram = torch.bmm(K_heads, K_heads.transpose(1, 2))

            deviation = Q_gram - K_gram
            loss += (deviation ** 2).sum()
    return loss