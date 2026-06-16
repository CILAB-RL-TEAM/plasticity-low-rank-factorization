from typing import Dict
import numpy as np
import torch
from torch import nn

from src.common.models.backbones.vit import Attention


@torch.no_grad()
def get_weight_rank(
    model: nn.Module,
    srank_threshold: float = 0.99,
) -> Dict[str, float]:
    """Get the effective rank of all weight matrices in the model.

    Args:
        model (nn.Module): The model to compute spectral norm for.

    Returns:
        Dict[str, float]: A dictionary with the effective rank of each layer.
    """
    stats = {}
    total_rank = 0.0
    total_effective_rank = 0.0

    factorized_param_names = set()
    combined_params = {}
    for name, m in model.named_modules():
        if isinstance(m, Attention):
            factorized_param_names.add(f"{name}.to_q.weight")
            factorized_param_names.add(f"{name}.to_k.weight")

            heads = m.heads
            dim_head = m.to_q.weight.shape[0] // heads
            Q_heads = m.to_q.weight.view(heads, dim_head, -1)  # (heads, dim_head, dim)
            K_heads = m.to_k.weight.view(heads, dim_head, -1)  # (heads, dim_head, dim)
            for h in range(heads):
                # per-head bilinear form M_h = Q_h^T K_h  (dim, dim)
                combined_params[f"{name}.qk_{h}"] = Q_heads[h].t() @ K_heads[h]

    named_params = {
        n: p for n, p in model.named_parameters()
        if n not in factorized_param_names and p.ndim == 2
    }

    def _get_matrix_rank(matrix):
        # Compute the singular values of the matrix
        S = torch.linalg.svdvals(matrix)

        # Effective rank is the number of normalized singular values
        # such that their cumulative sum is greater than some epsilon.
        assert (S < 0).sum() == 0, "Singular values should be non-negative."
        s_sum = torch.sum(S)

        # Catch case where the regularizer has collapsed the network weights
        # This makes the training not crash entirely when rank collapse occurs
        if np.isclose(s_sum.item(), 0.0):
            # Break tie through random selection of two singular values
            return 0.0, len(S)
        else:
            S_normalized = S / s_sum
            S_cum = torch.cumsum(S_normalized, dim=-1)
            # Get the first index where the rank threshold is exceeded
            k = (S_cum > srank_threshold).nonzero()[0]
            return k.item(), len(S)

    for name, param in list(named_params.items()) + list(combined_params.items()):
        weight_matrix = param.view(param.size(0), -1)
        effective_rank, rank = _get_matrix_rank(weight_matrix)
        stats[name] = effective_rank / rank
        total_rank += rank
        total_effective_rank += effective_rank

    stats['overall'] = total_effective_rank / total_rank if total_rank > 0 else 0.0
    return stats


@torch.no_grad()
def get_imbalance(
    model: nn.Module,
) -> Dict[str, float]:
    stats = {}
    for name, m in model.named_modules():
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

            deviation = (Q_gram - K_gram).norm()
            stats[name] = deviation.item()
    return stats
