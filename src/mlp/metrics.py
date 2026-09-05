from typing import Dict
import numpy as np
import torch
from torch import nn

from src.mlp.models.backbones.mlp import LowRankLinear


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

    combined_params = {}
    for name, m in model.named_modules():
        if isinstance(m, LowRankLinear):
            combined_params[name] = torch.matmul(m.linear_v.weight, m.linear_u.weight)

    def _get_matrix_rank(matrix):
        # Compute the singular values of the matrix
        S = torch.linalg.svdvals(matrix)

        # Catch case where training has diverged and weights contain NaN/Inf;
        # effective rank is undefined in that case, so surface it instead of crashing.
        if torch.isnan(S).any() or torch.isinf(S).any():
            return float('nan'), len(S)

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

    for name, param in combined_params.items():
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
        if isinstance(m, LowRankLinear):
            left_gramian = m.linear_u.weight @ m.linear_u.weight.t()
            right_gramian = m.linear_v.weight.t() @ m.linear_v.weight
            diff = torch.norm(left_gramian - right_gramian, p='fro')
            stats[name] = diff.item()
    return stats
