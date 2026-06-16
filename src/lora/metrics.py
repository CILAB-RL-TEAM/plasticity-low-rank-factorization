from typing import Dict
import numpy as np
import torch
from torch import nn

from src.lora.models.tuners.lora import LoraLayer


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
    merged_params = {}
    for name, m in model.named_modules():
        if isinstance(m, LoraLayer):
            factorized_param_names.add(f"{name}.lora_A.weight")
            factorized_param_names.add(f"{name}.lora_B.weight")
            combined_param = m.lora_B.weight @ m.lora_A.weight  # (dim_out, dim_in)
            combined_params[f"{name}.lora_layer.weight"] = combined_param
            merged_params[f"{name}.merged_layer.weight"] = m.base_layer.weight + combined_param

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

    for name, param in list(named_params.items()) + list(combined_params.items()) + list(merged_params.items()):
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
        if isinstance(m, LoraLayer):
            A = m.lora_A.weight  # (rank, dim_in)
            B = m.lora_B.weight  # (dim_out, rank)
            A_gram = torch.matmul(A, A.t())
            B_gram = torch.matmul(B.t(), B)
            deviation = (A_gram - B_gram).norm()
            stats[name] = deviation.item()
    return stats
