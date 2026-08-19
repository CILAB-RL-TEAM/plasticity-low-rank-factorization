from typing import Dict, Tuple, Union
from functools import partial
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
def get_dormant_ratio(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device = torch.device("cpu"),
    sample_size: int = 512,
    mini_batch_size: int = 64,
    threshold: float = 0.0,
    nonlinearity: str = 'relu',
) -> Dict[str, float]:
    """
    Calculate a Dormant Weights ratio for each parameter tensor in the model.

    Args:
        model: The model to compute dormant ratios for.
        dataloader: DataLoader to sample inputs from.
        device: torch.device. Must match the device of the model.
        sample_size: Number of samples to use from the dataloader.
        threshold: Threshold for dormant unit detection.

    Returns:
        Dict[str, float]
    """
    # Sample K samples from the dataloader (kept on CPU until forward pass)
    inputs = []
    for i, data in enumerate(dataloader, 0):
        inputs.append(data[0])
    inputs = torch.cat(inputs, dim=0)
    indices = np.random.permutation(range(inputs.size(0)))[:sample_size]

    # Register hooks to capture pre-activations
    @torch.inference_mode()
    def _get_activation(name: str, activations: Dict[str, torch.Tensor]):
        """Fetches and stores the activations of a network layer."""

        def hook(layer: Union[nn.Linear, nn.Conv2d], input: Tuple[torch.Tensor], output: torch.Tensor) -> None:
            """Get the activations of a layer with nonlinearity applied."""
            if nonlinearity == 'relu':
                activations[name] = nn.functional.relu(output)

        return hook

    activations = {}
    activation_getter = partial(_get_activation, activations=activations)

    # Register hooks for all Conv2d and Linear layers to calculate activations
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            handles.append(module.lora_A.register_forward_hook(activation_getter(f"{name}.lora_A")))
            handles.append(module.lora_B.register_forward_hook(activation_getter(f"{name}.lora_B")))

    # Obtain activations in mini-batches to avoid VRAM overflow on large models
    activation_sums = {}
    activation_counts = {}
    for start in range(0, len(indices), mini_batch_size):
        batch_idx = indices[start:start + mini_batch_size]
        _ = model(inputs[batch_idx].to(device))
        for name, act in activations.items():
            act_cpu = act.detach().cpu()
            if name not in activation_sums:
                activation_sums[name] = act_cpu.abs().sum(dim=0)
                activation_counts[name] = act_cpu.shape[0]
            else:
                activation_sums[name] += act_cpu.abs().sum(dim=0)
                activation_counts[name] += act_cpu.shape[0]

    # Calculate dormant masks
    masks = {}
    for name in activation_sums.keys():
        mean_act = activation_sums[name] / activation_counts[name]
        # Taking the mean here conforms to the expectation under D in the main paper's formula
        if mean_act.ndim == 3:    # Conv layer: (C, H, W) after batch reduction
            score = mean_act.mean(dim=(1, 2))
        elif mean_act.ndim == 2:  # ViT Linear: (seq_len, features) after batch reduction
            score = mean_act.mean(dim=0)
        else:                     # MLP Linear: (features,) after batch reduction
            score = mean_act

        # Divide by activation mean to make the threshold independent of the layer size
        # see https://github.com/google/dopamine/blob/ce36aab6528b26a699f5f1cefd330fdaf23a5d72/dopamine/labs/redo/weight_recyclers.py#L314
        # https://github.com/google/dopamine/issues/209
        normalized_score = score / (score.mean() + 1e-9)

        layer_mask = torch.zeros_like(normalized_score, dtype=torch.bool)
        if threshold > 0.0:
            layer_mask[normalized_score <= threshold] = 1
        else:
            layer_mask[torch.isclose(normalized_score, torch.zeros_like(normalized_score))] = 1
        masks[name] = layer_mask

    # Calculate dormant ratios
    stats = {}
    total_params = 0
    total_dormant_params = 0
    for name, mask in masks.items():
        num_params = mask.numel()
        num_dormant = mask.sum().item()
        ratio = num_dormant / num_params if num_params > 0 else 0.0
        stats[name] = ratio
        total_params += num_params
        total_dormant_params += num_dormant
    overall_ratio = total_dormant_params / total_params if total_params > 0 else 0.0
    stats['overall'] = overall_ratio

    # Remove the hooks again
    for handle in handles:
        handle.remove()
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
