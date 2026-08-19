from typing import Dict, Union, Tuple
from functools import partial
import numpy as np
import torch
from torch import nn


@torch.no_grad()
def get_grad_norm(
    model: nn.Module,
) -> Dict[str, float]:
    """Get the gradient norm statistics (min, mean, max) of all layers in the model.

    Args:
        model (nn.Module): The model to compute gradient norms for.

    Returns:
        Dict[str, float]: A dictionary with min, mean, max gradient norms.
    """
    grad_norms = []
    stats = {}
    for name, module in model.named_modules():
        grad = None
        if hasattr(module, 'weight'):
            weight = module.weight
            grad = getattr(weight, 'grad', None)
        if grad is not None:
            grad_norm = grad.detach().data.norm(2)
            grad_norms.append(grad_norm)
            stats[name] = grad_norm.item()
    grad_norms = torch.stack(grad_norms)
    stats['min_grad_norm'] = torch.min(grad_norms).item()
    stats['mean_grad_norm'] = torch.mean(grad_norms).item()
    stats['max_grad_norm'] = torch.max(grad_norms).item()

    return stats


@torch.no_grad()
def get_l2_norm(
    model: nn.Module,
) -> Dict[str, float]:
    """Get the L2 norm of all layers in the model.

    Args:
        model (nn.Module): The model to compute L2 norm for.

    Returns:
        Dict[str, float]: A dictionary with the total L2 norm.
    """
    stats = {}
    total_l2_norm = 0.0

    for name, module in model.named_modules():
        if hasattr(module, 'weight'):
            weight = module.weight
            l2_norm = torch.norm(weight, p=2).item()
            stats[name] = l2_norm
            total_l2_norm += l2_norm

    stats['total_l2_norm'] = total_l2_norm
    return stats


@torch.no_grad()
def get_l1_norm(
    model: nn.Module,
) -> Dict[str, float]:
    """Get the L1 norm of all layers in the model.

    Args:
        model (nn.Module): The model to compute L1 norm for.

    Returns:
        Dict[str, float]: A dictionary with the total L1 norm.
    """
    stats = {}
    total_l1_norm = 0.0

    for name, module in model.named_modules():
        if hasattr(module, 'weight'):
            weight = module.weight
            l1_norm = torch.norm(weight, p=1).item()
            stats[name] = l1_norm
            total_l1_norm += l1_norm

    stats['total_l1_norm'] = total_l1_norm
    return stats


@torch.no_grad()
def get_spectral_norm(
    model: nn.Module,
) -> Dict[str, float]:
    """Get the spectral norm of all layers in the model.

    Args:
        model (nn.Module): The model to compute spectral norm for.

    Returns:
        Dict[str, float]: A dictionary with the total spectral norm.
    """
    stats = {}
    total_spectral_norm = 0.0

    for name, module in model.named_modules():
        if hasattr(module, 'weight'):
            weight = module.weight
            weight_matrix = weight.view(weight.size(0), -1)
            u, s, v = torch.svd(weight_matrix)
            spectral_norm = s[0].item()
            stats[name] = spectral_norm
            total_spectral_norm += spectral_norm

    stats['total_spectral_norm'] = total_spectral_norm
    return stats


@torch.no_grad()
def get_condition_number(
    model: nn.Module,
) -> Dict[str, float]:
    """Get the condition number of all layers in the model.

    Args:
        model (nn.Module): The model to compute condition number for.

    Returns:
        Dict[str, float]: A dictionary with the total condition number.
    """
    stats = {}
    total_condition_number = 0.0

    for name, module in model.named_modules():
        if hasattr(module, 'weight'):
            weight = module.weight
            weight_matrix = weight.view(weight.size(0), -1)
            u, s, v = torch.svd(weight_matrix)
            condition_number = (s[0] / s[-1]).item() if s[-1] > 0 else float('inf')
            stats[name] = condition_number
            total_condition_number += condition_number

    stats['total_condition_number'] = total_condition_number
    return stats


@torch.no_grad()
def get_feature_rank(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device = torch.device("cpu"),
    sample_size: int = 512,
    mini_batch_size: int = 64,
    srank_threshold: float = 0.99,
) -> torch.Tensor:
    """Calculate feature rank statistics.

    Args:
        model: The model to compute feature rank for.
        dataloader: DataLoader to sample inputs from.
        device: torch.device. Must match the device of the model.
        sample_size: Number of samples to use from the dataloader.

    Returns:
        torch.Tensor: Effective feature rank ratio.
    """
    # Sample K samples from the dataloader (kept on CPU until forward pass)
    inputs = []
    for i, data in enumerate(dataloader, 0):
        inputs.append(data[0])
    inputs = torch.cat(inputs, dim=0)
    indices = np.random.permutation(range(inputs.size(0)))[:sample_size]

    # Obtain feature in mini-batches to avoid VRAM overflow on large models
    features_list = []
    for start in range(0, len(indices), mini_batch_size):
        batch_idx = indices[start:start + mini_batch_size]
        features_list.append(model.encode(inputs[batch_idx].to(device)))
    features = torch.cat(features_list, dim=0)
    feature = features.view(features.size(0), -1)

    # Catch case where the network has collapsed
    if torch.isnan(feature).any():
        return torch.zeros(1)

    # Compute the singular values of the feature matrix
    S = torch.linalg.svdvals(feature)

    # Effective feature rank is the number of normalized singular values
    # such that their cumulative sum is greater than some epsilon.
    assert (S < 0).sum() == 0, "Singular values should be non-negative."
    s_sum = torch.sum(S)

    # Catch case where the regularizer has collapsed the network features
    # This makes the training not crash entirely when rank collapse occurs
    if np.isclose(s_sum.item(), 0.0):
        # Break tie through random selection of two singular values
        return torch.zeros(1)
    else:
        S_normalized = S / s_sum
        S_cum = torch.cumsum(S_normalized, dim=-1)
        # Get the first index where the rank threshold is exceeded
        k = (S_cum > srank_threshold).nonzero()[0]
        return k / len(S)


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
        if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(activation_getter(name)))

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