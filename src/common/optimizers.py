from functools import partial
import torch


def get_optimizer(model, cfg):
    weight_decay = cfg.weight_decay

    hidden_weights = [p for p in model.backbone.parameters() if p.ndim >= 2 and p.requires_grad]
    hidden_gains_biases = [p for p in model.backbone.parameters() if p.ndim < 2 and p.requires_grad]
    head_weights = [p for p in model.head.parameters() if p.ndim >= 2 and p.requires_grad]
    head_biases = [p for p in model.head.parameters() if p.ndim < 2 and p.requires_grad]
    decay_params = hidden_weights
    nodecay_params = hidden_gains_biases + head_weights + head_biases
    optim_groups = [
        {'params': decay_params, 'weight_decay': weight_decay},
        {'params': nodecay_params, 'weight_decay': 0.0}
    ]
    # Create the optimizer with the specified parameter groups
    optimizer = OPTIMIZERS[cfg.optimizer](optim_groups, lr=cfg.lr)
    return optimizer


def reset_optimizer(optimizer):
    optimizer.state.clear()
    return optimizer


OPTIMIZERS = {
    'sgd': torch.optim.SGD,
    'sgdm': partial(torch.optim.SGD, momentum=0.9),
    'adamw': torch.optim.AdamW,
}