import torch


def get_optimizer(model, cfg):
    weight_decay = cfg.weight_decay

    # start with all of the candidate parameters
    param_dict = {pn: p for pn, p in model.named_parameters()}
    # filter out those that do not require grad
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
    # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
    # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
    decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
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
    'adamw': torch.optim.AdamW,
}