import hydra
from omegaconf import DictConfig, OmegaConf
from copy import deepcopy
import gc
import wandb
from tqdm import tqdm
from collections import defaultdict
import numpy as np
import torch

from src.common.scenario import SCENARIOS
from src.common.utils import freeze_seed
from src.common.optimizers import get_optimizer, reset_optimizer
from src.common.metrics import (
    get_grad_norm,
    get_l2_norm,
    get_l1_norm,
    get_spectral_norm,
    get_condition_number,
    get_feature_rank,
    get_dormant_ratio,
)
from src.common.models import build_model
from src.common.interventions.resetting import (
    NoReset,
    FullReset,
)
from src.lora.metrics import (
    get_weight_rank,
    get_imbalance,
)
from src.lora.interventions.regularization.balance_regularization import balance_regularization
from src.lora.interventions.regularization.imbalance_regularization import imbalance_regularization


def get_method_name(cfg):
    method_components = []

    if cfg.full_reset:
        method_components.append("full_reset")

    if cfg.finetune_optim.get('weight_decay', False):
        method_components.append(f"l2_reg-{cfg.finetune_optim['weight_decay']:.0e}")

    if cfg.balance_reg['enabled']:
        method_components.append(f"balance_reg-{cfg.balance_reg['coef']:.0e}")

    if cfg.imbalance_reg['enabled']:
        method_components.append(f"imbalance_reg-{cfg.imbalance_reg['coef']:.0e}")

    return '_'.join(method_components) if method_components else 'vanilla'


@hydra.main(config_path="../configs", config_name="task_streaming_lora", version_base=None)
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    freeze_seed(cfg.seed, reproduce=False)

    device = torch.device(cfg.device)
    print(f'Using device: {device}')

    # Initialize scenario
    scenario = SCENARIOS[cfg.scenario.dataset](
        mode=cfg.scenario.mode,
        n_chunks=cfg.scenario.n_chunks,
        train_access=cfg.scenario.train_access,
        test_access=cfg.scenario.test_access,
        aug=cfg.data_augmentation,
        seed=cfg.seed,
    )

    # Initialize model
    model = build_model(cfg.model, scenario.shape, scenario.total_num_classes).to(device)
    init_model = deepcopy(model)

    # Initialize optimizer  
    optimizer = get_optimizer(model, cfg.pretrain_optim)
    target_lr = [param_group['lr'] for param_group in optimizer.param_groups]
    lr_warmup_rate = cfg.pretrain_optim.lr_warmup_rate
    clip_grad = cfg.pretrain_optim.clip_grad
    criterion = torch.nn.CrossEntropyLoss()

    # Initialize reinitializer
    reinitializer = NoReset(model, 1)
    if cfg.full_reset:
        reinitializer = FullReset(model, init_model=init_model, period=np.inf)

    # Initialize wandb
    method_name = get_method_name(cfg)
    wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=method_name,
        config=OmegaConf.to_container(cfg, resolve=True),
        mode="online" if cfg.wandb.enabled else "disabled",
        reinit=True,
    )

    global_epoch = 0
    global_step = 0
    for i_stage in range(scenario.n_chunks):
        trainloader = scenario.set_stage(i_stage, batch_size=cfg.batch_size)

        # LoRA adaptation
        if i_stage == 1 and cfg.lora.rank is not None:
            # Adapt LoRA parameters based on the previous model
            from src.lora.models.tuners import LoraModel
            model = LoraModel(
                model,
                rank=cfg.lora.rank,
                lora_alpha=cfg.lora.alpha,
                lora_dropout=cfg.lora.dropout,
                lora_bias=cfg.lora.bias,
            ).to(device)
            init_model = deepcopy(model)
            print(f"Adapted model with LoRA: {model}")

            # Reinitialize optimizer for LoRA parameters
            optimizer = get_optimizer(model, cfg.finetune_optim)
            target_lr = [param_group['lr'] for param_group in optimizer.param_groups]
            lr_warmup_rate = cfg.finetune_optim.lr_warmup_rate
            clip_grad = cfg.finetune_optim.clip_grad

            # Reset reinitializer for LoRA parameters
            if cfg.full_reset:
                reinitializer = FullReset(model, init_model=init_model, period=np.inf)

        # Reset optimizer
        if cfg.reset_optimizer:
            print(f"Reset optimizer: {optimizer.__class__.__name__}")
            optimizer = reset_optimizer(optimizer)

        # Start training
        pbar = tqdm(range(cfg.scenario.n_epochs), leave=True)
        for epoch in pbar:
            pbar.set_description(f'Stage - {i_stage}, Epoch - {epoch}')

            logging_dict = {}
            training_stats = defaultdict(list)

            # learning rate warmup
            if lr_warmup_rate > 0:
                we = cfg.scenario.n_epochs * lr_warmup_rate
                for i, param_group in enumerate(optimizer.param_groups):
                    if epoch < we:  # increase lr linearly
                        initial_lr = 0.0
                        progress = (epoch + 1) / cfg.scenario.n_epochs
                        current_lr = initial_lr + (target_lr[i] - initial_lr) * progress / lr_warmup_rate
                    else:
                        current_lr = target_lr[i]
                    param_group['lr'] = current_lr

            # Train model one epoch
            for i_step, (inputs, labels) in enumerate(trainloader, 0):
                # Reset
                if global_step > 0:
                    resetting_info = reinitializer.apply(trainloader)
                    logging_dict.update(resetting_info)

                # Update Reset period
                if epoch == 0 and i_step == 0:
                    if cfg.full_reset:
                        reinitializer.update_period(cfg.scenario.n_epochs * len(trainloader))

                # Forward pass
                model.train()
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)

                loss = 0.
                ce_loss = criterion(outputs, labels)
                loss += ce_loss

                # Regularization
                if cfg.balance_reg['enabled'] and i_stage >= 1:
                    balance_loss = balance_regularization(model)
                    loss += cfg.balance_reg['coef'] * balance_loss
                    training_stats['balance_loss'].append(balance_loss.item())
                if cfg.imbalance_reg['enabled'] and i_stage >= 1:
                    imbalance_loss = imbalance_regularization(model)
                    loss += cfg.imbalance_reg['coef'] * imbalance_loss
                    training_stats['imbalance_loss'].append(imbalance_loss.item())
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                if clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                optimizer.step()

                # Logging
                training_stats['ce_loss'].append(ce_loss.item())
                training_stats['loss'].append(loss.item())
                global_step += 1

            # Metrics logging per epoch
            grad_norms = get_grad_norm(model)
            for k, v in grad_norms.items():
                logging_dict[f'grad_norm/{k}'] = v

            l2_norms = get_l2_norm(model)
            for k, v in l2_norms.items():
                logging_dict[f'l2_norm/{k}'] = v

            l1_norms = get_l1_norm(model)
            for k, v in l1_norms.items():
                logging_dict[f'l1_norm/{k}'] = v

            spec_norms = get_spectral_norm(model)
            for k, v in spec_norms.items():
                logging_dict[f'spectral_norm/{k}'] = v

            weight_ranks = get_weight_rank(model)
            for k, v in weight_ranks.items():
                logging_dict[f'weight_rank/{k}'] = v

            cond_numbers = get_condition_number(model)
            for k, v in cond_numbers.items():
                logging_dict[f'condition_number/{k}'] = v

            feature_rank = get_feature_rank(model, trainloader, device)
            logging_dict['train/feature_rank'] = feature_rank

            dormant_ratio = get_dormant_ratio(model, trainloader, device)
            for k, v in dormant_ratio.items():
                logging_dict[f'dormant_neurons/{k}'] = v

            imbalance = get_imbalance(model)
            for k, v in imbalance.items():
                logging_dict[f'imbalance/{k}'] = v

            test_acc = scenario.test(model, device)

            global_epoch += 1
            logging_dict.update({
                'test/acc': test_acc,
                'global_step': global_step, 'global_epoch': global_epoch, 'stage': i_stage,
                **{f'train/{k}': np.mean(v) for k, v in training_stats.items() if len(v) > 0},
            })
            wandb.log(logging_dict)

        torch.cuda.empty_cache()  # Free GPU memory
        gc.collect()  # Force garbage collection

    wandb.finish()


if __name__ == '__main__':
    main()
