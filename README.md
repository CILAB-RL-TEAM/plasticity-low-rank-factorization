# Factor Imbalance and Plasticity Loss in Low-Rank Factorized Networks


This repository is an official PyTorch implementation of the paper, *"Factor Imbalance and Plasticity Loss in Low-Rank Factorized Networks"*, ICML 2026 Workshop on Continual Adaptation at Scale: Towards Sustainable AI (CATS).


## Installation

**Requirements:** Python ≥ 3.8, PyTorch ≥ 2.0.0

```bash
conda env create -f requirements.yaml
conda activate plasticity
```


## Repository Structure

```
plasticity-low-rank-factorization/
├── requirements.yaml
├── scripts/                        # Shell scripts for all experiment settings
│   ├── task_streaming/             # Task-streaming scenario scripts
│   ├── class_incremental/          # Class-incremental scenario scripts
│   └── sample_incremental/         # Sample-incremental scenario scripts
└── src/
    ├── common/                     # Shared utilities, datasets, metrics, base models
    ├── configs/                    # Hydra configs (scenario × model)
    ├── mlp/                        # Low-rank MLP experiments
    ├── lora/                       # LoRA-based experiments
    └── vit/                        # Vision Transformer experiments
```


## Experiments

### Scenarios

| Scenario | Description | Dataset |
|----------|-------------|---------|
| **Task Streaming** | Sequential tasks with hard task boundaries; limited access to past data | CIFAR-100 (10 tasks) |
| **Class-Incremental** | New classes are introduced at each stage | CIFAR-100 (10 tasks) |
| **Sample-Incremental** | Same class set across stages but different data partitions | CIFAR-100 (10 tasks) |

### Models and Interventions

We study three model families, each paired with four intervention strategies:

| Model | Description |
|-------|-------------|
| **Low-Rank MLP** | Two-layer MLP with weight matrices decomposed as `W = UV` |
| **LoRA** | Pre-trained backbone with frozen weights; only low-rank residuals `ΔW = BA` are updated |
| **ViT** | Vision Transformer with attention layers analyzed for rank collapse |

| Intervention | Applies to | Description |
|-------------|------------|-------------|
| **Vanilla** | All | No regularization; baseline |
| **Balance Reg** | MLP, LoRA, ViT | Penalizes `‖UUᵀ - VᵀV‖_F²` to equalize factor norms |
| **Imbalance Reg** | LoRA | Accounts for asymmetric dimensions: `‖AAᵀ - BᵀB · r/d‖²` |
| **Full Reset** | All | Reinitializes all weights at each stage boundary |

### Running Experiments

Each script in `scripts/` runs a given model–intervention combination over 5 random seeds (0–4).

```bash
# Example: LoRA + balance regularization, task-streaming scenario
bash scripts/task_streaming/lora_balance_reg.sh \
    wandb.enabled=true \
    wandb.project=YOUR_PROJECT \
    wandb.entity=YOUR_ENTITY

# Override rank or regularization coefficient
bash scripts/task_streaming/lora_balance_reg.sh \
    lora.rank=256 \
    balance_reg.coef=10 \
    wandb.enabled=true \
    wandb.project=YOUR_PROJECT \
    wandb.entity=YOUR_ENTITY
```

To run a single seed directly via Hydra:

```bash
# LoRA + balance regularization, task-streaming, seed 0
python -m src.lora.train --config-name task_streaming_lora \
    lora.rank=512 \
    lora.alpha=1024 \
    balance_reg.enabled=true \
    balance_reg.coef=1e+2 \
    seed=0

# Low-rank MLP (vanilla), task-streaming, seed 0
python -m src.mlp.train --config-name task_streaming_mlp \
    model.backbone.low_rank=512 \
    seed=0

# ViT (vanilla), task-streaming, seed 0
python -m src.vit.train --config-name task_streaming_vit \
    seed=0
```

Config names follow the pattern `{scenario}_{model}` (e.g., `class_incremental_lora`, `sample_incremental_vit`). All experiment settings are in `src/configs/`.


## Acknowledgments

This codebase builds upon [Hare-Tortoise](https://github.com/dojeon-ai/Hare-Tortoise). We thank the authors for their open-source contributions.
