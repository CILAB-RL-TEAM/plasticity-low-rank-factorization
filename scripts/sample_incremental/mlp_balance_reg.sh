#!/bin/bash

rank=512
coef=1e+3
extra_args=()

# Parse and validate command-line overrides.
for arg in "$@"; do
    case "$arg" in
        model.backbone.low_rank=*)
            rank="${arg#model.backbone.low_rank=}"
            ;;
        balance_reg.coef=*)
            coef="${arg#balance_reg.coef=}"
            ;;
        wandb.enabled=*|wandb.project=*|wandb.entity=*)
            extra_args+=("$arg")
            ;;
        *)
            echo "Error: unknown option: $arg"
            echo "Allowed options:"
            echo "  model.backbone.low_rank=<int>"
            echo "  balance_reg.coef=<float>"
            echo "  wandb.enabled=<true|false>"
            echo "  wandb.project=<project_name>"
            echo "  wandb.entity=<entity_name>"
            exit 1
            ;;
    esac
done

# Require W&B project and entity when W&B is enabled.
args=" ${extra_args[*]} "
if [[ "$args" == *" wandb.enabled=true "* ]] && \
   { [[ "$args" != *" wandb.project="* ]] || [[ "$args" != *" wandb.entity="* ]]; }; then
    echo "Error: wandb.project and wandb.entity must be specified when wandb.enabled=true."
    echo "Example: bash run.sh wandb.enabled=true wandb.project=my_project wandb.entity=my_entity"
    exit 1
fi

for seed in {0..4}; do
    python -m src.mlp.train --config-name sample_incremental_mlp \
        model.backbone.low_rank="$rank" \
        seed="$seed" \
        balance_reg.enabled=true \
        balance_reg.coef="$coef" \
        "${extra_args[@]}"
done
