import torch
from omegaconf import OmegaConf

from src.common.models.heads import LinearHead
from src.lora.models.backbones.vit import ViT
from src.common.models.base import Model

from src.lora.models.tuners import LoraModel

BACKBONES = {'vit': ViT}
HEADS = {'linear': LinearHead}


def build_model(cfg, input_dim, output_dim):
    # Construct the backbone and head based on the configuration
    backbone_cfg = OmegaConf.to_container(cfg.model.backbone, resolve=True)
    head_cfg = OmegaConf.to_container(cfg.model.head, resolve=True)

    backbone_type = backbone_cfg.pop('type')
    head_type = head_cfg.pop('type')

    # backbone
    backbone_cls = BACKBONES[backbone_type]
    backbone = backbone_cls(**backbone_cfg, in_shape=input_dim)
    fake_obs = torch.zeros((2, *input_dim))
    out = backbone(fake_obs)

    # head
    head_cfg['in_shape'] = out.shape[1:]
    head_cls = HEADS[head_type]
    head = head_cls(**head_cfg, output_size=output_dim)
    out = head(out)

    # model
    model = Model(backbone=backbone, head=head)

    # LoRA adaptation
    if cfg.lora['rank'] is not None:
        model = LoraModel(
            model,
            rank=cfg.lora['rank'],
            lora_alpha=cfg.lora['alpha'],
            lora_dropout=cfg.lora['dropout'],
            lora_bias=cfg.lora['bias'],
            target_modules=cfg.lora['target_modules'],
        )
        print(f"Adapted model with LoRA: {model}")
        print(f"Learnable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    return model