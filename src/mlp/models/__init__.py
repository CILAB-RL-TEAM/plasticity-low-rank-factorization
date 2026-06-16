import torch
import torch.nn as nn
from omegaconf import OmegaConf

from src.common.models.heads import LinearHead
from src.mlp.models.backbones import MLP
from src.common.models.base import Model

BACKBONES = {'mlp': MLP}
HEADS = {'linear': LinearHead}


def build_model(cfg, input_dim, output_dim):
    # Construct the backbone and head based on the configuration
    backbone_cfg = OmegaConf.to_container(cfg.backbone, resolve=True)
    head_cfg = OmegaConf.to_container(cfg.head, resolve=True)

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

    # Initialize the model parameters
    with torch.no_grad():
        if cfg.init == 'kaiming':
            pass
        elif cfg.init == 'orthogonal':
            for name, m in model.named_modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight.data)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias.data)
                    print(f"Initialized {name} with orthogonal initialization.")
        elif cfg.init == 'spectral':
            from src.mlp.models.backbones.mlp import LowRankLinear
            for name, m in model.named_modules():
                if isinstance(m, LowRankLinear):
                    dummy_linear = nn.Linear(m.linear_u.in_features, m.linear_v.out_features, bias=False)
                    U, S, Vh = torch.linalg.svd(dummy_linear.weight.data, full_matrices=False)
                    S_sqrt = torch.sqrt(S)
                    m.linear_v.weight.data.copy_(U[:, :m.rank] @ torch.diag(S_sqrt[:m.rank]))
                    m.linear_u.weight.data.copy_(torch.diag(S_sqrt[:m.rank]) @ Vh[:m.rank, :])
                    print(f"Initialized {name} with spectral initialization.")
        else:
            raise NotImplementedError(f"Initialization method {cfg.init} is not implemented.")

    return model