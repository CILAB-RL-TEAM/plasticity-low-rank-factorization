import torch.nn as nn

from src.common.models.base import Model
from src.lora.models.tuners.lora import LoraLayer


class LoraModel(nn.Module):
    def __init__(
        self,
        base_model: Model,
        rank: int,
        lora_alpha: int = 8,
        lora_dropout: float = 0.0,
        lora_bias: bool = False,
        target_modules: list = None,
    ):
        super().__init__()
        self.backbone = base_model.backbone
        self.head = base_model.head

        # freeze backbone, then unfreeze via LoRA injection below
        for param in self.backbone.parameters():
            param.requires_grad = False

        # replace Linear layers with LoraLayer
        target_module = self.backbone
        named_modules = list(target_module.named_modules())
        for name, module in named_modules:
            if isinstance(module, nn.Linear) and (target_modules is None or any(name.endswith(t) for t in target_modules)):
                parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
                parent = target_module.get_submodule(parent_name) if parent_name else target_module

                lora_layer = LoraLayer(module, rank, lora_alpha, lora_dropout, lora_bias)

                if child_name.isdigit():
                    parent[int(child_name)] = lora_layer
                else:
                    setattr(parent, child_name, lora_layer)

        # hook functions for analysis
        self.hook_enabled = base_model.hook_enabled
        self._activations = base_model.get_activations()
        self._register_hooks()

    def encode(self, x):
        b = self.backbone(x)

        return b

    def forward(self, x):
        """
        [backbone]: (n,c,h,w)-> Tuple((n,c,h,w), info)
        [head]: (n,c,h,w)-> Tuple((n,d), info)
        """
        b = self.backbone(x)
        h = self.head(b)

        return h

    def get_activations(self):
        """
        return activations after a forward pass
        """
        return self._activations

    def _register_hooks(self):
        def hook_fn(module, input, output, name):
            if self.hook_enabled:
                self._activations[name] = output

        def register_hook(module, prefix=''):
            for name, sub_module in module.named_children():
                sub_prefix = f'{prefix}_{name}' if prefix else name
                if list(sub_module.children()):  # Check if it is a composite module
                    register_hook(sub_module, sub_prefix)
                else:
                    hook_name = f'{prefix}_{name}' if prefix else name
                    sub_module.register_forward_hook(
                        lambda module, input, output, name=hook_name: hook_fn(module, input, output, name)
                    )

        register_hook(self.backbone, 'backbone')
        register_hook(self.head, 'head')

    def enable_hooks(self):
        self.hook_enabled = True
        self._activations.clear()

    def disable_hooks(self):
        self.hook_enabled = False
        self._activations.clear()

    def is_norm_layer_parameter(self, param_name: str):
        if param_name in self._norm_param_names:
            return True
        return False

    def is_norm_layer_buffer(self, buffer_name: str):
        if buffer_name in self._norm_buffer_names:
            return True
        return False