import torch.nn as nn


def get_norm_param_names(model: nn.Module, fname: str):
    norm_param_names = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm)):
            for param_name, _ in module.named_parameters():
                full_name = f"{fname}.{name}.{param_name}" if name else param_name
                norm_param_names.append(full_name)
    return norm_param_names


def get_norm_buffer_names(model: nn.Module, fname: str):
    norm_buffer_names = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.LayerNorm)):
            for buffer_name, _ in module.named_buffers():
                full_name = f"{fname}.{name}.{buffer_name}" if name else buffer_name
                norm_buffer_names.append(full_name)
    return norm_buffer_names


class Model(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

        # hook functions for analysis
        self.hook_enabled = False
        self._activations = {}
        self._register_hooks()

        # norm layer names
        self._norm_param_names = get_norm_param_names(self.backbone, 'backbone') + get_norm_param_names(self.head, 'head')
        self._norm_buffer_names = get_norm_buffer_names(self.backbone, 'backbone') + get_norm_buffer_names(self.head, 'head')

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