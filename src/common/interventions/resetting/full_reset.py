import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.common.interventions.resetting.reset_base import ResetBase


class FullReset(ResetBase):
    def __init__(
        self,
        model: nn.Module,
        init_model: nn.Module,
        period: int,
        reset_running_stats: bool = False,
        exclude_norm_layer: bool = False,
    ):
        super().__init__(model, period)
        self.init_model = init_model
        self.reset_running_stats = reset_running_stats
        self.exclude_norm_layer = exclude_norm_layer

    @torch.no_grad()
    def _apply_fn(self, dataloader: DataLoader):
        # Fetch exception list
        reset_candidates = set(
            [name for name, _ in self.model.named_parameters()] +
            [name for name, _ in self.model.named_buffers()]
        )
        if not self.reset_running_stats:
            reset_candidates -= set([name for name, _ in self.model.named_buffers()])
        if self.exclude_norm_layer:
            reset_candidates -= set([name for name in reset_candidates if self.model.is_norm_layer_parameter(name)])
            reset_candidates -= set([name for name in reset_candidates if self.model.is_norm_layer_buffer(name)])

        # Reset parameters
        for (sname, sparam), (tname, tparam) in zip(self.model.named_parameters(), self.init_model.named_parameters()):
            assert sname == tname

            if sname not in reset_candidates:
                print("Skip parameter: ", sname)
                continue

            print(f"Reset parameter: {sname}")
            sparam.data = tparam.data.clone()

        # Reset running stats
        for (sname, sbuffer), (tname, tbuffer) in zip(self.model.named_buffers(), self.init_model.named_buffers()):
            assert sname == tname

            if sname not in reset_candidates:
                print("Skip buffer: ", sname)
                continue

            print(f"Reset buffer: {sname}")
            sbuffer.data = tbuffer.data.clone()
