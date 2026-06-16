from torch.utils.data import DataLoader

from src.common.interventions.resetting.reset_base import ResetBase


class NoReset(ResetBase):
    def _apply_fn(self, dataloader: DataLoader):
        pass