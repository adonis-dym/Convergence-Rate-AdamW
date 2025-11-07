import numpy as np
from torch.optim.lr_scheduler import _LRScheduler, CosineAnnealingLR, LinearLR, StepLR, MultiStepLR

__all__ = ["WarmupCosineAnnealingLR"]


class WarmupCosineAnnealingLR(CosineAnnealingLR):  # CS
    def __init__(self, optimizer, warmup_steps, total_steps, eta_min=0, warmup_min=0):
        self.warmup_steps = warmup_steps
        self.warmup_min = warmup_min
        self._last_epoch_real = -1  # real epoch counter
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        super().__init__(optimizer, T_max=total_steps - warmup_steps + 1, eta_min=eta_min)  # +1 to reach eta_min

    def get_lr(self):
        if self._last_epoch_real < self.warmup_steps:
            return [self.warmup_min+(base_lr-self.warmup_min) * (self.last_epoch + 1) / self.warmup_steps for base_lr in self.base_lrs]
        else:
            self.last_epoch = self._last_epoch_real - self.warmup_steps + 1  # shift +1 to avoid LR repeat
            return super().get_lr()

    def step(self, epoch=None):
        if epoch is None:
            self._last_epoch_real += 1
        else:
            self._last_epoch_real = epoch
        return super().step(epoch=None)