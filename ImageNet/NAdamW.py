import math
from typing import List, Tuple, Optional

import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer


class NAdamW(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        foreach: bool = True,
        tau: Optional[float] = None,  # <-- NEW: explicit tau; defaults to beta1 when None
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        beta1, beta2 = betas
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid betas[0] (beta1): {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid betas[1] (beta2): {beta2}")
        if eps <= 0.0:
            raise ValueError(f"Invalid eps: {eps}")
        tau_val = beta1 if tau is None else tau
        if not 0.0 <= tau_val <= 1.0:
            raise ValueError(f"Invalid tau: {tau_val}")

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            foreach=foreach,
            tau=tau_val,  # <-- store tau in group
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad: List[Tensor] = []
            grads: List[Tensor] = []
            exp_avgs: List[Tensor] = []
            exp_avg_sqs: List[Tensor] = []

            beta1, beta2 = group["betas"]
            eps = group["eps"]
            lr = group["lr"]
            tau = group["tau"]  # <-- read tau

            group["step"] = group.get("step", 0) + 1
            t = group["step"]
            step_size = lr / (1.0 - (beta1 ** t))
            inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - (beta2 ** t))

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("NAdamW does not support sparse gradients")
                params_with_grad.append(p)
                grads.append(p.grad)

                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])

            if not params_with_grad:
                continue

            kwargs = dict(
                params=params_with_grad,
                grads=grads,
                exp_avgs=exp_avgs,
                exp_avg_sqs=exp_avg_sqs,
                beta1=beta1,
                beta2=beta2,
                tau=tau,                    # <-- pass tau through
                step_size=step_size,
                inv_sqrt_bc2=inv_sqrt_bc2,
                eps=eps,
                weight_decay=group["weight_decay"],
                lr=lr,
            )

            if group["foreach"]:
                self._multi_tensor_nadamw(**kwargs)
            else:
                self._single_tensor_nadamw(**kwargs)

        return loss

    def _single_tensor_nadamw(
        self,
        params: List[Tensor],
        grads: List[Tensor],
        exp_avgs: List[Tensor],
        exp_avg_sqs: List[Tensor],
        *,
        beta1: float,
        beta2: float,
        tau: float,                # <-- signature includes tau
        step_size: float,
        inv_sqrt_bc2: float,
        eps: float,
        weight_decay: float,
        lr: float,
    ):
        raise NotImplementedError("Single-tensor path not implemented for NAdamW.")

    def _multi_tensor_nadamw(
        self,
        params: List[Tensor],
        grads: List[Tensor],
        exp_avgs: List[Tensor],
        exp_avg_sqs: List[Tensor],
        *,
        beta1: float,
        beta2: float,
        tau: float,                # <-- signature includes tau
        step_size: float,
        inv_sqrt_bc2: float,
        eps: float,
        weight_decay: float,
        lr: float,
    ):
        # m_t
        torch._foreach_mul_(exp_avgs, beta1)
        torch._foreach_add_(exp_avgs, grads, alpha=(1.0 - beta1))

        # v_t
        torch._foreach_mul_(exp_avg_sqs, beta2)
        torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=(1.0 - beta2))

        # m̃_t = τ * m_t + (1 - τ) * g_t
        mtilda = torch._foreach_mul(exp_avgs, tau)
        torch._foreach_add_(mtilda, grads, alpha=(1.0 - tau))

        # denom = sqrt(v) / sqrt(1 - β2^t) + eps
        denom = torch._foreach_sqrt(exp_avg_sqs)
        torch._foreach_mul_(denom, inv_sqrt_bc2)
        torch._foreach_add_(denom, eps)

        # Decoupled weight decay
        torch._foreach_mul_(params, (1.0 - lr * weight_decay))

        # x <- x - step_size * (m̃ / denom)
        torch._foreach_addcdiv_(params, mtilda, denom, value=-step_size)
