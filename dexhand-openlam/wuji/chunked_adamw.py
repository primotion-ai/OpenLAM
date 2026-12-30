"""PyTorch's single-tensor AdamW on bounded views of ZeRO flat partitions.

Keep the original flat parameter/state for DeepSpeed checkpoint compatibility;
only bound the temporary denominator allocation. Every slice shares the same
logical optimizer step. No changes to AdamW hyperparameters or update equations.
"""

import torch
from torch.optim import _functional as F


class ChunkedAdamW(torch.optim.AdamW):
    chunk_elements = 16 * 1024 * 1024

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group.get("amsgrad") or group.get("capturable") or group.get("differentiable"):
                raise ValueError("This adapter implements the current ordinary AdamW configuration")
            for p in group["params"]:
                if p.grad is None:
                    continue
                if (
                    p.grad.is_sparse
                    or p.is_complex()
                    or not p.is_contiguous()
                    or not p.grad.is_contiguous()
                ):
                    raise ValueError("Expected contiguous real-valued ZeRO partitions")
                state = self.state[p]
                if not state:
                    state["step"] = torch.tensor(0.0)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                flat, grad = p.view(-1), p.grad.view(-1)
                m, v = state["exp_avg"].view(-1), state["exp_avg_sq"].view(-1)
                old_step = state["step"].clone()
                for start in range(0, flat.numel(), self.chunk_elements):
                    end = min(start + self.chunk_elements, flat.numel())
                    step = old_step.clone()
                    F.adamw(
                        [flat[start:end]],
                        [grad[start:end]],
                        [m[start:end]],
                        [v[start:end]],
                        [],
                        [step],
                        foreach=False,
                        capturable=False,
                        differentiable=False,
                        fused=False,
                        grad_scale=None,
                        found_inf=None,
                        has_complex=False,
                        amsgrad=False,
                        beta1=group["betas"][0],
                        beta2=group["betas"][1],
                        lr=group["lr"],
                        weight_decay=group["weight_decay"],
                        eps=group["eps"],
                        maximize=group.get("maximize", False),
                    )
                state["step"].copy_(step)
        return loss
