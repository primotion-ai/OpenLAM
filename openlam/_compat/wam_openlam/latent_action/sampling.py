"""Sampling in the ordered LA coordinates used during training."""

from dataclasses import dataclass

import torch
from openwam.model.architectures.base import BaseWAMArchitecture

from .concat4096 import STEPS as LA_TOKENS
from .layout import VIEW_DIM


@dataclass
class LatentRollout:
    sample: torch.Tensor
    valid: torch.Tensor
    times: list
    step: int = 0


class NativeLASampling:
    """Joint sampler mixin for a native LA architecture and aligned action schedule."""

    @torch.inference_mode()
    def generate(self, schedule, prompt, *, camera_mask, seed=42, **kwargs):
        if kwargs.get("cfg_scale", 1) != 1 or kwargs.get("dit_cache") is not None:
            raise ValueError("Native LA evaluation requires one joint forward per step")
        cameras = torch.tensor(camera_mask, device=self.device, dtype=torch.bool)
        layout = self.la_backbone.concat_heads.layout
        if cameras.shape != (layout.count,):
            raise ValueError(f"Expected mask in {layout.cameras} order")
        valid = cameras.repeat_interleave(VIEW_DIM)
        # Distinct reproducible Gaussian draw for LA, independent of action noise.
        generator = torch.Generator(device=self.device).manual_seed(seed ^ 0x4C415635)
        noise_dtype = torch.float32 if self.la_objective.standardized else self.dtype
        noise = torch.randn(
            1,
            LA_TOKENS,
            layout.dim,
            device=self.device,
            dtype=noise_dtype,
            generator=generator,
        )
        scheduler = self.la_backbone.scheduler
        scheduler.set_timesteps(
            len(schedule) - 1, shift=self.la_backbone.shift_action or 5.0
        )
        times = scheduler.timesteps.tolist() + [0.0]
        if times != [action_time for _, action_time in schedule]:
            raise ValueError("Expected the synchronized action evaluation schedule")
        rollout = LatentRollout(noise.masked_fill(~valid, 0), valid, times)
        result = BaseWAMArchitecture.generate(
            self, schedule, prompt, seed=seed, la_rollout=rollout, **kwargs
        )
        if rollout.step != len(times) - 1:
            raise RuntimeError("LA sampler did not finish the requested schedule")
        return result

    def forward(self, noisy_actions, action_timestep, *, la_rollout, **inputs):
        scheduler = self.la_backbone.scheduler
        video, action, prediction = super().forward(
            noisy_actions,
            action_timestep,
            noisy_la=la_rollout.sample.to(self.dtype),
            la_timestep=action_timestep,
            la_camera_valid=la_rollout.valid[::VIEW_DIM]
            .view(1, 1, -1)
            .expand(1, LA_TOKENS, -1),
            **inputs,
        )
        t, next_t = la_rollout.times[la_rollout.step : la_rollout.step + 2]
        scale = scheduler.num_train_timesteps
        sample = self.la_objective.step(
            scheduler, prediction, t / scale, next_t / scale, la_rollout.sample
        )
        la_rollout.sample = sample.masked_fill(~la_rollout.valid, 0)
        la_rollout.step += 1
        return video, action
