"""Exact training P2 forward, with joint velocity-cache bookkeeping for LA."""
import torch
from omegaconf import OmegaConf

from openwam.model.latent_action.faas82_la4096 import NativeLAArchitecture
from openwam.model.latent_action.layout import ViewLayout
from openwam.model.latent_action.normalization import SCHEMA, validate
from openwam.model.latent_action.objective import LatentObjective
from openwam.model.latent_action.sampling import NativeLASampling
from .training_robotwin import RoboTwinP2, velocity_objective as twin_objective
from .training_robocasa import RoboCasaP2, velocity_objective as casa_objective


class JointLACache:
    """Keep the official V/A decision rule; cache LA from that same forward.

    LA is still advanced by NativeLASampling.forward on *every* schedule step.
    It must not disappear from the state trajectory on a skipped DiT call.
    """
    def __init__(self, native_cache):
        self.native = native_cache
        self.latent_velocity = None

    def step(self, sigma, compute):
        if self.native is not None and not self.native.should_recompute(sigma, require_action=True):
            if self.latent_velocity is None:
                raise RuntimeError('Joint cache contains V/A without a corresponding LA velocity')
            return self.native.get_cached(), self.native.get_cached_action(), self.latent_velocity
        video, action, latent = compute()
        if self.native is not None:
            self.native.update(video, sigma, action)
            self.latent_velocity = latent.detach().clone()
        return video, action, latent


class CachedRawForward:
    """This sits BELOW NativeLASampling in the MRO, not around its LA update."""
    def forward(self, *args, **kwargs):
        joint = self.__dict__.get('_p2_joint_cache')
        raw = self.__dict__.get('_p2_compiled_raw')
        if raw is None:
            raw = super().forward
        if joint is None:
            return raw(*args, **kwargs)
        index = self.__dict__['_p2_forward_index']
        sigmas = self.__dict__['_p2_video_sigmas']
        if index >= len(sigmas):
            raise RuntimeError('More P2 forwards than denoising schedule steps')
        result = joint.step(sigmas[index], lambda: raw(*args, **kwargs))
        self.__dict__['_p2_forward_index'] = index + 1
        return result


class CachedGeneration:
    @torch.inference_mode()
    def generate(self, schedule, prompt, *, camera_mask=(True, True, True), dit_cache=None, **kwargs):
        if '_p2_joint_cache' in self.__dict__:
            raise RuntimeError('Only one simultaneous sampling lane per model is supported')
        if len(camera_mask) != 3 or not all(camera_mask):
            raise ValueError('Both benchmarks require their three trained camera views')
        if any(a[0] == b[0] or a[1] == b[1] for a, b in zip(schedule, schedule[1:])):
            raise ValueError('The official synchronous dense schedule is required')
        self.__dict__['_p2_joint_cache'] = JointLACache(dit_cache)
        self.__dict__['_p2_video_sigmas'] = [float(x[0]) / self.video_scheduler.num_train_timesteps for x in schedule[:-1]]
        self.__dict__['_p2_forward_index'] = 0
        try:
            # BaseWAM must not skip the entire NativeLASampling.forward: that
            # would skip LA integration too. Cache raw V/L/A velocities instead.
            result = super().generate(schedule, prompt, camera_mask=camera_mask, dit_cache=None, **kwargs)
            if self.__dict__['_p2_forward_index'] != len(schedule) - 1:
                raise RuntimeError('The joint P2 sampler did not consume the full schedule')
            self.last_p2_sample = dict(la_tokens=96, steps=len(schedule) - 1,
                                      cache=None if dit_cache is None else dict(dit_cache.stats))
            return result
        finally:
            for key in ('_p2_joint_cache', '_p2_video_sigmas', '_p2_forward_index'):
                self.__dict__.pop(key, None)

    def apply_compile_optimizations(self, cfg):
        # The stock two-stream MoT compile loop cannot be used for this
        # three-stream forward. Compile the actual unmodified P2 raw forward.
        from openwam.model.compile_options import compile_enabled
        enabled = compile_enabled(cfg, strict=True)
        self.p2_compile_enabled = False
        if enabled:
            options = cfg.get('self_attn', {})
            raw = super(CachedRawForward, self).forward
            self.__dict__['_p2_compiled_raw'] = torch.compile(
                raw, dynamic=bool(options.get('dynamic', False)),
                mode=options.get('torch_mode', 'default'))
            self.p2_compile_enabled = True


class _TwinRaw(CachedRawForward, RoboTwinP2):
    pass


class RoboTwinP2Inference(CachedGeneration, NativeLASampling, _TwinRaw):
    pass


class _CasaRaw(CachedRawForward, RoboCasaP2):
    pass


class RoboCasaP2Inference(CachedGeneration, NativeLASampling, _CasaRaw):
    """For the shared per-view P2 family only; unknown model formats fail closed."""


def objective(cfg, bench):
    if bench == 'robotwin':
        return twin_objective(cfg.la)
    return casa_objective(cfg.la)


def construct(params, saved, bench):
    cls = RoboTwinP2Inference if bench == 'robotwin' else RoboCasaP2Inference
    model = cls(cfg=params)
    model.attach(saved.la.expert_dim)
    model.la_objective = objective(saved, bench)
    return model
