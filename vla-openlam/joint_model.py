"""Official pi0.5 backbone with the explicitly retained latent-action joint flow.

The teacher runs offline and remains frozen. Its shared or per-view output projection is
trainable, as in ALAM. Future images never enter the policy observation prefix.
"""

import dataclasses

import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models import model as model_api
from openpi.models.pi0 import Pi0, make_attn_mask
from openpi.models.pi0_config import Pi0Config

from .init_control import CAMERA_TEACHER_HEADS, PROJECTION_MODES, install_teacher_heads

DEFAULT_CAMERAS = ("base_0_rgb", "left_wrist_0_rgb")
CAMERA_PROJECTIONS = {
    "base_0_rgb": ("rgb_in_proj", "rgb_out_proj", "front_loss"),
    "right_wrist_0_rgb": ("right_in_proj", "right_out_proj", "right_loss"),
    "left_wrist_0_rgb": ("wrist_in_proj", "wrist_out_proj", "wrist_loss"),
}


def pack_joint(tokens: jax.Array, layout: str) -> jax.Array:
    """Pack [B,H,C+1,D] into interleaved tokens or one LA block then action block."""
    if layout == "interleaved":
        return tokens.reshape(tokens.shape[0], -1, tokens.shape[-1])
    if layout == "la_action_blocks":
        return jnp.concatenate(
            (
                tokens[:, :, :-1].reshape(tokens.shape[0], -1, tokens.shape[-1]),
                tokens[:, :, -1],
            ),
            axis=1,
        )
    raise ValueError("Unknown joint token layout")


def unpack_joint(tokens: jax.Array, streams: int, layout: str) -> jax.Array:
    """Recover [B,H,C+1,D], preserving exact camera/time alignment for output heads."""
    batch, total, width = tokens.shape
    if total % streams:
        raise ValueError("Token count is not divisible by the number of streams")
    horizon = total // streams
    if layout == "interleaved":
        return tokens.reshape(batch, horizon, streams, width)
    if layout == "la_action_blocks":
        boundary = horizon * (streams - 1)
        latent = tokens[:, :boundary].reshape(batch, horizon, streams - 1, width)
        return jnp.concatenate((latent, tokens[:, boundary:, None]), axis=2)
    raise ValueError("Unknown joint token layout")


def joint_layout(
    image_masks,
    horizon,
    cameras=DEFAULT_CAMERAS,
    target_masks=None,
    attention_mode="block_causal",
    token_layout="interleaved",
):
    """Build validity and causal-block starts in the same order as packed tokens.

    Bidirectional suffix uses one block. modality_causal uses two entire blocks:
    all LA tokens first, then all action tokens. Prefix cannot read either block.
    Legacy block_causal retains two blocks per physical time step.
    """
    front = image_masks[cameras[0]]
    valid = jnp.stack(
        [image_masks[c] for c in cameras] + [jnp.ones_like(front, dtype=bool)], axis=-1
    )
    valid = jnp.tile(valid[:, None, :], (1, horizon, 1))
    if target_masks is not None:
        temporal = jnp.stack(
            [target_masks[c] for c in cameras] + [target_masks["action"]], axis=-1
        )
        valid = valid & temporal
    streams = len(cameras) + 1
    packed_valid = pack_joint(valid[..., None], token_layout)[..., 0]
    positions = jnp.arange(horizon * streams)
    if attention_mode == "bidirectional":
        starts = positions == 0
    elif attention_mode == "modality_causal" and token_layout == "la_action_blocks":
        starts = (positions == 0) | (positions == horizon * len(cameras))
    elif attention_mode == "block_causal" and token_layout == "interleaved":
        starts = jnp.tile(
            jnp.asarray([True] + [False] * (len(cameras) - 1) + [True]), horizon
        )
    else:
        raise ValueError("Unsupported attention/layout combination")
    return packed_valid, starts


def joint_mse(
    predictions, targets, image_masks, cameras=DEFAULT_CAMERAS, target_masks=None
):
    """Full 32-dimensional action flow loss, including padded coordinates."""
    losses = tuple(
        jnp.mean(jnp.square(p.astype(jnp.float32) - t.astype(jnp.float32)), axis=-1)
        for p, t in zip(predictions, targets, strict=True)
    )
    action = losses[0] if target_masks is None else losses[0] * target_masks["action"]
    latent = [
        value * image_masks[camera][:, None]
        for camera, value in zip(cameras, losses[1:], strict=True)
    ]
    if target_masks is not None:
        latent = [
            value * target_masks[camera]
            for camera, value in zip(cameras, latent, strict=True)
        ]
    return (action, *latent)


@dataclasses.dataclass(frozen=True)
class LatentPi05Config(Pi0Config):
    pi05: bool = True
    action_horizon: int = 10
    discrete_state_input: bool = False
    latent_tokens: int = 7
    latent_width: int = 128
    attention_mode: str = "block_causal"
    token_layout: str = "interleaved"
    latent_input_dim: int = 896
    latent_projected_dim: int = 2048
    projection: str = "shared"
    latent_cameras: tuple[str, ...] = DEFAULT_CAMERAS

    def __post_init__(self):
        super().__post_init__()
        if (self.attention_mode, self.token_layout) not in {
            ("block_causal", "interleaved"),
            ("bidirectional", "interleaved"),
            ("modality_causal", "la_action_blocks"),
            ("bidirectional", "la_action_blocks"),
        }:
            raise ValueError("Unknown suffix attention mode")
        if not self.pi05 or self.action_dim != 32:
            raise ValueError(
                "This experiment requires the official pi0.5 32-dimensional action expert"
            )
        if self.projection not in PROJECTION_MODES:
            raise ValueError(f"Unknown teacher projection mode: {self.projection!r}")
        # JSON round-tripping model_config.json yields a list of camera names.
        object.__setattr__(self, "latent_cameras", tuple(self.latent_cameras))
        if self.projection == "independent" and tuple(self.latent_cameras) != tuple(
            CAMERA_TEACHER_HEADS
        ):
            raise ValueError(
                "Independent projection requires the three ordered YAM cameras"
            )
        if self.latent_tokens * self.latent_width != self.latent_input_dim:
            raise ValueError("Teacher layout must match the flattened projection input")
        if self.latent_cameras not in (
            DEFAULT_CAMERAS,
            ("base_0_rgb", "right_wrist_0_rgb", "left_wrist_0_rgb"),
        ):
            raise ValueError(
                "Register an explicit camera ordering before adding a new latent view"
            )

    def create(self, rng):
        return LatentPi05(self, nnx.Rngs(rng))


class LatentPi05(Pi0):
    def __init__(self, config, rngs):
        super().__init__(config, rngs)
        self.latent_tokens, self.latent_width = (
            config.latent_tokens,
            config.latent_width,
        )
        self.attention_mode = config.attention_mode
        self.token_layout = config.token_layout
        self.latent_input_dim = config.latent_input_dim
        self.latent_projected_dim = config.latent_projected_dim
        self.latent_cameras = config.latent_cameras
        width = self.action_in_proj.out_features
        self.projection = config.projection
        # Exactly one RNG-consuming constructor in both modes, in the original position.
        install_teacher_heads(
            self,
            config.projection,
            config.latent_input_dim,
            config.latent_projected_dim,
            rngs,
        )
        self.rgb_in_proj = nnx.Linear(config.latent_projected_dim, width, rngs=rngs)
        self.rgb_out_proj = nnx.Linear(width, config.latent_projected_dim, rngs=rngs)
        self.wrist_in_proj = nnx.Linear(config.latent_projected_dim, width, rngs=rngs)
        self.wrist_out_proj = nnx.Linear(width, config.latent_projected_dim, rngs=rngs)
        if "right_wrist_0_rgb" in self.latent_cameras:
            self.right_in_proj = nnx.Linear(
                config.latent_projected_dim, width, rngs=rngs
            )
            self.right_out_proj = nnx.Linear(
                width, config.latent_projected_dim, rngs=rngs
            )

    def joint_suffix(self, observation, actions, time, *latents, target_masks=None):
        action_tokens, _, _, condition = super().embed_suffix(
            observation, actions, time
        )
        batch, horizon = action_tokens.shape[:2]
        projected = [
            getattr(self, CAMERA_PROJECTIONS[c][0])(value)
            for c, value in zip(self.latent_cameras, latents, strict=True)
        ]
        tokens = pack_joint(
            jnp.stack((*projected, action_tokens), axis=2), self.token_layout
        )
        valid, autoregressive = joint_layout(
            observation.image_masks,
            horizon,
            self.latent_cameras,
            target_masks,
            self.attention_mode,
            self.token_layout,
        )
        return tokens, valid, autoregressive, condition

    def predictions(self, tokens):
        streams = len(self.latent_cameras) + 1
        tokens = unpack_joint(tokens, streams, self.token_layout)
        return (
            self.action_out_proj(tokens[:, :, -1]),
            *[
                getattr(self, CAMERA_PROJECTIONS[c][1])(tokens[:, :, i])
                for i, c in enumerate(self.latent_cameras)
            ],
        )

    def project_teacher(
        self, camera: str, raw: jax.Array, batch: int, horizon: int
    ) -> jax.Array:
        """Keep the native token layout exact, freeze cached targets, and train their projection."""
        if raw.shape != (batch, horizon, self.latent_tokens, self.latent_width):
            raise ValueError(f"Misaligned native latent target: {raw.shape}")
        raw = jax.lax.stop_gradient(raw.reshape(batch, horizon, self.latent_input_dim))
        # No stop_gradient after lam_proj: the template trains this target projection.
        head = (
            self.lam_proj
            if self.projection == "shared"
            else getattr(self, CAMERA_TEACHER_HEADS[camera])
        )
        return head(raw.astype(jnp.bfloat16))

    def compute_loss(
        self,
        rng,
        observation,
        actions,
        *,
        train=False,
        lam_out=None,
        return_audit=False,
    ):
        if lam_out is None:
            raise ValueError(
                "Training requires the frozen latent-action teacher's frame-aligned latent targets"
            )
        keys = jax.random.split(rng, len(self.latent_cameras) + 3)
        preprocess_rng, time_rng = keys[0], keys[-1]
        noise_keys = keys[1:-1]
        observation = model_api.preprocess_observation(
            preprocess_rng, observation, train=train
        )
        batch, horizon = actions.shape[:2]
        if actions.shape[1:] != (self.action_horizon, self.action_dim):
            raise ValueError(f"Unexpected action shape: {actions.shape}")
        projected = []
        for camera in self.latent_cameras:
            raw = lam_out[camera]["physical_latent_action"]
            projected.append(self.project_teacher(camera, raw, batch, horizon))
        clean = (actions, *projected)
        noise = tuple(
            jax.random.normal(key, value.shape)
            for key, value in zip(noise_keys, clean, strict=True)
        )
        time = jax.random.beta(time_rng, 1.5, 1, (batch,)) * 0.999 + 0.001
        noisy = tuple(
            time[:, None, None] * n + (1 - time[:, None, None]) * y
            for n, y in zip(noise, clean, strict=True)
        )
        targets = tuple(n - y for n, y in zip(noise, clean, strict=True))
        prefix, prefix_mask, prefix_ar = self.embed_prefix(observation)
        target_masks = lam_out.get("valid")
        suffix, suffix_mask, suffix_ar, condition = self.joint_suffix(
            observation, noisy[0], time, *noisy[1:], target_masks=target_masks
        )
        valid = jnp.concatenate((prefix_mask, suffix_mask), axis=1)
        ar = jnp.concatenate((prefix_ar, suffix_ar))
        (_, output), _ = self.PaliGemma.llm(
            [prefix, suffix],
            mask=make_attn_mask(valid, ar),
            positions=jnp.cumsum(valid, axis=1) - 1,
            adarms_cond=[None, condition],
        )
        predictions = self.predictions(output)
        losses = joint_mse(
            predictions,
            targets,
            observation.image_masks,
            self.latent_cameras,
            target_masks,
        )
        return (predictions, losses) if return_audit else losses

    def sample_actions(
        self, rng, observation, *, num_steps=10, fixed_actions=None, fixed_mask=None
    ):
        # Official Policy passes num_steps as a dynamic module_jit keyword.
        # Validate configuration at the Python boundary, never branch on its tracer.
        observation = model_api.preprocess_observation(None, observation, train=False)
        batch, horizon = observation.state.shape[0], self.action_horizon
        cameras = getattr(self, "latent_cameras", DEFAULT_CAMERAS)
        keys = jax.random.split(rng, len(cameras) + 1)
        initial = (
            jax.random.normal(keys[0], (batch, horizon, self.action_dim)),
            *[
                jax.random.normal(key, (batch, horizon, self.latent_projected_dim))
                for key in keys[1:]
            ],
        )
        if (fixed_actions is None) != (fixed_mask is None):
            raise ValueError("Supply both committed actions and their mask")
        if fixed_actions is not None and (
            fixed_actions.shape != initial[0].shape
            or fixed_mask.shape != (batch, horizon, 1)
            or fixed_mask.dtype != jnp.bool_
        ):
            raise ValueError("Invalid committed action inputs")
        prefix, prefix_mask, prefix_ar = self.embed_prefix(observation)
        _, cache = self.PaliGemma.llm(
            [prefix, None],
            mask=make_attn_mask(prefix_mask, prefix_ar),
            positions=jnp.cumsum(prefix_mask, axis=1) - 1,
        )

        def denoise(index, values):
            time = jnp.full((batch,), 1 - index / num_steps)
            if fixed_actions is not None:
                # Pin only the committed controls on their original flow paths.
                # The latent-action streams continue to denoise freely.
                t = time[:, None, None]
                pinned = t * initial[0] + (1 - t) * fixed_actions
                values = (jnp.where(fixed_mask, pinned, values[0]), *values[1:])
            suffix, suffix_mask, suffix_ar, condition = self.joint_suffix(
                observation, values[0], time, *values[1:]
            )
            prefix_attention = jnp.broadcast_to(
                prefix_mask[:, None, :], (batch, suffix.shape[1], prefix.shape[1])
            )
            mask = jnp.concatenate(
                (prefix_attention, make_attn_mask(suffix_mask, suffix_ar)), axis=-1
            )
            positions = (
                jnp.sum(prefix_mask, axis=-1)[:, None]
                + jnp.cumsum(suffix_mask, axis=1)
                - 1
            )
            (_, output), _ = self.PaliGemma.llm(
                [None, suffix],
                mask=mask,
                positions=positions,
                kv_cache=cache,
                adarms_cond=[None, condition],
            )
            return tuple(
                value - velocity / num_steps
                for value, velocity in zip(
                    values, self.predictions(output), strict=True
                )
            )

        sampled = jax.lax.fori_loop(0, num_steps, denoise, initial)[0]
        if fixed_actions is not None:
            return jnp.where(fixed_mask, fixed_actions, sampled)
        return sampled
