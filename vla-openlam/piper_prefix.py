"""Condition a Piper baseline on the acknowledged outgoing reference."""

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api
from openpi.models.pi0 import make_attn_mask

from .episodes import normalize, relative_actions
from .execute import checked_prefix


def encode_prefix(value, state, stats):
    q = checked_prefix(value)
    target = np.zeros((1, 50, 32), dtype=np.float32)
    target[0, : len(q), :14] = normalize(relative_actions(state, q), stats["actions"])
    mask = np.arange(50)[None, :, None] < len(q)
    return q, dict(fixed_actions=jnp.asarray(target), fixed_mask=jnp.asarray(mask))


def sample_baseline(self, rng, observation, *, num_steps, fixed_actions, fixed_mask):
    """Flow inpainting for an unmodified OpenPI model. Use only with a committed prefix."""
    obs = model_api.preprocess_observation(None, observation, train=False)
    batch = obs.state.shape[0]
    noise = jax.random.normal(rng, (batch, self.action_horizon, self.action_dim))
    if (
        fixed_actions.shape != noise.shape
        or fixed_mask.shape != (*noise.shape[:2], 1)
        or fixed_mask.dtype != jnp.bool_
    ):
        raise ValueError("Unexpected prefix shape or dtype")
    dt = -1.0 / num_steps
    prefix, prefix_mask, prefix_ar = self.embed_prefix(obs)
    _, cache = self.PaliGemma.llm(
        [prefix, None],
        mask=make_attn_mask(prefix_mask, prefix_ar),
        positions=jnp.cumsum(prefix_mask, axis=1) - 1,
    )

    def bind(x, t):
        return jnp.where(fixed_mask, t * noise + (1 - t) * fixed_actions, x)

    def step(carry):
        x, time = carry
        x = bind(x, time)
        suffix, mask, ar, condition = self.embed_suffix(
            obs, x, jnp.broadcast_to(time, batch)
        )
        attention = jnp.broadcast_to(
            prefix_mask[:, None, :], (batch, suffix.shape[1], prefix.shape[1])
        )
        full = jnp.concatenate((attention, make_attn_mask(mask, ar)), axis=-1)
        positions = (
            jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(mask, axis=1) - 1
        )
        (_, out), _ = self.PaliGemma.llm(
            [None, suffix],
            mask=full,
            positions=positions,
            kv_cache=cache,
            adarms_cond=[None, condition],
        )
        velocity = self.action_out_proj(out[:, -self.action_horizon :])
        return bind(x + dt * velocity, time + dt), time + dt

    actions, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (noise, 1.0))
    return jnp.where(fixed_mask, fixed_actions, actions)
