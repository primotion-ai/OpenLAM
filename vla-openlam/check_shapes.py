"""Trace all three policy graphs on CPU without allocating 3B parameters."""

import jax
import jax.numpy as jnp
from flax import nnx

from .sft import recipe

EXPECTED = {"none": 3353433872, "shared": 3380708112, "independent": 3410072336}


def trace(projection):
    config = recipe(projection, 0 if projection == "none" else 0.1).model

    def compute(key):
        model = config.create(key)
        obs, actions = config.fake_obs(), config.fake_act()
        args = {}
        if projection != "none":
            data = {
                c: {"physical_latent_action": jnp.ones((1, 50, 7, 1024))}
                for c in config.latent_cameras
            }
            data["valid"] = {
                k: jnp.ones((1, 50), dtype=bool) for k in ("action", *config.latent_cameras)
            }
            args["lam_out"] = data
        losses = model.compute_loss(key, obs, actions, train=True, **args)
        model.eval()
        policy = model.sample_actions(key, obs, num_steps=10)
        return nnx.state(model, nnx.Param).to_pure_dict(), losses, policy

    params, losses, chunk = jax.eval_shape(compute, jax.random.key(42))
    count = sum(x.size for x in jax.tree.leaves(params))
    assert count == EXPECTED[projection], count
    assert chunk.shape == (1, 50, 32), chunk.shape
    print(
        projection,
        count,
        "losses",
        jax.tree.map(lambda x: x.shape, losses),
        "chunk",
        chunk.shape,
        flush=True,
    )


if __name__ == "__main__":
    for mode in EXPECTED:
        trace(mode)
