"""Native joint-flow gradient and OpenPI optimizer/EMA update equations."""

import dataclasses


def build_gradient_functions(config, train_rng, *, baseline=False):
    """Use the official update/filter/EMA equations, replacing only joint loss."""
    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    import optax
    from openpi.shared import nnx_utils

    def loss_fn(model, rng, observation, actions, lam_out):
        if baseline:
            # Exact native action flow-matching MSE: no teacher, projections or latent tokens.
            loss = jnp.mean(model.compute_loss(rng, observation, actions, train=True))
            return loss, {"action_loss": loss, "loss": loss}
        values = model.compute_loss(
            rng, observation, actions, train=True, lam_out=lam_out
        )
        from .joint_model import CAMERA_PROJECTIONS, DEFAULT_CAMERAS

        cameras = getattr(config.model, "latent_cameras", DEFAULT_CAMERAS)
        names = ("action_loss", *[CAMERA_PROJECTIONS[c][2] for c in cameras])
        metrics = {
            name: jnp.mean(value) for name, value in zip(names, values, strict=True)
        }
        la = sum(metrics[name] for name in names[1:])
        loss = metrics["action_loss"] + config.la_loss_weight * la
        metrics["la_loss_unweighted"] = la
        metrics["la_loss_weighted"] = config.la_loss_weight * la
        return loss, dict(metrics, loss=loss)

    def gradient(state, observation, actions, lam_out, micro_index):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        rng = jax.random.fold_in(jax.random.fold_in(train_rng, state.step), micro_index)
        (_, metrics), grads = nnx.value_and_grad(
            loss_fn, argnums=nnx.DiffState(0, config.trainable_filter), has_aux=True
        )(model, rng, observation, actions, lam_out)
        return grads, metrics

    def update(state, grads):
        # This is the update section of pinned OpenPI scripts/train.py::train_step.
        # Clipping occurs inside this one optimizer update, after accumulation.
        model = nnx.merge(state.model_def, state.params)
        params = state.params.filter(config.trainable_filter)
        updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
        new_params = optax.apply_updates(params, updates)
        nnx.update(model, new_params)
        new_params = nnx.state(model)
        new_state = dataclasses.replace(
            state, step=state.step + 1, params=new_params, opt_state=new_opt_state
        )
        if state.ema_decay is not None:
            new_state = dataclasses.replace(
                new_state,
                ema_params=jax.tree.map(
                    lambda old, new: state.ema_decay * old
                    + (1 - state.ema_decay) * new,
                    state.ema_params,
                    new_params,
                ),
            )
        kernel_params = nnx.state(
            model,
            nnx.All(
                nnx.Param,
                nnx.Not(
                    nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")
                ),
                lambda _, x: x.value.ndim > 1,
            ),
        )
        metrics = {
            "grad_norm": optax.global_norm(grads),
            "vision_grad_norm": optax.global_norm(
                grads.filter(lambda path, _: path[:2] == ("PaliGemma", "img"))
            ),
            "llm_grad_norm": optax.global_norm(
                grads.filter(lambda path, _: path[:2] == ("PaliGemma", "llm"))
            ),
            "param_norm": optax.global_norm(kernel_params),
        }
        if not baseline:
            from .init_control import teacher_heads

            heads = teacher_heads(config.model.projection)
            metrics["projection_grad_norm"] = optax.global_norm(
                grads.filter(lambda path, _: path[0] in heads)
            )
            if config.model.projection == "independent":
                for head in heads:
                    metrics[head + "_grad_norm"] = optax.global_norm(
                        grads.filter(lambda path, _, name=head: path[0] == name)
                    )
        return new_state, metrics

    return gradient, update


def build_accumulated_step(
    config, train_rng, *, micro_batch: int, baseline: bool = False
):
    """Fuse one effective batch's gradient accumulation and single AdamW/EMA update.

    The micro-index RNG rule and mean-of-microbatch gradients match the Python
    loop. Changing micro_batch changes random draw grouping, so that transition
    must be recorded rather than described as bitwise-equivalent continuation.
    """
    import jax
    import jax.numpy as jnp

    if config.batch_size % micro_batch:
        raise ValueError("Microbatch must divide the effective batch")
    gradient, update = build_gradient_functions(config, train_rng, baseline=baseline)
    count = config.batch_size // micro_batch

    def train_step(state, observation, actions, targets):
        def part(index):
            batch = jax.tree.map(
                lambda value: jax.lax.dynamic_slice_in_dim(
                    value, index * micro_batch, micro_batch, axis=0
                ),
                (observation, actions, targets),
            )
            return gradient(state, *batch, jnp.asarray(index, jnp.int32))

        first = part(0)

        def accumulate(index, accumulated):
            return jax.tree.map(lambda a, b: a + b, accumulated, part(index))

        accumulated = jax.lax.fori_loop(1, count, accumulate, first)
        grads, metrics = jax.tree.map(lambda value: value / count, accumulated)
        state, update_metrics = update(state, grads)
        return state, dict(metrics, **update_metrics)

    return train_step


def compile_train_step(
    config,
    train_rng,
    state_sharding,
    data_sharding,
    *,
    micro_batch: int,
    fused: bool,
    baseline: bool = False,
):
    """Compile the selected execution path; both return one complete optimizer update."""
    import jax
    import jax.numpy as jnp
    from openpi.models import model as model_api

    replicated = jax.sharding.NamedSharding(
        data_sharding.mesh, jax.sharding.PartitionSpec()
    )
    if fused:
        compiled = jax.jit(
            build_accumulated_step(
                config, train_rng, micro_batch=micro_batch, baseline=baseline
            ),
            in_shardings=(state_sharding, data_sharding, data_sharding, data_sharding),
            out_shardings=(state_sharding, replicated),
            donate_argnums=(0,),
        )

        def fused_step(state, batch):
            observation, actions, targets = batch
            if isinstance(observation, dict):
                observation = model_api.Observation.from_dict(observation)
            return compiled(
                state, *jax.device_put((observation, actions, targets), data_sharding)
            )

        return fused_step

    gradient, update = build_gradient_functions(config, train_rng, baseline=baseline)
    grad_sharding = state_sharding.params.filter(config.trainable_filter)
    gradient = jax.jit(
        gradient,
        in_shardings=(
            state_sharding,
            data_sharding,
            data_sharding,
            data_sharding,
            replicated,
        ),
        out_shardings=(grad_sharding, replicated),
    )
    update = jax.jit(
        update,
        in_shardings=(state_sharding, grad_sharding),
        out_shardings=(state_sharding, replicated),
        donate_argnums=(0, 1),
    )
    add = jax.jit(
        lambda a, b: jax.tree.map(lambda x, y: x + y, a, b), donate_argnums=(0, 1)
    )
    count = config.batch_size // micro_batch
    average = jax.jit(
        lambda a: jax.tree.map(lambda x: x / count, a), donate_argnums=(0,)
    )

    def unfused_step(state, batch):
        accumulated = None
        for micro in range(count):
            lo, hi = micro * micro_batch, (micro + 1) * micro_batch
            observation, actions, targets = jax.tree.map(lambda a: a[lo:hi], batch)
            if isinstance(observation, dict):
                observation = model_api.Observation.from_dict(observation)
            observation, actions, targets = jax.device_put(
                (observation, actions, targets), data_sharding
            )
            part = gradient(
                state, observation, actions, targets, jnp.asarray(micro, jnp.int32)
            )
            accumulated = part if accumulated is None else add(accumulated, part)
        grads, metrics = average(accumulated)
        state, update_metrics = update(state, grads)
        return state, dict(metrics, **update_metrics)

    return unfused_step


def yam_config():
    """Create the three-view π0.5 model configuration used on YAM."""
    from .init_control import CAMERA_TEACHER_HEADS
    from .joint_model import LatentPi05Config

    return LatentPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=50,
        max_token_len=200,
        discrete_state_input=True,
        latent_tokens=7,
        latent_width=1024,
        latent_input_dim=7168,
        latent_projected_dim=2048,
        latent_cameras=tuple(CAMERA_TEACHER_HEADS),
        attention_mode="modality_causal",
        token_layout="la_action_blocks",
        projection="independent",
    )
