"""CPU end-to-end smoke using small OpenPI, SigLIP and Gemma dimensions."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("openpi")
import jax
import jax.numpy as jnp
from flax import nnx
from openpi.models import gemma, siglip
from openpi.models import model as model_api
from openpi.models.pi0 import make_attn_mask
from openpi.training import sharding, weight_loaders
from vla_openlam.init_control import (
    install_teacher_heads,
    teacher_heads,
)
from vla_openlam.initialization import initialization_signature
from vla_openlam.joint_model import (
    joint_layout,
    joint_mse,
    pack_joint,
    unpack_joint,
)
from vla_openlam.la_weights import LatentBaseWeightLoader
from vla_openlam.sft import export_policy, initialize, recipe
from vla_openlam.train import compile_train_step, yam_config


def test_pi_projection():
    class Heads(nnx.Module):
        def __init__(self, projection):
            rng = nnx.Rngs(42)
            install_teacher_heads(self, projection, 11, 5, rng)
            self.next = nnx.Linear(5, 2, rngs=rng)

    shared = Heads("shared")
    separate = Heads("independent")
    assert initialization_signature(nnx.state(shared), "shared") == initialization_signature(
        nnx.state(separate), "independent"
    )
    grads = nnx.grad(lambda model: jnp.sum(model.lam_proj_right(jnp.ones((1, 11)))))(separate)
    assert np.all(np.asarray(grads.lam_proj_right.kernel.value) == 1.0)
    assert not np.asarray(grads.lam_proj_base.kernel.value).any()
    assert not np.asarray(grads.lam_proj_left.kernel.value).any()
    assert len({id(getattr(separate, head).kernel) for head in teacher_heads("independent")}) == 3


def test_pi_mask_and_pack():
    obs = {k: jnp.ones(1, dtype=bool) for k in yam_config().latent_cameras}
    spec = yam_config()
    active, starts = joint_layout(
        obs,
        spec.action_horizon,
        spec.latent_cameras,
        attention_mode=spec.attention_mode,
        token_layout=spec.token_layout,
    )
    mask = make_attn_mask(active, starts)[0]
    assert mask.shape == (200, 200)
    assert mask[:150, :150].all() and not mask[:150, 150:].any() and mask[150:].all()
    x = jnp.arange(1 * 50 * 4 * 3).reshape(1, 50, 4, 3)
    stacked = pack_joint(x, "la_action_blocks")
    assert (stacked[:, 150:] == x[:, :, 3]).all()
    assert (unpack_joint(stacked, 4, "la_action_blocks") == x).all()
    outputs = [jnp.ones((1, 50, 32)) for _ in range(4)]
    zero = [jnp.zeros_like(a) for a in outputs]
    valid = {k: jnp.zeros((1, 50), dtype=bool) for k in yam_config().latent_cameras}
    valid["action"] = jnp.ones((1, 50), dtype=bool)
    losses = joint_mse(outputs, zero, obs, cameras=spec.latent_cameras, target_masks=valid)
    assert losses[0].sum() == 50 and all(x.sum() == 0 for x in losses[1:])


@pytest.mark.parametrize("projection", ["none", "shared", "independent"])
def test_openpi_update_and_restore(monkeypatch, tmp_path, projection):
    # Only the test doubles use a smaller vocabulary, image tower and projection.
    monkeypatch.setattr(gemma, "PALIGEMMA_VOCAB_SIZE", 256)
    monkeypatch.setattr(
        siglip,
        "decode_variant",
        lambda variant: dict(width=32, depth=1, mlp_dim=64, num_heads=2, patch_size=(56, 56)),
    )
    baseline = projection == "none"
    base_kwargs = dict(paligemma_variant="dummy", action_expert_variant="dummy", dtype="float32")
    base = replace(recipe("none", 0).model, **base_kwargs)
    cfg = recipe(projection, 0 if baseline else 0.1)
    if not baseline:
        base_kwargs.update(latent_projected_dim=32, latent_width=4, latent_input_dim=28)
    cfg = replace(cfg, batch_size=2, model=replace(cfg.model, **base_kwargs))
    key = jax.random.key(42)
    params = nnx.state(base.create(key), nnx.Param).to_pure_dict()
    import orbax.checkpoint as ocp

    path = tmp_path / "base"
    with ocp.PyTreeCheckpointer() as cp:
        cp.save(path, {"params": params})
    loader = (
        weight_loaders.CheckpointWeightLoader(str(path))
        if baseline
        else LatentBaseWeightLoader(str(path), projection)
    )
    mesh = sharding.make_mesh(1)
    state, layout = initialize(cfg, key, mesh, loader)
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    step = compile_train_step(cfg, key, layout, ds, micro_batch=1, fused=True, baseline=baseline)
    targets = {}
    if not baseline:
        receipt = initialization_signature(state.params, projection)
        if projection == "independent":
            shared_cfg = replace(cfg, model=replace(cfg.model, projection="shared"))
            shared_state, _ = initialize(
                shared_cfg, key, mesh, LatentBaseWeightLoader(str(path), "shared")
            )
            assert receipt == initialization_signature(shared_state.params, "shared")
            del shared_state
        targets = {
            c: {"physical_latent_action": jnp.ones((2, 50, 7, 4)) * (i + 1)}
            for i, c in enumerate(yam_config().latent_cameras)
        }
        targets["valid"] = {
            c: jnp.ones((2, 50), dtype=bool) for c in (*yam_config().latent_cameras, "action")
        }
    obs, actions = cfg.model.fake_obs(2), cfg.model.fake_act(2)
    with sharding.set_mesh(mesh):
        state, metrics = step(state, (obs, actions, targets))
    assert int(state.step) == 1
    assert np.isfinite(float(metrics["loss"])) and float(metrics["grad_norm"]) > 0
    if not baseline:
        assert float(metrics["projection_grad_norm"]) > 0
        if projection == "independent":
            assert all(float(metrics[h + "_grad_norm"]) > 0 for h in teacher_heads(projection))
        np.testing.assert_allclose(
            float(metrics["loss"]),
            float(metrics["action_loss"])
            + 0.1 * sum(float(metrics[k + "_loss"]) for k in ("front", "right", "wrist")),
            rtol=1e-5,
        )
    from vla_openlam.checkpoint import save_training

    contract = dict(projection=projection, batch_size=cfg.batch_size)
    saved = save_training(tmp_path / "local", state, contract)
    recovered, _ = initialize(cfg, key, mesh, None, resume=saved, contract=contract)
    for x, y in zip(jax.tree.leaves(state), jax.tree.leaves(recovered), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    with pytest.raises(ValueError, match="Resume"):
        initialize(cfg, key, mesh, None, resume=saved, contract={})
    stats = tmp_path / "stats.json"
    stats.write_text("{}")
    export_policy(tmp_path, state, cfg, stats, {"projection": projection})
    path = tmp_path / "step_00000001"
    from vla_openlam.infer import load_policy

    if baseline:
        sample = load_policy(path)
    else:
        params = model_api.restore_params(
            path / "params",
            dtype=None,
            sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]),
        )
        model = cfg.model.load(params, remove_extra_params=False)
        model.eval()
        from openpi.shared.nnx_utils import module_jit

        sample = module_jit(model.sample_actions)
    action = sample(key, cfg.model.fake_obs(), num_steps=2)
    assert action.shape == (1, 50, 32) and np.isfinite(np.asarray(action)).all()

    # The Piper sender may have one to ten committed rows at capture time.
    from vla_openlam.infer import _load, prefix_sampler
    from vla_openlam.piper_prefix import encode_prefix

    sampler = prefix_sampler(_load(path) if baseline else model)
    prefix = np.linspace(0.01, 0.09, 140, dtype=np.float32).reshape(10, 14)
    _, kwargs = encode_prefix(
        prefix, np.zeros(14, np.float32), {"actions": (np.zeros(14), np.ones(14))}
    )
    pinned = sampler(key, cfg.model.fake_obs(), num_steps=2, **kwargs)
    np.testing.assert_array_equal(pinned[:, :10], kwargs["fixed_actions"][:, :10])
    assert np.isfinite(np.asarray(pinned)).all()
    # Zero-initialized attention gates can make unpinned rows identical.
    # With an empty mask the entire sampler must reduce to the unmodified path.
    kwargs["fixed_mask"] = jnp.zeros_like(kwargs["fixed_mask"])
    unpinned = sampler(key, cfg.model.fake_obs(), num_steps=2, **kwargs)
    np.testing.assert_allclose(unpinned, action, rtol=2e-6, atol=2e-6)
    assert not np.array_equal(pinned[:, :10], action[:, :10])
    with pytest.raises(ValueError):
        encode_prefix(np.zeros((11, 14)), np.zeros(14), {})

    # Both pure PyTrees and older NNX .value archives are supported.
    from vla_openlam.portable import export_params, load_params

    result = export_params(path / "params", path / "model.safetensors")
    assert not list(path.glob(".openlam-export-*"))
    with pytest.raises(ValueError, match="new .safetensors"):
        export_params(path / "params", path / "model.safetensors")
    restored = load_params(path / "model.safetensors", jax.devices()[0])
    expected = model_api.restore_params(path / "params", restore_type=np.ndarray)
    assert jax.tree.structure(expected) == jax.tree.structure(restored)
    assert result["parameters"] == sum(v.size for v in jax.tree.leaves(expected))
    for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(restored), strict=True):
        assert x.dtype == y.dtype and x.tobytes() == np.asarray(y).tobytes()
    if baseline:
        pred = load_policy(path)(key, cfg.model.fake_obs(), num_steps=2)
        np.testing.assert_array_equal(action, pred)


def test_failed_policy_export_leaves_no_partial_file(tmp_path, monkeypatch):
    from vla_openlam import portable

    class BrokenTensor:
        shape = (1,)
        dtype = type(
            "DType", (), {"name": "float32", "numpy_dtype": np.dtype(np.float32)}
        )()

    def fail(_):
        raise OSError("Interrupted tensor read")

    monkeypatch.setattr(portable, "_arrays", lambda path: {"small": BrokenTensor()})
    monkeypatch.setattr(portable, "_chunks", fail)
    with pytest.raises(OSError, match="Interrupted tensor read"):
        portable.export_params(tmp_path / "params", tmp_path / "model.safetensors")
    assert not list(tmp_path.iterdir())

@pytest.mark.parametrize("joint", [False, True])
def test_prefix_during_flow(monkeypatch, joint):
    """Detect a sampler that restores the prefix only after the final denoising step."""
    from types import SimpleNamespace

    from vla_openlam.joint_model import LatentPi05
    from vla_openlam.piper_prefix import sample_baseline

    monkeypatch.setattr(model_api, "preprocess_observation", lambda rng, obs, train: obs)
    obs = SimpleNamespace(state=jnp.zeros((1, 32)))
    shape = (1, 50, 32)

    def tokens(x):
        return x, jnp.ones(x.shape[:2], bool), jnp.zeros(x.shape[1], bool)

    def llm(inputs, **kw):
        if inputs[1] is None:
            return (inputs[0], None), None
        # An analytically tractable coupling. Every unpinned control reads row 0.
        return (None, jnp.broadcast_to(inputs[1][:, :1], shape)), None

    model = SimpleNamespace(
        action_dim=32,
        action_horizon=50,
        latent_projected_dim=32,
        latent_cameras=("base", "right", "left"),
        embed_prefix=lambda observation: tokens(jnp.zeros((1, 1, 32))),
        embed_suffix=lambda observation, x, time: (*tokens(x), None),
        joint_suffix=lambda observation, x, time, *latents: (*tokens(x), None),
        predictions=lambda y: (y, *[jnp.zeros_like(y)] * 3),
        action_out_proj=lambda y: y,
        PaliGemma=SimpleNamespace(llm=llm),
    )
    key = jax.random.key(137)
    noise = jax.random.normal(jax.random.split(key, 4)[0] if joint else key, shape)
    pinned = jnp.full(shape, 0.75)
    kwargs = dict(fixed_actions=pinned, fixed_mask=jnp.arange(50)[None, :, None] < 1)
    sampler = LatentPi05.sample_actions if joint else sample_baseline
    result = sampler(model, key, obs, num_steps=2, **kwargs)
    # Two Euler steps. First velocity is the initial noise at row 0.
    # The second reads the midpoint of the pinned path, not the first prediction.
    expected = noise[:, 1:] - 0.75 * noise[:, :1] - 0.25 * pinned[:, :1]
    np.testing.assert_allclose(result[:, 1:], expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(result[:, :1], pinned[:, :1])
