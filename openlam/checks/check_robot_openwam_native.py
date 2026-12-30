"""Exercise a real small two-layer Wan DiT + ActionDiT + LA on a CPU."""

from copy import deepcopy

import pytest
import torch
from torch import nn

pytest.importorskip("openwam")
from openwam.model.action_backbone.scheduler import ActionScheduler
from wuji_openlam.infer import dense_schedule
from wam_openlam.latent_action.faas82_la4096 import la_objective, noise_teacher
from wam_openlam.latent_action.objective import LatentObjective
from wam_openlam.latent_action.per_view import PerViewHeads
from wuji_openlam.policy import Inference, MutualDriver, Policy
from wuji_openlam.profiles import PROFILES


def tiny(mutual=False, inference=False):
    torch.manual_seed(32)
    from dataclasses import replace

    spec = replace(PROFILES["wuji_three"], mutual=mutual)
    dit = dict(
        has_image_input=False,
        patch_size=[1, 2, 2],
        in_dim=48,
        out_dim=48,
        dim=64,
        ffn_dim=128,
        freq_dim=16,
        text_dim=64,
        num_heads=2,
        num_layers=2,
        eps=1e-6,
        seperated_timestep=True,
        require_clip_embedding=False,
        require_vae_embedding=False,
        fuse_vae_embedding_in_latents=True,
    )
    source = dict(
        components=[
            dict(
                attr="dit",
                model_class="openwam.model.video_backbone.wan.models.dit.WanModel",
                extra_kwargs=dit,
            )
        ]
    )
    cfg = dict(
        framework="dual_system",
        variant="joint_self_attn",
        dim=64,
        ffn_dim=128,
        attention_mask_mode="mutual",
        video_attention_mask_mode="first_frame_causal",
        action_dim=80,
        bridge_layers=[0, 1],
        text_dim=64,
        video_backbone={"name": "wan22_ti2v_5b", "_source": source, "_materialize_weights": True},
    )
    model = (Inference if inference else Policy)(cfg=cfg)
    la = deepcopy(model.action_backbone)
    la.action_encoder = nn.Identity()
    la.action_decoder = nn.Identity()
    la.concat_heads = PerViewHeads(64, spec.layout)
    model.la_backbone = la
    model.la_objective = LatentObjective("velocity", [0] * 3, [1] * 3)
    model.la_loss_weight = 0.1
    if mutual:
        model._mot_driver = MutualDriver(
            model.video_backbone, model.action_backbone, **model._mot_driver_kwargs
        )
    model.set_dtype_device(torch.float32, torch.device("cpu"))
    model.init_training_schedulers(1000)
    return model


def inputs():
    clean = torch.randn(1, 48, 3, 4, 4)
    return dict(
        context=torch.randn(1, 2, 64),
        seq_lens=torch.tensor([2]),
        context_mask=torch.ones(1, 2, dtype=torch.bool),
        input_latents=clean,
        first_frame_latents=clean[:, :, :1].clone(),
        fuse_vae_embedding_in_latents=True,
        actions=torch.randn(1, 32, 80),
        action_is_pad=torch.zeros(1, 32, 80, dtype=torch.bool),
        video_is_pad=torch.zeros(1, 2, dtype=torch.bool),
        num_clean_prefix_frames=0,
        la_targets=torch.randn(1, 32, 3 * 7168),
        la_valid=torch.ones(1, 32, 3, 2, dtype=torch.bool),
    )


def test_native_update(tmp_path):
    m = tiny()
    x = inputs()
    x["la_valid"][:, 4:, 1] = False
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    before = m.la_backbone.concat_heads.encoders[0].weight.detach().clone()
    result = m.compute_loss(
        **x, lambda_action=1.0, lambda_video=1.0, use_gradient_checkpointing=True
    )
    loss = result["loss"]
    torch.testing.assert_close(
        loss.detach(), result["loss_video"] + result["loss_action"] + 0.1 * result["loss_la"]
    )
    loss.backward()
    for branch in (m.la_backbone, m.action_backbone, m.video_backbone):
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
            for p in branch.parameters()
        )
    opt.step()
    assert not torch.equal(before, m.la_backbone.concat_heads.encoders[0].weight)
    path = str(tmp_path / "policy.safetensors")
    m.save_checkpoint(path)
    restored = tiny()
    restored.load_checkpoint(path, strict=True)
    torch.testing.assert_close(restored.state_dict(), m.state_dict(), rtol=0, atol=0)
    with torch.no_grad():
        x["la_valid"][:] = False
        r = restored.compute_loss(**x)
        assert r["loss_la"] == 0 and r["loss_action"] > 0
    assert len(dense_schedule(m, 20)) == 21


@pytest.mark.parametrize("mutual", [False, True])
def test_attention_by_perturbation(mutual):
    m = tiny(mutual).eval()
    x = inputs()
    acts = x.pop("actions")
    la = x.pop("la_targets")
    x["la_camera_valid"] = x.pop("la_valid")[..., 0]
    x["latents"] = x.pop("input_latents")
    x["latents"][:, :, :1] = x["first_frame_latents"]
    x["timestep"] = torch.tensor([500.0])
    x.pop("action_is_pad")
    x.pop("video_is_pad")

    def call(a, latent):
        return m(a, torch.tensor([500.0]), noisy_la=latent, la_timestep=torch.tensor([500.0]), **x)

    with torch.no_grad():
        v, a, latent = call(acts, la)
        v2, a2, l2 = call(torch.randn_like(acts), la)
        assert not torch.equal(a, a2)
        if mutual:
            assert not torch.equal(latent, l2) and not torch.equal(v, v2)
        else:
            torch.testing.assert_close(latent, l2, rtol=0, atol=0)
            torch.testing.assert_close(v, v2, rtol=0, atol=0)
        assert not torch.equal(a, call(acts, torch.randn_like(la))[1])
        x["la_camera_valid"][:, :, 1] = False
        changed = la.clone()
        changed[:, :, 7168 : 2 * 7168] += 100
        torch.testing.assert_close(call(acts, la)[1], call(acts, changed)[1], rtol=0, atol=0)


def test_native_noise():
    sched = ActionScheduler()
    sched.set_timesteps(1000, training=True)
    layout = PROFILES["wuji_three"].layout
    x = torch.randn(1, 32, 21504)
    valid = torch.ones(1, 32, 3, 2, dtype=torch.bool)
    valid[:, 3:] = False
    obj = LatentObjective("velocity", [0.1, 0.2, 0.3], [0.7, 0.8, 0.9])
    noisy, _, ids, target, supervised, visible = noise_teacher(
        x, valid, sched, "cpu", torch.float32, obj, layout
    )
    z = obj.standardize(x).masked_fill(~visible.repeat_interleave(7168, -1), 0)
    torch.testing.assert_close(
        noisy, z + sched.sigmas[ids].reshape(-1, 1, 1) * target, atol=1e-6, rtol=1e-5
    )
    assert not noisy[:, 3:].any()
    assert la_objective(target, target, supervised, ids, sched)[0] == 0


def test_native_sampler_from_embedded_inputs(monkeypatch):
    import numpy as np
    from wuji_openlam.infer import predict

    m = tiny(inference=True).eval()
    # Precomputed latents replace the external tokenizer and VAE only.
    ctx = torch.randn(1, 2, 64)
    z = torch.randn(1, 48, 3, 4, 4)

    def prepared(**kwargs):
        return dict(
            latents=z.clone(),
            first_frame_latents=z[:, :, :1].clone(),
            context=ctx,
            seq_lens=torch.tensor([2]),
            fuse_vae_embedding_in_latents=True,
        )

    monkeypatch.setattr(m.video_backbone, "preprocess_input_for_inference", prepared)
    active = torch.ones(80, dtype=torch.bool)
    active[-2:] = False

    def call(seed):
        return predict(
            m,
            "wuji_three",
            np.zeros((384, 320, 3), np.uint8),
            "synthetic",
            torch.zeros(2, 4096),
            torch.zeros(80),
            active,
            torch.tensor([True, False, True]),
            steps=3,
            seed=seed,
        )

    first = call(7)
    assert first.shape == (32, 80) and not first[:, -2:].any()
    np.testing.assert_array_equal(call(7), first)
    assert not np.array_equal(call(13), first)
