"""CPU numerics and production-shape checks for the per-camera P2 policy."""
from pathlib import Path
from types import SimpleNamespace

import torch
from openwam.model.action_backbone.separate_action_dit import ActionDiT
from openwam.model.latent_action.concat4096 import joint_mask
from openwam.model.latent_action.faas82_la4096 import NativeLAArchitecture, make_la_branch
from openwam.model.latent_action.layout import VIEW_DIM, ViewLayout
from openwam.model.latent_action.per_view import PerViewHeads

def check_native_shapes(layout):
    with torch.device("meta"):
        action = ActionDiT(action_dim=82, dim=1024, ffn_dim=4096, num_layers=30,
                           num_heads=24, attn_head_dim=128, video_dim=3072,
                           bridge_layers=tuple(range(30)), variant="joint_self_attn")
        branch = make_la_branch(action, 4096, layout)
        h = branch.concat_heads.encode(torch.empty(1, 32, layout.dim),
                                       torch.ones(1, 32, 3, dtype=torch.bool))
        assert h.shape == (1, 96, 4096)
        state = branch.prepare_state(h, torch.empty(1), context=torch.empty(1, 2, 4096))
        for layer in range(30):
            q, k, v, post = branch.pre_attn_at_layer(layer, state)
            assert q.shape == k.shape == v.shape == (1, 96, 3072)
            state = branch.post_attn_at_layer(layer, state, q, post)
        assert branch.concat_heads.decode(branch.extract_prediction(state)).shape == (1, 32, 21504)


def check_heads_and_mask(layout):
    heads = PerViewHeads(8, layout)
    source = torch.randn(1, 32, layout.dim, requires_grad=True)
    valid = torch.ones(1, 32, 3, dtype=torch.bool)
    valid[:, :, 1] = False
    h = heads.encode(source, valid).unflatten(1, (32, 3))
    assert not h[:, :, 1].count_nonzero()
    h[:, :, 2].sum().backward()
    grad = source.grad.unflatten(-1, (3, VIEW_DIM))
    assert not grad[:, :, :2].count_nonzero() and grad[:, :, 2].count_nonzero()
    base = torch.ones(35, 35, dtype=torch.bool)
    base[0, 1:3] = False
    m = joint_mask(base, 3, 32, valid.flatten(1, 2).unsqueeze(-1), modality_causal=True)[0, 0]
    torch.testing.assert_close(m[:3, :3], base[:3, :3])
    assert not m[:3, 3:].any() and not m[3:99, 99:].any()
    assert m[3:, :3].all() and m[99:, 99:].all()
    torch.testing.assert_close(m[3:, 3:99], valid.flatten().expand(128, 96))


def check_forward(layout):
    # Exercise the real three-stream forward, mask, RoPE assignment, split and decoder,
    # with narrow synthetic backbones so perturbations can be checked numerically on CPU.
    width = 8

    class Stream:
        num_heads = 1
        action_dim = 82

        def prepare_state(self, x, t, **kw):
            return SimpleNamespace(payload=SimpleNamespace(
                x_action=x[..., :width], action_freqs=torch.arange(x.shape[1])))

        def pre_attn_at_layer(self, layer, state):
            x = state.payload.x_action
            if x.shape[1] == 96:
                torch.testing.assert_close(state.payload.action_freqs, torch.arange(32).repeat_interleave(3))
            return x, x, x, None

        def post_attn_at_layer(self, layer, state, out, ctx):
            state.payload.x_action = state.payload.x_action + out
            return state

        def extract_prediction(self, state):
            return state.payload.x_action

    class Video:
        num_layers = 3

        def prepare(self, *, latents, **kw):
            return SimpleNamespace(hidden_states=latents)

        def pre_attn_at_layer(self, layer, state):
            x = state.hidden_states
            return x, x, x, None

        def post_attn_at_layer(self, layer, state, out, ctx):
            state.hidden_states = state.hidden_states + out
            return state

        def finalize(self, state):
            return state.hidden_states

    driver = SimpleNamespace(_video_tokens_per_frame=lambda v: 1,
                             _build_attention_mask=lambda s_video, s_action, **kw:
                             torch.ones((s_video+s_action,)*2, dtype=torch.bool))
    model = SimpleNamespace(video_backbone=Video(), action_backbone=Stream(), la_backbone=Stream(),
                            _mot_driver=driver, _append_proprio_context_token=lambda inputs, _: inputs)
    model.la_backbone.concat_heads = PerViewHeads(width, layout)
    vid = torch.randn(1, 3, width)
    la = torch.randn(1, 32, layout.dim)
    act = torch.randn(1, 32, 82)
    def run(video, latent, action):
        return NativeLAArchitecture.forward(model, action, torch.ones(1), noisy_la=latent,
                    la_timestep=torch.ones(1), la_camera_valid=torch.ones(1,32,3,dtype=torch.bool),
                    latents=video)
    with torch.no_grad():
        v, a, l = run(vid, la, act)
        va, aa, la_out = run(vid, la, act + 3)
        vl, al, ll = run(vid, la + 3, act)
        vv, av, lv = run(vid + 3, la, act)
        for camera in range(3):
            changed = la.clone().unflatten(-1, (3, VIEW_DIM))
            changed[:, :, camera] += 3
            v1, a1, l1 = run(vid, changed.flatten(-2), act)
            torch.testing.assert_close(v, v1, rtol=0, atol=0)
            assert (a-a1).abs().max() > 1e-4
            deltas = (l - l1).unflatten(-1, (3, VIEW_DIM)).abs().amax(dim=(0, 1, 3))
            assert (deltas > 1e-4).all(), "All three LA views must be mutually visible"
    for unchanged in ((v, va), (l, la_out), (v, vl)):
        torch.testing.assert_close(*unchanged, rtol=0, atol=0)
    for first, second in ((a, aa), (a, al), (l, ll), (a, av), (l, lv), (v, vv)):
        assert (first-second).abs().max() > 1e-4


if __name__ == "__main__":
    torch.manual_seed(42)
    layout = ViewLayout(separate_tokens=True, modality_causal=True)
    check_heads_and_mask(layout)
    check_forward(layout)
    check_native_shapes(layout)
    print("PASS per-view projections, 96-token mask, multilayer directionality, 30-layer meta shapes")
