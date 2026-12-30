"""Exercise the published action layouts with small transformers and real shard I/O."""
from dataclasses import asdict
import json

import pytest
import torch

from openlam.evaluation.larybench.features import encode, pair_tensor
from openlam.export import write_shards
from openlam.inference import checkpoint_spec, encode_views, load_model
from openlam.models.blocks import patchify
from openlam.models.config import ExperimentConfig, ModelConfig, TIERS, VQConfig
from openlam.models.v5 import V5LAM
from openlam.models.vq import VQ3B


@pytest.mark.parametrize("slots,width,step,vq", [
    (1, 1024, 10000, False),
    (7, 128, 10000, False),
    (7, 256, 10000, False),
    (7, 1024, 5000, True),
    (7, 1024, 10000, True),
])
def test_3b_ablations(tmp_path, monkeypatch, slots, width, step, vq):
    monkeypatch.setitem(TIERS, "3B", (64, 1, 1))
    torch.manual_seed(step + width)
    config_cls = VQConfig if vq else ModelConfig
    spec = config_cls(*TIERS["3B"], action_tokens=slots, latent_dim=width)
    source = (VQ3B if vq else V5LAM)(ExperimentConfig(spec)).eval()
    metadata = dict(asdict(spec), architecture="native_vq" if vq else "v5")
    info = dict(architecture="OpenLAM", tier="3B", model=metadata, step=step)
    dest = tmp_path / f"step_{step:08d}"
    state = source.state_dict()
    write_shards(dest, info, [list(state)[::2], list(state)[1::2]],
                 lambda names: {k: state[k].contiguous() for k in names})

    frames = torch.randint(256, (2, 2, 224, 224, 3), dtype=torch.uint8)
    rgb = pair_tensor(frames)
    patches = patchify(rgb, spec.patch_size)
    with torch.no_grad():
        if vq:
            b = source.backbone
            raw = b.to_codebook(source.encode_action_features(patches)).squeeze(1)
            # Independent nearest-neighbour reference. Never send code IDs to a probe.
            table = b.vector_quantizer.embedding.weight
            ids = torch.cdist(raw.double(), table.double()).argmin(dim=-1)
            expected = raw + (table[ids] - raw)
        else:
            expected = source.encode_raw(patches)
        expected_rgb = source.decode(expected, patches[:, 0], 224, 224)
        full = load_model(dest, check=True)
        for key, value in full.state_dict().items():
            assert torch.equal(value, state[key])
        result = full(rgb)
        torch.testing.assert_close(result["prediction"], expected_rgb, atol=2e-6, rtol=1e-6)
        if vq:
            assert torch.equal(result["indices"], ids)
            assert torch.equal(result["quantized"], expected)
        encoder = load_model(dest, encoder_only=True)
        assert not hasattr(encoder.backbone, "decoder")
        assert expected.shape == (2, slots, width)
        torch.testing.assert_close(encode_views(encoder, rgb[:, None])[:, 0], expected,
                                   atol=2e-6, rtol=1e-6)
        for mode in ("auto", "vq" if vq else "mean"):
            torch.testing.assert_close(encode(encoder, frames, mode), expected, atol=2e-6, rtol=1e-6)
        for mode in ("rp1024", "mean" if vq else "vq"):
            with pytest.raises(ValueError, match="incompatible"):
                encode(encoder, frames, mode)

    index = dest / "model.safetensors.index.json"
    broken = json.loads(index.read_text())
    broken["weight_map"].pop("backbone.action_latent")
    index.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="Unexpected state dict keys"):
        load_model(dest)


@pytest.mark.parametrize("tier,changes", [
    ("1B", {"action_tokens": 1}),
    ("3B", {"action_tokens": 1, "latent_dim": 128}),
    ("3B", {"latent_dim": 512}),
    ("3B", {"width": 4096}),
    ("3B", {"architecture": "unknown"}),
    ("3B", {"architecture": "native_vq", "codebook_size": 256}),
    ("3B", {"architecture": "native_vq", "posterior_logvar_limit": None, "codebook_size": 512}),
    ("3B", {"architecture": "native_vq", "posterior_logvar_limit": None, "codebook_size": 256,
            "corrector": True}),
])
def test_reject_unsupported_layouts(tier, changes):
    model = asdict(ModelConfig(*TIERS[tier]))
    model.update(changes)
    with pytest.raises(ValueError):
        checkpoint_spec(dict(architecture="OpenLAM", tier=tier, model=model))
