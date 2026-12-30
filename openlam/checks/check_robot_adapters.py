import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("omegaconf")

from vla_openlam.episodes import (
    CAMERAS,
    decode_actions,
    read_stats,
    relative_actions,
)
from vla_openlam.episodes import Dataset as PiDataset
from vla_openlam.prepare import prepare
from wuji_openlam.batch import collate_cached, training_inputs
from wuji_openlam.chunked_adamw import ChunkedAdamW
from wuji_openlam.dataset import Dataset, from_prepared, save_episode
from wam_openlam.latent_action.concat4096 import joint_mask
from wuji_openlam.normalization import validate
from wam_openlam.latent_action.per_view import PerViewHeads
from wuji_openlam.prepare_wuji import fit_actions
from wuji_openlam.profiles import PROFILES
from wuji_openlam.sft import engine_config, lr_at
from wuji_openlam.targets import targets, wrist_validity
from wuji_openlam.wuji_actions import SLOTS, decode, normalize

from openlam.checks.robot_helpers import tiny_teacher
from openlam.label import write_labels


def test_masks_and_layout():
    names = {"wuji_three": 96}
    for name, n in names.items():
        layout = PROFILES[name].layout
        with torch.device("meta"):
            layer = PerViewHeads(4096, layout)
            h = layer.encode(
                torch.empty(2, 32, layout.dim), torch.ones(2, 32, layout.count, dtype=torch.bool)
            )
            assert h.shape == (2, n, 4096) and layer.decode(h).shape == (2, 32, layout.dim)
        base = torch.ones((8, 8), dtype=torch.bool)
        base[0, 1:4] = False
        valid = torch.ones((2, n, 1), dtype=torch.bool)
        valid[1, -1] = False
        mask = joint_mask(base, 4, 4, valid, modality_causal=True)[:, 0]
        assert torch.equal(mask[0, :4, :4], base[:4, :4])
        assert not mask[:, :4, 4:].any() and not mask[:, 4 : 4 + n, 4 + n :].any()
        assert mask[0, 4 : 4 + n, : 4 + n].all() and mask[0, 4 + n :, :].all()
        assert not mask[1, :, 3 + n].any()


def test_per_view_order_and_masks():
    layout = PROFILES["wuji_three"].layout
    layer = PerViewHeads(8, layout)
    x = torch.randn(1, 32, layout.dim)
    active = torch.ones(1, 32, 3, dtype=torch.bool)
    active[:, :, 1] = False
    result = layer.encode(x, active)
    assert not result[:, 1::3].any()
    torch.testing.assert_close(result[:, 2::3], layer.encoders[2](x[:, :, 14336:]))
    independent = x.clone()
    independent[:, :, :7168] += 4
    assert not torch.equal(result[:, ::3], layer.encode(independent, active)[:, ::3])
    assert torch.equal(result[:, 2::3], layer.encode(independent, active)[:, 2::3])
    assert wrist_validity(
        np.array([[1, 1], [1, 1], [1, 0]], bool), np.array([[0, 3], [1, 3], [2, 4]])
    ).tolist() == [[True, False], [True, False]]


def test_dex_and_native_tail():
    labels = np.random.default_rng(1).normal(size=(5, 3, 7, 1024)).astype(np.float32)
    valid = np.ones((5, 3), bool)
    dex, mask = targets(labels, valid, 3, dex_tail=True)
    assert mask[..., 0].sum() == 96 and mask[..., 1].sum() == 6
    assert dex[2].equal(dex[-1]) and dex[-1].equal(dex[1])
    tail, mask = targets(labels, valid, 5)
    assert not mask.any() and not tail.any()
    labels[1, 1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        targets(labels, valid, 1)
    valid[1, 1] = False
    assert torch.isfinite(targets(labels, valid, 1)[0]).all()
    with pytest.raises(ValueError):
        targets(labels, valid, 1, dex_tail=True)


def test_profiles_and_schedule():
    for name, spec in PROFILES.items():
        assert spec.layout.dim == len(spec.cameras) * 7168
        assert lr_at(spec.warmup, spec) == pytest.approx(1e-4)
        assert lr_at(spec.schedule or spec.steps, spec) == pytest.approx(1e-6)
        assert spec.mutual == name.endswith("_mutual")
    d = PROFILES["wuji_three"]
    assert lr_at(1, d) == pytest.approx(1e-5)
    assert d.steps == 5000 and d.schedule == 20000 and d.warmup == 1000
    assert engine_config(d, 4, 16)["gradient_accumulation_steps"] == 2
    with pytest.raises(ValueError):
        engine_config(d, 4, 15)


def test_wuji_absolute_and_quantiles(tmp_path):
    raw = np.random.default_rng(1).uniform(-1, 1, size=(40, 58)).astype("float32")
    for k in ("state", "action"):
        np.save(tmp_path / (k + ".npy"), raw)
    stats = fit_actions([tmp_path])
    v = normalize(raw, stats, "action")
    assert v.shape == (40, 80)
    np.testing.assert_allclose(decode(v, stats), raw, atol=3e-7)
    assert not v[:, [i for i in range(80) if i not in SLOTS]].any()
    with pytest.raises(ValueError):
        normalize(raw[:, :54], stats, "action")


def test_native_cache_and_stats(tmp_path):
    spec = PROFILES["wuji_three"]
    row = dict(
        input_latents=torch.randn(48, 3, 24, 20),
        context=torch.randn(3, 4096),
        actions=torch.rand(32, 80),
        action_is_pad=torch.zeros(32, 80, dtype=torch.bool),
        proprio=torch.rand(80),
        proprio_mask=torch.ones(1, 80, dtype=torch.bool),
        video_is_pad=torch.zeros(2, dtype=torch.bool),
    )
    prepared = from_prepared(
        {**{k: v[None] for k, v in row.items()}, "seq_lens": torch.tensor([3])}
    )
    save_episode(
        tmp_path / "ep.safetensors",
        [row, prepared],
        [0, 1],
        profile="wuji_three",
        episode_sha256="f" * 64,
    )
    valid = np.ones((33, 3), bool)
    valid[2:, 1] = False
    labels = np.random.default_rng(9).normal(size=(33, 3, 7, 1024)).astype(np.float32)
    labels[2:, 1] = 100000
    labels[:, 2] += 1.5
    write_labels(
        tmp_path / "teacher.npz",
        labels,
        valid,
        spec.cameras,
        teacher={"tier": "14B", "step": 50000, "sha256": "b" * 64},
        episode_sha256="f" * 64,
    )
    path = tmp_path / "manifest.json"
    doc = {
        "episodes": [
            {"split": "train", "file": "ep.safetensors", "labels": "teacher.npz"},
            {"split": "val", "file": "absent.safetensors", "labels": "missing.npz"},
        ]
    }
    path.write_text(json.dumps(doc))
    data = Dataset(path, "wuji_three")
    base = Dataset(path, "wuji_three", baseline=True)
    assert len(data) == 2
    stats = data.stats()
    assert stats["transitions"] == [33, 2, 33] and stats["mode"] == "per_camera"
    validate(stats, data.signature, spec.layout)
    with pytest.raises(ValueError):
        validate(stats, "bad", spec.layout)
    assert abs(stats["mean"][1]) < 0.05
    assert "la_valid" not in base[0]
    for k, v in base[1].items():
        assert torch.equal(v, data[1][k])
    batch = training_inputs(collate_cached([data[0], data[1]], 8), "cpu", "video_la_action")
    assert batch["la_valid"].shape == (2, 32, 3, 2)
    assert batch["context_mask"].sum() == 6
    assert not batch["la_targets"][0, 2:, 7168:14336].any()
    assert torch.equal(batch["first_frame_latents"], batch["input_latents"][:, :, :1])
    doc["episodes"][0]["camera_availability_sha256"] = "bad"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="availability"):
        Dataset(path, "wuji_three")


def test_chunks_match_adamw():
    x = torch.randn(17)
    p = torch.nn.Parameter(x.clone())
    q = torch.nn.Parameter(x.clone())
    ref = torch.optim.AdamW([p], foreach=False)
    opt = ChunkedAdamW([q], foreach=False)
    opt.chunk_elements = 5
    for _ in range(3):
        p.grad = q.grad = torch.randn_like(x)
        ref.step()
        opt.step()
        torch.testing.assert_close(p, q, atol=0, rtol=0)


def test_pi05_labels_and_stats(tmp_path, monkeypatch):
    rng = np.random.default_rng(8)
    for key in ("state", "actions"):
        np.save(tmp_path / (key + ".npy"), rng.normal(size=(51, 14)).astype("float32"))
    for i, c in enumerate(CAMERAS):
        np.save(tmp_path / (c + ".npy"), rng.integers(0, 256, (51, 12, 18, 3), dtype=np.uint8))
    m = tmp_path / "manifest.json"
    m.write_text(
        json.dumps(
            dict(
                prompt="synthetic",
                episodes=[dict(path=".", split="train"), dict(path="held_out", split="val")],
            )
        )
    )
    weights = tmp_path / "t"
    tiny_teacher(weights, 2, monkeypatch)
    out = tmp_path / "prepared"
    prepare(m, out, weights, batch=8)
    data = PiDataset(m, read_stats(out / "norm_stats.json"), None, out / "labels")
    assert len(data) == 2
    state = np.load(tmp_path / "state.npy")[0]
    actions = np.load(tmp_path / "actions.npy")[:50]
    relative = relative_actions(state, actions)
    np.testing.assert_array_equal(relative[:, [6, 13]], actions[:, [6, 13]])
    stats = read_stats(out / "norm_stats.json")
    lo, scale = stats["actions"]
    x = np.pad((relative - lo) / scale * 2 - 1, ((0, 0), (0, 18)))
    np.testing.assert_allclose(decode_actions(x, state, stats), actions, atol=1e-6)
    if __import__("importlib").util.find_spec("openpi_client"):
        data.tokenizer = SimpleNamespace(
            tokenize=lambda s, st: (np.arange(200), np.ones(200, bool))
        )
        obs, acts, la = data[1]
        assert acts.shape == (50, 32)
        assert obs["state"].shape == (32,) and obs["image"][CAMERAS[0]].shape == (224, 224, 3)
        assert la["valid"]["action"].sum() == 50 and la["valid"][CAMERAS[0]].sum() == 49
    with (out / "labels" / "0" / (CAMERAS[0] + ".npy")).open("ab") as f:
        f.write(b"!")
    with pytest.raises(ValueError, match="Stale"):
        PiDataset(m, stats, None, out / "labels")


def test_export_wuji_observation(tmp_path, monkeypatch):
    from omegaconf import OmegaConf
    from wuji_openlam import wuji_offline
    from wuji_openlam.sft import export_inputs

    from openlam.export import digest

    stats = {}
    for name in ("state", "action"):
        stats[name + "_min"] = -np.ones(58, dtype=np.float32)
        stats[name + "_max"] = np.ones(58, dtype=np.float32)
    np.savez(tmp_path / "normalization.npz", **stats)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "formatted_prompt": "Hang the cup.",
                "normalization_sha256": digest(tmp_path / "normalization.npz"),
            }
        )
    )
    cfg = OmegaConf.create({"profile": "wuji_three", "training": {"optimizer_updates": 5000}})
    export_inputs(manifest, tmp_path, cfg)
    info, scales = wuji_offline.policy_files(tmp_path)
    assert info["teacher"] == "none" and info["step"] == 5000
    np.save(tmp_path / "rgb.npy", np.zeros((1, 3, 10, 10, 3), np.uint8))
    np.save(tmp_path / "available.npy", np.array([[True, False, True]]))
    np.save(tmp_path / "state.npy", np.zeros((1, 58), np.float32))
    monkeypatch.setattr(
        wuji_offline, "canvas", lambda images, visible, views: np.zeros((384, 320, 3), np.uint8)
    )
    row = wuji_offline.observation(tmp_path, 0, scales)
    assert row["cameras"].tolist() == [True, False, True]
    assert row["active"].sum() == 58 and tuple(row["proprio"].shape) == (80,)
    (tmp_path / "normalization_stats.json").write_text("{}")
    with pytest.raises(ValueError, match="Statistics"):
        wuji_offline.policy_files(tmp_path)
