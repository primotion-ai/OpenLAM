import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from wuji_openlam.check_weights import compare
from wuji_openlam.dataset import save_episode
from wuji_openlam.label_wuji import run
from wuji_openlam.profiles import PROFILES

from openlam.checks.robot_helpers import tiny_teacher
from openlam.export import digest


def test_layout(tmp_path):
    m = torch.nn.Linear(4, 2)
    path = tmp_path / "tiny.safetensors"
    save_file(m.state_dict(), str(path))
    assert compare(m, path)["tensors"] == 2
    assert not compare(m, path)["payload_checked"]
    with pytest.raises(ValueError, match="wrong shape"):
        compare(torch.nn.Linear(5, 2), path)


def test_wuji_labels(tmp_path, monkeypatch):
    weights = tmp_path / "teacher"
    tiny_teacher(weights, 3, monkeypatch)
    source = tmp_path / "raw.json"
    captions = {
        "cameras": list(PROFILES["wuji_three"].cameras),
        "episodes": [{"split": "train", "path": "ep"}],
    }
    source.write_text(json.dumps(captions))
    directory = tmp_path / "ep"
    directory.mkdir()
    rgb = directory / "rgb.npy"
    mask = directory / "available.npy"
    ids = directory / "frame_index.npy"
    np.save(rgb, np.zeros((4, 3, 16, 16, 3), dtype=np.uint8))
    avail = np.ones((4, 3), dtype=bool)
    avail[1, 1] = False
    np.save(mask, avail)
    index = np.tile(np.arange(4)[:, None], (1, 3))
    index[1, 2] = 0
    np.save(ids, index)
    sample = dict(
        input_latents=torch.randn(48, 3, 24, 20),
        actions=torch.randn(32, 80),
        context=torch.randn(1, 4096),
        proprio=torch.randn(80),
        proprio_mask=torch.ones(1, 80, dtype=torch.bool),
        video_is_pad=torch.zeros(2, dtype=torch.bool),
        action_is_pad=torch.zeros(32, 80, dtype=torch.bool),
    )
    save_episode(
        tmp_path / "ep.safetensors", [sample], [0], profile="wuji_three", episode_sha256=digest(rgb)
    )
    cache = tmp_path / "cache.json"
    cache.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "file": "ep.safetensors",
                        "split": "train",
                        "labels": "labels/0.npz",
                        "camera_availability_sha256": digest(mask),
                        "source_index_sha256": digest(ids),
                    }
                ]
            }
        )
    )
    opt = SimpleNamespace(
        weights=weights,
        manifest=source,
        cache=cache,
        batch_size=2,
        device="cpu",
        profile="wuji_three",
    )
    assert run(opt) == 1
    with np.load(tmp_path / "labels/0.npz", allow_pickle=False) as f:
        assert f["valid"].tolist() == [
            [True, False, False],
            [True, False, True],
            [True, True, True],
        ]
        assert (f["labels"][~f["valid"]] == 0).all()
    assert run(opt) == 1
    np.save(ids, index + 1)
    with pytest.raises(ValueError, match="differs"):
        run(opt)
