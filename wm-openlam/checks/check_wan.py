"""CPU tests for the Wan data recipe, controls and inference imports."""
import json
from importlib.resources import files

import numpy as np
import pytest
import torch

from wan_openlam.metrics import ssim
from wan_openlam.sft.updates import mask_condition
from wan_openlam.sft.model import Commands
from wan_openlam.sft.plan import Plan


def test_wan_contract(tmp_path):
    cfg = json.loads(files("wan_openlam").joinpath("recipe.json").read_bytes())
    assert len(cfg["mix"]) == 7 and sum(cfg["mix"].values()) == 100
    path = tmp_path / "clips.jsonl"
    path.write_text("".join(json.dumps(dict(source=s, split="train", length=17)) + "\n"
                            for s in cfg["mix"]))
    plan = Plan(path, cfg)
    assert plan.draw(20, 3)[0] == plan.draw(20, 3)[0]
    for latent in (True, False):
        for native in (True, False):
            for drop in (True, False):
                assert mask_condition(dict(latent_condition=latent), native, drop) == (
                    drop or (not native and not latent))
    assert Commands(8)("rt1", torch.ones(1, 16, 7)).shape == (1, 16, 7, 8)
    rgb = torch.rand(3, 3, 20, 20)
    torch.testing.assert_close(ssim(rgb, rgb), torch.ones(3))


def test_inference_paths():
    from wan_openlam.evaluation.rollout import main
    from openlam.worldmodel.metrics import generate
    from openlam.worldmodel.sft.runtime import encode, network
    from openlam.worldmodel.wan.backbone import load_vae

    assert all(callable(fn) for fn in (main, generate, encode, network, load_vae))
    assert files("wan_openlam.native").joinpath("LICENSE.txt").is_file()


def test_rollout_clip_preserves_oxe_precision(tmp_path):
    from wan_openlam.evaluation.rollout import clip

    path = tmp_path / "rgb.npy"
    rgb = np.empty((17, 256, 256, 3), dtype="<f4")
    rgb[:] = [0, 0.1234567, 1]
    np.save(path, rgb)
    decoded = clip(path)
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(decoded, rgb)

    pixels = np.empty(rgb.shape, dtype=np.uint8)
    pixels[:] = [0, 127, 255]
    np.save(path, pixels)
    decoded = clip(path)
    assert decoded.dtype == np.float32
    np.testing.assert_array_equal(decoded, pixels.astype(np.float32) / 255)


@pytest.mark.parametrize("bad", [-0.01, 1.01, 255, np.nan, np.inf, -np.inf])
def test_rollout_clip_rejects_invalid_float_rgb(tmp_path, bad):
    from wan_openlam.evaluation.rollout import clip

    path = tmp_path / "invalid.npy"
    rgb = np.zeros((17, 256, 256, 3), dtype="<f4")
    rgb[-1, -1, -1, -1] = bad
    np.save(path, rgb)
    with pytest.raises(ValueError, match="finite float32"):
        clip(path)


def test_rollout_clip_rejects_invalid_formats(tmp_path):
    from wan_openlam.evaluation.rollout import clip

    path = tmp_path / "clip.npy"
    for dtype in (np.float16, np.float64, np.uint16, ">f4"):
        np.save(path, np.zeros((17, 256, 256, 3), dtype=dtype))
        with pytest.raises(ValueError, match="uint8 or little-endian float32"):
            clip(path)
    np.save(path, np.zeros((17, 3, 256, 256), dtype="<f4"))
    with pytest.raises(ValueError, match="RGB shape"):
        clip(path)
    np.savez(tmp_path / "clip.npz", rgb=np.zeros(1))
    with pytest.raises(ValueError, match="single RGB array"):
        clip(tmp_path / "clip.npz")


def test_atomic_save_and_cleanup(tmp_path, monkeypatch):
    from wan_openlam.sft.updates import atomic_save, restore

    target = tmp_path / "step_00000500.pt"
    atomic_save(target, {"step": 500})
    assert restore(target)["step"] == 500

    def fail(*args):
        raise OSError("interrupted write")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        atomic_save(target, {"step": 501})
    assert restore(target)["step"] == 500
    assert list(tmp_path.iterdir()) == [target]


def test_native_head_tracking_and_rollout_guard(tmp_path, monkeypatch, capsys):
    from wan_openlam.evaluation import rollout
    from wan_openlam.sft.updates import trained_heads

    commands = Commands(8)
    opt = torch.optim.AdamW(commands.parameters())
    commands("rt1", torch.ones(1, 16, 7)).sum().backward()
    opt.step()
    assert trained_heads(commands, opt) == ["rt1"]
    monkeypatch.setattr("sys.argv", ["rollout", "--wan", ".", "--weights", str(tmp_path),
                                   "--target", "unused", "--out", "unused", "--head", "abot",
                                   "--commands", "unused"])
    for config in ({"native_heads": ["rt1"]}, {}):
        (tmp_path / "config.json").write_text(json.dumps(config))
        with pytest.raises(SystemExit):
            rollout.main()
        assert "no trained abot" in capsys.readouterr().err


@pytest.mark.parametrize("heads", [None, [], ["rt1"], ["abot", "rt1"]])
def test_wan_export_preserves_available_heads(heads, tmp_path, monkeypatch):
    from openlam.export import digest, main

    src, out = tmp_path / "joint.pt", tmp_path / "export"
    recipe = json.loads(files("wan_openlam").joinpath("recipe.json").read_bytes())
    recipe["latent_condition"] = True
    checkpoint = dict(step=37, contract=dict(config=recipe), model={"weight": torch.ones(1)})
    if heads is not None:
        checkpoint.update(native_heads=heads, teacher="OpenLAM-1B")
    torch.save(checkpoint, src)
    monkeypatch.setattr("sys.argv", ["export", "wan", str(src), str(out), "--sha256", digest(src)])
    main()
    config = json.loads((out / "config.json").read_text())
    assert config["native_heads"] == (["nuscenes", "rt1"] if heads is None else heads)
    assert config["teacher"] == ("OpenLAM-14B" if heads is None else "OpenLAM-1B")
