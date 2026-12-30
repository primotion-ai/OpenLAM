"""CPU contract tests without external datasets, network access or production weights."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import openlam
from openlam.data.mixture import Recording, read_pool, schedule, subset
from openlam.export import groups, write_shards
from openlam.inference import assign_weights, build, encode_views, verify
from openlam.evaluation.larybench.features import TASKS, encode, pair_tensor
from openlam.models.config import TIERS, ExperimentConfig, ModelConfig
from openlam.models.v5 import V5LAM
from openlam.pretrain import learning_rate, objective

ROOT = Path(openlam.__file__).resolve().parent


def test_models_and_learning_rate():
    expected = {"1B": 1001425912, "3B": 2931761912, "7B": 7179354872, "14B": 13997677688}
    with torch.device("meta"):
        for name, count in expected.items():
            assert sum(t.numel() for t in build(name).parameters()) == count
    assert [learning_rate(i) for i in (1, 125, 2000, 2001, 50000)] == pytest.approx(
        [8e-8, 1e-5, 1e-5, 5e-6, 5e-6])


def test_pair_objective_and_lary():
    torch.manual_seed(41)
    model = V5LAM(ExperimentConfig(ModelConfig(32, 4, 1, latent_dim=8)))
    frames = torch.randint(0, 256, (1, 2, 224, 224, 3), dtype=torch.uint8)
    pair = pair_tensor(frames)
    loss, mse, kl = objective(model(pair))
    assert torch.allclose(loss, mse + 0.0002 * kl)
    loss.backward()
    assert model.backbone.to_mean.weight.grad.abs().sum() > 0
    model.eval()
    assert torch.equal(encode_views(model, pair[:, None])[:, 0], encode(model, frames, "mean"))
    assert model(pair)["prediction"].shape == pair[:, 1].shape
    assert encode(model, frames[:, :1].expand(-1, 9, -1, -1, -1), "mean").shape == (1, 8, 7, 8)
    with pytest.raises(ValueError):
        encode(model, frames, "rp1024")
    assert len(TASKS) == 6


def test_mix_and_strata():
    for file, total in [("10k", 14400000), ("50k", 72000000)]:
        counts = json.loads((ROOT / "data" / f"{file}.json").read_bytes())
        assert len(counts) == 12 and sum(counts.values()) == total
    rows = [Recording(s, c, f"{s}-{i}", i + 1, Path("dummy"), 2)
            for s in ("A", "B") for i in range(8) for c in ("left", "right")]
    mixes = {"A": 20, "B": 12}
    previous = set()
    full = schedule(rows, mixes, 32)
    for fraction in (25, 50, 75, 100):
        ids = subset(rows, fraction)
        assert previous <= ids
        previous = ids
        draws = schedule(rows, mixes, 32, fraction)
        assert sum(rows[i//2].source == "A" for i in draws) == 20
        for i, j in zip(draws, full, strict=True):
            assert rows[i//2].group in ids
            assert (rows[i//2].source, rows[i//2].camera) == (rows[j//2].source, rows[j//2].camera)
    with pytest.raises(ValueError):
        schedule(rows, {"A": 1}, 32)


def test_split_isolation(tmp_path):
    np.save(tmp_path / "pair.npy", np.zeros((1, 2, 224, 224, 3), dtype=np.uint8))
    row = dict(source="A", group="a", camera="front", seconds=8, path="pair.npy", split="train")
    path = tmp_path / "pool.json"
    path.write_text(json.dumps([row, dict(row, split="test")]))
    with pytest.raises(ValueError, match="Cross-source"):
        read_pool(path)


def test_roundtrip(tmp_path):
    model = torch.nn.Linear(16, 32)
    state = model.state_dict()
    out = tmp_path / "weights"
    write_shards(out, {}, groups({k: t.numel()*4 for k, t in state.items()}),
                 lambda names: {k: state[k] for k in names})
    verify(out)
    with torch.device("meta"):
        target = torch.nn.Linear(16, 32)
    assign_weights(target, out)
    assert all(torch.equal(v, state[k]) for k, v in target.state_dict().items())
    (out / "config.json").write_text("{}")
    with pytest.raises(ValueError):
        verify(out)


def test_inference_cli(tmp_path, monkeypatch):
    from openlam.inference import main

    monkeypatch.setitem(TIERS, "tiny", (64, 1, 1))
    model = build("tiny")
    state = model.state_dict()
    config = dict(architecture="OpenLAM", tier="tiny", model=vars(model.config.model))
    prefixes = ("backbone.encoder.", "backbone.to_mean.", "backbone.to_logvar.", "backbone.action_latent")
    for component in ("full", "encoder"):
        keys = [k for k in state if component == "full" or k.startswith(prefixes)]
        write_shards(tmp_path / component, dict(config, component=component), [keys],
                     lambda names: {k: state[k].contiguous() for k in names})

    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (32, 32), "red").save("before.png")
    Image.new("RGB", (32, 32), "blue").save("after.png")
    frames = ["before.png", "after.png"]
    options = ["--device", "cpu", "--verify"]
    main(["full", *frames, "original", *options])
    assert Path("original/reconstruction.png").is_file()
    expected = np.load("original/actions.npy")
    assert expected.shape == (1, 7, 1024)
    for name in ("encoder", "full"):
        out = Path(f"actions-{name}")
        main([name, *frames, str(out), "--encoder-only", *options])
        np.testing.assert_allclose(np.load(out / "actions.npy"), expected)
        assert not (out / "reconstruction.png").exists()


def test_qpeak_donors_and_prefix():
    from openlam.data.qpeak import DONORS, RANGES, STOP, original_draw
    assert sum(n for _, n in RANGES) == 7210
    for (start, n), donor in zip(RANGES, DONORS, strict=True):
        assert original_draw(start, 0) == donor >= STOP
        assert original_draw(start + n - 1, 0) == donor + n - 1
    assert original_draw(0, 0) == 0
    rows = [Recording(s, "a", s, 1, Path("dummy"), 8) for s in "AB"]
    order = schedule(rows, {"A": 8, "B": 8}, 16, prefix={"A": 6, "B": 2})
    assert sum(order[:8] < 8) == 6 and len(set(order)) == 16


def test_timestamp_pairing():
    from openlam.data.prepare import pair_times
    t = [0., .12, .41, .51, .80, 1.75]
    assert pair_times(t).tolist() == [[0, 2], [1, 3], [2, 4]]
    with pytest.raises(ValueError):
        pair_times([0, .4, .39])
    with pytest.raises(ValueError):
        pair_times([0, 1])


def test_pairwise_psnr_and_evaluation_imports():
    from openlam.evaluation.reconstruction import per_pair
    from openlam.evaluation.larybench.evaluate import main as lary_main

    assert callable(lary_main)
    x = torch.stack((torch.zeros(3, 2, 2), torch.ones(3, 2, 2)))
    errors, psnr = per_pair(x, torch.zeros_like(x))
    assert errors.tolist() == [0.0, 1.0]
    assert psnr.mean().item() == pytest.approx(60.0)
    with pytest.raises(ValueError):
        per_pair(x, x[:, 0])


def test_larybench_package_data():
    from importlib.resources import files

    root = files("openlam.evaluation.larybench")
    assert len(json.loads(root.joinpath("protocol.json").read_bytes())["tasks"]) == 6
    for task in ("agibotbeta", "robocoin"):
        assert root.joinpath("stats", f"{task}.json").is_file()
