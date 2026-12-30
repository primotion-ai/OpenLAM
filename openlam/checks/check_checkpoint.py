"""Offline export and downstream use of locally trained OpenLAM checkpoints."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from openlam.checkpoint import digest
from openlam.export import export_lam
from openlam.inference import build, load_model
from openlam.models.config import TIERS


@pytest.fixture
def local_run(tmp_path, monkeypatch):
    monkeypatch.setitem(TIERS, "tiny", (64, 1, 1))
    model = build("tiny")
    src = tmp_path / "local"
    src.mkdir()
    dcp.save({"model": model.state_dict()}, checkpoint_id=src / "shards")
    contract = dict(tier="tiny", model=asdict(model.config.model),
                    parameters=sum(p.numel() for p in model.parameters()))
    (src / "metadata.json").write_text(json.dumps(dict(total_step=37, contract=contract)))
    records = [dict(path=p.relative_to(src).as_posix(), bytes=p.stat().st_size, sha256=digest(p))
               for p in sorted(src.rglob("*")) if p.is_file()]
    (src / "files.json").write_text(json.dumps(records))
    (src / "_SUCCESS").touch()
    return src


@pytest.mark.parametrize("encoder_only", [True, False])
def test_local_export(local_run, tmp_path, encoder_only):
    out = tmp_path / "export"
    export_lam(local_run, out, digest(local_run / "files.json"), encoder_only)
    model = load_model(out, encoder_only=encoder_only, check=True)
    assert model.config.model.width == 64
    assert json.loads((out / "config.json").read_text())["step"] == 37


@pytest.mark.parametrize("problem", ["same_size", "omitted", "wrong_manifest"])
def test_invalid_source_never_published(local_run, tmp_path, problem):
    shard = next((local_run / "shards").glob("*.distcp"))
    manifest = local_run / "files.json"
    if problem == "same_size":
        with shard.open("r+b") as stream:
            value = stream.read(1)[0]
            stream.seek(0)
            stream.write(bytes([value ^ 1]))
    elif problem == "omitted":
        rows = json.loads(manifest.read_text())
        manifest.write_text(json.dumps([r for r in rows if local_run / r["path"] != shard]))
    expected = "0" * 64 if problem == "wrong_manifest" else digest(manifest)
    out = tmp_path / "export"
    with pytest.raises(ValueError):
        export_lam(local_run, out, expected)
    assert not out.exists() and not (tmp_path / "export.incomplete").exists()


@pytest.fixture
def dex_teacher(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "dexhand-openlam/dexjocox/train/code/dexjocox/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import clean_teacher
    return clean_teacher


def test_dexjocox_local_teacher(local_run, tmp_path, dex_teacher):

    with torch.device("meta"):
        for tier in TIERS:
            expected = build(tier).state_dict()
            for name, tensor in dex_teacher.Encoder(tier).state_dict().items():
                assert tensor.shape == expected[name].shape
    teacher = dex_teacher.teacher_info(local_run)
    assert teacher == dict(tier="tiny", step=37, sha256=digest(local_run / "files.json"))
    dex_teacher.export(local_run, tmp_path, teacher)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(teacher=teacher)))
    encoder = dex_teacher.load_encoder(tmp_path, "cpu")
    assert encoder.backbone.to_mean.in_features == 64
    assert encoder(torch.rand(1, 2, 3, 224, 224)).shape == (1, 7, 1024)
    manifest.write_text(json.dumps(dict(teacher=dict(teacher, step=38))))
    with pytest.raises(ValueError, match="different teachers"):
        dex_teacher.load_encoder(tmp_path, "cpu")


@pytest.mark.parametrize("encoder_only", [True, False])
def test_dexjocox_safetensors_parity(local_run, tmp_path, dex_teacher, encoder_only):
    weights = tmp_path / "weights"
    teacher = dex_teacher.teacher_info(local_run)
    export_lam(local_run, weights, teacher["sha256"], encoder_only)
    assert dex_teacher.teacher_info(weights) == teacher
    pair = torch.rand(1, 2, 3, 224, 224)
    outputs = []
    for src in (local_run, weights):
        out = tmp_path / (src.name + "_cache")
        out.mkdir()
        (out / "manifest.json").write_text(json.dumps(dict(teacher=teacher)))
        dex_teacher.export(src, out, teacher)
        encoder = dex_teacher.load_encoder(out, "cpu")
        outputs.append(encoder(pair))
    torch.testing.assert_close(*outputs, rtol=0, atol=0)
    # A cache from the same source can be reused across formats.
    path = out / "encoder_bf16.pt"
    before = path.stat().st_mtime_ns
    dex_teacher.export(local_run, out, teacher)
    assert path.stat().st_mtime_ns == before


def test_dexjocox_invalid_export(local_run, tmp_path, dex_teacher):
    weights = tmp_path / "weights"
    teacher = dex_teacher.teacher_info(local_run)
    export_lam(local_run, weights, teacher["sha256"], encoder_only=True)
    with pytest.raises(ValueError, match="selected teacher"):
        dex_teacher.export(weights, tmp_path, dict(teacher, step=38))
    shard = next(weights.glob("*.safetensors"))
    shard.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        dex_teacher.export(weights, tmp_path, teacher)
    assert not (tmp_path / "encoder_bf16.pt").exists()
    config = weights / "config.json"
    config.write_text(json.dumps(dict(json.loads(config.read_text()), step=38)))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        dex_teacher.teacher_info(weights)
