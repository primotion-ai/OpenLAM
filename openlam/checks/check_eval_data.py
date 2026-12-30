"""Offline checks for the data acquisition tools. No public datasets are downloaded."""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from openlam.data import rgb72k
from openlam.evaluation.larybench import download


def test_dataset_manifests():
    archives = download.checksums(download.HERE / "archives.sha256")
    hashes = download.checksums(download.HERE / "metadata.sha256")
    assert len(archives) == 915
    assert all(path.endswith(".tar.gz") for path in archives)
    assert set(hashes) == {
        f"{task}_metadata_{split}.csv"
        for task, config in download.TASKS.items() for split in config["splits"]
    }
    rgb = download.checksums(Path(rgb72k.__file__).with_name("rgb72k.sha256"))
    assert list(rgb) == [f"{n:05d}.f32" for n in range(0, 72000, 500)]


def test_calvin_download_and_offline_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "HERE", tmp_path)
    filename = "regression/calvin/train_stride5/part.tar.gz"
    digest = hashlib.sha256(b"fixture").hexdigest()
    (tmp_path / "archives.sha256").write_text(f"{digest}  {filename}\n")
    csvs = ["calvin_metadata_train.csv", "calvin_metadata_val.csv"]
    for name in csvs:
        (tmp_path / name).write_bytes(b"fixture")
    (tmp_path / "metadata.sha256").write_text("".join(f"{digest}  {name}\n" for name in csvs))

    def fetch(*, repo_id, repo_type, revision, filename, local_dir):
        assert repo_type == "dataset" and revision == download.REVISION
        assert repo_id == "meituan-longcat/LARYBench"
        path = local_dir / filename
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fixture")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fetch))
    args = ["download", "--task", "calvin", "--out", str(tmp_path), "--metadata", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args + ["--download"])
    download.main()
    monkeypatch.setattr(sys, "argv", args + ["--verify"])
    download.main()
    (tmp_path / filename).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        download.main()


def test_incomplete_rgb_cache(tmp_path):
    with pytest.raises(ValueError, match="144"):
        rgb72k.verify_cache(tmp_path)
