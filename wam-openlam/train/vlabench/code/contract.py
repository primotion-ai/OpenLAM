"""Data and teacher identities shared by extraction, training and deployment."""
import hashlib
import json
import os
from pathlib import Path

CAMERAS = ("image", "wrist_image", "second_image")
METHOD = "vlabench_per_view_p2_velocity"
SOURCE = Path(os.environ.get("OPENWAM_MAIN", Path(__file__).resolve().parents[2] / "runtime"))
WORK = Path(os.environ.get("VLABENCH_WORK", SOURCE.parent / "data/vlabench"))
DATA = Path(os.environ.get("VLABENCH_DATA", WORK / "dataset"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def teacher_identity(labels):
    """Read provenance from the published label cache without opening teacher weights."""
    contract = read_json(Path(labels) / "contract_rank_0.json")
    return dict(checkpoint=contract["checkpoint"], files_sha256=contract["checkpoint_files_sha256"])
