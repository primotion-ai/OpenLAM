"""Exercise the hand launchers without a simulator, model weights or a GPU."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "dexhand-openlam" / "dexjocox" / "eval"
SHARED = ROOT / "wam-openlam" / "eval"


def preview(cwd, *args):
    return subprocess.check_output(
        [sys.executable, *args], cwd=cwd, text=True, timeout=30, stderr=subprocess.STDOUT
    )


def test_dexjocox_grid(tmp_path):
    direct = preview(tmp_path, EVAL / "run.py", "plan")
    shared = preview(tmp_path, SHARED / "tools/run.py", "dexjocox", "plan")
    expected = json.loads((SHARED / "tasks/grids.json").read_text())["dexjocox"]
    assert json.loads(direct) == json.loads(shared)
    assert len(json.loads(direct)) == expected


def test_dexjocox_launch_paths(tmp_path):
    server = preview(tmp_path, EVAL / "run.py", "serve", "--ckpt-name", "preview.safetensors")
    client = preview(tmp_path, EVAL / "run.py", "client", "--job", "0")
    assert str(EVAL / "weights/preview.safetensors") in server
    assert (EVAL / "weights/config.yaml").is_file()
    for command, name in [(server, "server.py"), (client, "episode.py")]:
        script = EVAL / "scripts" / name
        assert script.is_file() and str(script) in command
