"""Offline LIBERO-Pro checkpoint and result consistency checks."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


EVAL = Path(__file__).resolve().parents[2] / "wam-openlam/eval"
PRO = EVAL / "benchmarks/libero_pro"


def test_pro_client_rechecks_reconnected_socket(monkeypatch):
    monkeypatch.syspath_prepend(str(EVAL / "runtime"))
    monkeypatch.syspath_prepend(str(PRO))
    from client import ProClient, WSPolicyClient

    sent = []
    identity = dict(model="baseline", weights_sha256="a" * 64)
    pong = dict(type="pong", representation="eef", libero_pro=identity)
    socket = SimpleNamespace(send=lambda body: sent.append(json.loads(body)["type"]),
                             recv=lambda timeout: json.dumps(pong), close=lambda: None)
    monkeypatch.setattr(WSPolicyClient, "_connect", lambda self: setattr(self, "_ws", socket))
    with ProClient("ws://localhost") as client:
        client.ping()
        assert client.identity == identity
        client.close()
        identity["weights_sha256"] = "b" * 64
        with pytest.raises(ValueError, match="checkpoint changed"):
            client.reset()
    assert sent == ["ping", "ping"]


def test_pro_receipt_uses_loaded_architecture_and_selected_bytes(tmp_path, monkeypatch):
    # The server imports the optional OpenWAM policy dependencies.
    for module in ("omegaconf", "ftfy", "transformers"):
        pytest.importorskip(module)
    monkeypatch.syspath_prepend(str(PRO))
    import server

    def load(directory, device, ckpt_name):
        assert directory == tmp_path and ckpt_name == selected.name
        architecture = cls()
        architecture.repr_contract = {"representation": "eef"}
        return None, architecture

    monkeypatch.setattr(server, "_native_load", load)
    monkeypatch.setattr(server, "_native_generate", lambda engine, conditions: {"actions": [0] * 32})
    (tmp_path / "checkpoint_step_99.safetensors").write_bytes(b"other")
    selected = tmp_path / "checkpoint_step_2.safetensors"
    for cls, model in [(server.DualSystemSelfAttnArchitecture, "baseline"), (server.LiberoP2Inference, "p2")]:
        selected.write_bytes(model.encode())
        path = tmp_path / f"{model}.json"
        monkeypatch.setenv("PRO_RECEIPT", str(path))
        _, architecture = server.load_policy(tmp_path, device="cpu", ckpt_name=selected.name)
        expected = dict(model=model, weights_sha256=hashlib.sha256(selected.read_bytes()).hexdigest())
        assert architecture.repr_contract["libero_pro"] == expected
        assert not path.exists()
        server.generate(SimpleNamespace(architecture=architecture), {})
        assert expected.items() <= json.loads(path.read_text()).items()


@pytest.mark.parametrize("model", ["baseline", "p2"])
def test_pro_collect_checks_every_job(tmp_path, monkeypatch, model):
    monkeypatch.syspath_prepend(str(EVAL / "tools"))
    from cases import cases
    from collect import collect, group_rows, score

    identity = dict(model=model, weights_sha256=hashlib.sha256(model.encode()).hexdigest())
    receipt = dict(policy_seed=20261223, **identity)
    path = tmp_path / "server/pro_seed.json"
    path.parent.mkdir()
    path.write_text(json.dumps(receipt))
    for job, rows in enumerate(group_rows("libero_pro", cases("libero_pro"))):
        output = tmp_path / f"job_{job:05d}/results.json"
        output.parent.mkdir()
        trials = [dict(trial=i, seed=int(row["env_seed"]), success=i % 2 == 0)
                  for i, row in enumerate(rows)]
        result = dict(**receipt, task_suite=rows[0]["suite"], task_id=int(rows[0]["task"]), trials=trials)
        output.write_text(json.dumps(result))

    collected = collect(tmp_path, "libero_pro")
    assert len(collected) == 800 and score("libero_pro", collected)["percent"] == 50
    assert all(identity.items() <= row.items() for row in collected)

    # Change just the last job. A matching seed alone must not admit it.
    other = "p2" if model == "baseline" else "baseline"
    for change in (dict(model=other), dict(weights_sha256="0" * 64), dict(weights_sha256="bad")):
        output.write_text(json.dumps({**result, **change}))
        with pytest.raises(ValueError, match="job_00079"):
            collect(tmp_path, "libero_pro")
    output.write_text(json.dumps(result))
    del receipt["weights_sha256"]
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="weights_sha256"):
        collect(tmp_path, "libero_pro")
