"""CPU tests for reporting decisions and policy targets."""

import json
from pathlib import Path

import pytest
import torch
from vla_openlam.evaluate import predict
from wam_openlam.latent_action.layout import ViewLayout
from wam_openlam.latent_action.objective import LatentObjective
from wam_openlam.train import train_step

from openlam.evaluation.trials import summarize


def trial(benchmark="LIBERO", episode=0, success=True, **extra):
    return json.dumps(
        dict(
            benchmark=benchmark, task="lift", episode=episode, success=success, **extra
        )
    )


@pytest.mark.parametrize(
    "lines",
    [
        [],
        [trial(), trial()],
        [trial("LIBERO-OOD")],
        [trial(success="false")],
        [trial(episode=True)],
        [trial(extra="run2")],
    ],
)
def test_invalid_log(lines):
    with pytest.raises(ValueError):
        summarize(lines, "LIBERO")


def test_yam_legacy_task_name():
    def plug(task, episode):
        return json.dumps(dict(benchmark="YAM", task=task, episode=episode, success=True))

    rows = [plug("socket", 0), plug("plug_insertion", 1)]
    tasks = summarize(rows, "YAM")["tasks"]
    assert [(t["task"], t["attempts"]) for t in tasks] == [("socket", 2)]
    with pytest.raises(ValueError, match="Duplicate episode"):
        summarize([*rows, plug("socket", 1)], "YAM")


def test_dexhand_tasks():
    rows = [
        trial("DexJoCo-X", hand="A"),
        trial("DexJoCo-X", 1, False, hand="A"),
        trial("DexJoCo-X", hand="B"),
    ]
    tasks = summarize(rows, "DexJoCo-X")["tasks"]
    assert [t["success_rate"] for t in tasks] == [0.5, 1.0]


def test_track_weighting():
    rows = [trial("VLABench", track=str(i), success=i == 0) for i in range(5)]
    rows.append(trial("VLABench", 1, track="0"))
    assert summarize(rows, "VLABench")["mean_track_success"] == 0.2
    with pytest.raises(ValueError):
        summarize(rows[1:5], "VLABench")


def test_vlabench_task_weighting(monkeypatch):
    tools = Path(__file__).resolve().parents[2] / "wam-openlam/eval/tools"
    monkeypatch.syspath_prepend(str(tools))
    from cases import cases
    from collect import score

    rows = cases("vlabench")
    logs = []
    for row in rows:
        success = row["task"] == "select_painting"
        row.update(success=str(int(success)), implicit_replay="")
        logs.append(json.dumps(dict(benchmark="VLABench", track=row["track"], task=row["task"],
                                    episode=int(row["episode"]), success=success)))
    # One of ten tasks succeeds in each track, even in the unbalanced second track.
    result = summarize(logs, "VLABench")
    assert set(result["track_rates"].values()) == {0.1}
    assert score("vlabench", rows)["percent"] == 100 * result["mean_track_success"] == 10
    rows[0].update(success="", implicit_replay="0")
    assert score("vlabench", rows)["percent"] == 10
    assert score("vlabench", rows, replay=True)["percent"] == 9.96


def test_camera_order_and_scaling():
    views = ViewLayout()
    assert views.dim == 21504 and views.indices_in(views.cameras[::-1]) == (2, 1, 0)
    objective = LatentObjective("velocity", (1, 2, 3), (2, 2, 2))
    result = objective.standardize(torch.tensor([[[1.0, 3.0, 2.0, 4.0, 3.0, 5.0]]]))
    assert result.tolist() == [[[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]]]


def test_one_training_step():
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def compute_loss(self, *, la_targets, la_valid):
            loss = (self.weight - la_targets[la_valid]).square().mean()
            return {"loss": loss, "loss_la": loss.detach()}

    model = Policy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    metrics = train_step(
        model, optimizer, {}, torch.tensor([0.0, 2.0]), torch.tensor([True, False])
    )
    assert model.weight.item() == pytest.approx(0.8) and metrics["loss"].item() == 1.0


def test_yam_replanning():
    class Policy:
        def sample_actions(self, rng, observation, num_steps):
            assert num_steps == 10
            return torch.arange(50).reshape(1, 50, 1)

    assert predict(Policy(), None, None).flatten().tolist() == list(range(40))
