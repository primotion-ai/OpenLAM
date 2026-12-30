"""Small real sharded exports, no downloaded data or trained checkpoint."""

import dataclasses

from openlam.export import write_shards
from openlam.inference import build
from openlam.models.config import TIERS


def tiny_teacher(path, step, monkeypatch):
    monkeypatch.setitem(TIERS, "smoke", (64, 1, 1))
    model = build("smoke")
    state = model.state_dict()
    names = sorted(state)
    parts = [names[::2], names[1::2]]
    cfg = dict(
        architecture="OpenLAM",
        tier="smoke",
        step=step,
        component="full",
        model=dataclasses.asdict(model.config.model),
    )
    write_shards(path, cfg, parts, lambda keys: {k: state[k].contiguous() for k in keys})
