"""Device-free checks for the real-robot execution adapters."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
from vla_openlam.execute import sent_prefix
from wuji_openlam.execute import snapshot

from openlam.execution import Sample, Window, main, plan, run_windows


def yam_limits():
    return dict(
        driver_limits=np.tile([-1, 2], (12, 1)),
        nominal_limits=np.tile([-3, 1], (12, 1)),
    )


def test_yam_limits_and_replay(tmp_path, monkeypatch):
    raw = np.tile([-1.1, 0, 1.2, 0, 0.1, 0.2, 1.2] * 2, (50, 1))
    raw[40:] = 0
    cmd = plan("yam", raw, **yam_limits())
    expected = np.tile([-1, 0, 1, 0, 0.1, 0.2, 1] * 2, (40, 1))
    np.testing.assert_array_equal(cmd.targets, expected)
    assert raw[0, 0] == -1.1
    with pytest.raises(ValueError):
        plan(
            "yam",
            raw,
            nominal_limits=np.tile([3, 4], (12, 1)),
            driver_limits=yam_limits()["driver_limits"],
        )
    monkeypatch.chdir(tmp_path)
    np.save("chunk.npy", raw)
    np.savez("control.npz", **yam_limits())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--actions",
            "chunk.npy",
            "--platform",
            "yam",
            "--control",
            "control.npz",
            "--output",
            "out.npz",
        ],
    )
    main()
    with np.load("out.npz", allow_pickle=False) as saved:
        assert saved["model_steps"] == 40
        np.testing.assert_array_equal(saved["targets"], expected)
    with pytest.raises(FileExistsError):
        main()


def piper_fixture():
    hold = np.zeros((2, 14))
    hold[0, [6, 13]] = 0.05
    limits = np.tile([[-1.0], [1.0], [2.0], [12.0]], (1, 14))
    limits[:, [6, 13]] = np.array([[0], [0.1], [0.08], [0.35]])
    raw = np.tile(hold[0], (50, 1))
    raw[:, 0] = np.linspace(0.02, 0.43, 50)
    raw[:, 6] = np.linspace(0.05, 0.085, 50)
    raw[:, 13] = np.linspace(0.05, 0.007, 50)
    return raw, dict(hold=hold, limits=limits)


def test_piper_send_history_and_timing():
    raw, ctl = piper_fixture()
    w = plan("piper", raw, **ctl)
    record = w.arrays()
    ticks = record["step_ticks"]
    assert len(ticks) == 40 and ticks[-1] > 40
    np.testing.assert_array_equal(w.targets[ticks], raw[:40])
    assert np.max(abs(w.velocity[:, [6, 13]])) <= 0.0400001
    np.testing.assert_array_equal(w.targets[-1], raw[39])
    ref = raw.copy()
    ref[40:] = 0.0
    np.testing.assert_array_equal(w.targets, plan("piper", ref, **ctl).targets)
    with pytest.raises(ValueError):
        sent_prefix(w, sent_cursor=1, sequence=2, expected_sequence=2)
    with pytest.raises(ValueError):
        sent_prefix(w, sent_cursor=int(ticks[31]), sequence=1, expected_sequence=2)
    prefix = sent_prefix(w, sent_cursor=int(ticks[30]), sequence=2, expected_sequence=2)
    np.testing.assert_allclose(prefix, raw[30:39])
    incoming = np.vstack((prefix, raw[:41]))
    ctl["hold"][0] = w.targets[-1]
    new = plan("piper", incoming, committed=prefix, **ctl)
    np.testing.assert_array_equal(new.targets[new.step_ticks], raw[:40])
    incoming[0, 0] += 0.01
    with pytest.raises(ValueError, match="committed"):
        plan("piper", incoming, committed=prefix, **ctl)


def test_piper_bounds_and_no_partial_references():
    raw, ctl = piper_fixture()
    ctl["hold"][1, 0] = 0.1
    with pytest.raises(ValueError, match="stationary"):
        plan("piper", raw, **ctl)
    ctl["hold"][1, 0] = 0
    ctl["limits"][1, 6] = 0.06
    with pytest.raises(ValueError, match="aperture"):
        plan("piper", raw, **ctl)
    raw[0, 1] = np.nan
    with pytest.raises(ValueError):
        plan("piper", raw, **ctl)


def test_wuji_native_fk_and_palm_anchor():
    xyz = np.zeros((2, 21, 3))
    xyz[:, 17, 0] = xyz[:, 9, 1] = 0.05
    xyz[:, 0] = [0, 0, 0.0]
    fk = np.eye(4)
    fk[0, 3] = 500
    ik = SimpleNamespace(
        camera=np.tile(np.eye(4), (2, 1, 1)),
        mount=np.tile(np.eye(4), (2, 1, 1)),
        fk=lambda q: xyz,
        guard=SimpleNamespace(fk=lambda arm, q: fk),
        wrist_target=lambda side, obs: (np.eye(3), np.array([0.1, 0, 0]), 0),
    )
    ik.mount[:, 0, 3] = 0.03
    ik.camera[1, 0, 3] = 0.25
    q = np.arange(54) / 100
    state, ctl = snapshot(ik, q, xyz)
    np.testing.assert_allclose(state[[0, 29]], [0.5, 0.5])
    np.testing.assert_array_equal(state.reshape(2, 29)[:, 9:].ravel(), q[14:])
    raw = np.tile(state, (32, 1))
    raw[16:, 0] += 0.01
    raw[:, -1] += np.arange(32) * 0.001
    cmd = plan("wuji", raw, **ctl)
    assert cmd.prefix == 32
    palm = cmd.arrays()["palm58"]
    assert palm.shape == (32, 58)
    np.testing.assert_allclose(palm[:16, 0], 0.43)
    np.testing.assert_allclose(palm[16:, 0], 0.44)
    np.testing.assert_allclose(palm[:, 29], 0.68)
    np.testing.assert_array_equal(
        palm.reshape(32, 2, 29)[:, :, 9:], raw.reshape(32, 2, 29)[:, :, 9:]
    )
    with pytest.raises(ValueError, match="palm poses"):
        Window("wuji", palm[:16]).arrays()
    with pytest.raises(ValueError):
        snapshot(ik, q, xyz + 1)
    raw[-1, 3:9] = 0
    with pytest.raises(ValueError, match="Degenerate"):
        plan("wuji", raw, **ctl)
    ctl["camera"][0, 0, 0] = -1
    with pytest.raises(ValueError, match="rigid"):
        plan("wuji", np.tile(state, (32, 1)), **ctl)


@pytest.mark.parametrize(
    "case", ["ok", "expired", "repeat", "stop", "declined", "invalid"]
)
def test_control_handoff(case):
    state = dict(time=1, stopped=False)
    ack, holds = [], []

    def observe():
        if case != "repeat":
            state["time"] += 0.1
        return Sample(state["time"], {}, yam_limits())

    def predict(*, seed):
        if case == "expired":
            state["time"] += 3
        if case == "stop":
            state["stopped"] = True
        return np.full((50, 14), np.nan if case == "invalid" else seed % 2)

    def submit(plan, stamp):
        ack.append(plan.targets[0, 0])
        return case != "declined"

    def run():
        return run_windows(
            SimpleNamespace(platform="yam", predict=predict),
            observe,
            submit,
            count=2,
            seed=21,
            max_age_s=0.5,
            clock=lambda: state["time"],
            stopped=lambda: state["stopped"],
            hold=lambda: holds.append(True),
        )

    if case == "ok":
        assert run() == 2 and ack == [1, 0]
    elif case == "stop":
        assert run() == 0 and not ack
    else:
        with pytest.raises(
            {
                "expired": TimeoutError,
                "repeat": TimeoutError,
                "declined": RuntimeError,
                "invalid": ValueError,
            }[case]
        ):
            run()
        assert len(ack) == int(case in ("repeat", "declined"))
    assert holds == [True]
