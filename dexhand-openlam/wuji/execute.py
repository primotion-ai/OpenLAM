"""Measured SDK flange inputs and calibrated palm references for physical Wuji."""

import numpy as np

from openlam.execution import WUJI_WINDOW_SHAPE, Window, numeric


def _unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(length < 1e-6) or not np.isfinite(length).all():
        raise ValueError("Degenerate rotation or palm anchor")
    return x / length


def _frame(first, second):
    x = _unit(first)
    y = _unit(second - (x * second).sum(axis=-1, keepdims=True) * x)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _six(r):
    return np.concatenate([r[..., :, 0], r[..., :, 1]], axis=-1)


def _rigid(value, name):
    t = numeric(value, (2, 4, 4), name)
    r = t[:, :3, :3]
    if (
        not np.allclose(t[:, 3], [0, 0, 0, 1], atol=1e-9, rtol=0)
        or not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-8, rtol=0)
        or not np.allclose(np.linalg.det(r), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError(f"Invalid rigid transforms for {name}")
    return t


def native_state(flange_mm, fingers_rad):
    """Pack two SDK FK matrices in millimetres and the measured finger angles."""
    flange = _rigid(flange_mm, "SDK flange FK")
    fingers = numeric(fingers_rad, (2, 20), "measured fingers")
    return np.c_[flange[:, :3, 3] * 0.001, _six(flange[:, :3, :3]), fingers].reshape(58)


def snapshot(ik, measured54, landmarks):
    """Build state and geometry from one sample of the workstation's kinematics interface.

    The first 14 values are two sets of seven arm angles in degrees. The remaining
    forty are finger angles in radians. No robot is initialized by this adapter.
    """
    q = numeric(measured54, (54,), "joint feedback")
    xyz = numeric(landmarks, (2, 21, 3), "optical landmarks")
    actual = numeric(np.asarray(ik.fk(q)).reshape(2, 21, 3), (2, 21, 3), "FK landmarks")
    if not np.allclose(actual, xyz, atol=1e-8, rtol=0):
        raise ValueError("Joint and landmark observations disagree")
    flange = []
    wrist = np.tile(np.eye(4), (2, 1, 1))
    for side, arm in enumerate(("A", "B")):
        flange.append(ik.guard.fk(arm, q[7 * side : 7 * side + 7].tolist()))
        rot, pos, error = ik.wrist_target(side, xyz[side])
        if not 0 <= error <= 1e-7:
            raise ValueError("Invalid rigid wrist anchor")
        wrist[side, :3, :3] = numeric(rot, (3, 3), "wrist rotation")
        wrist[side, :3, 3] = numeric(pos, (3,), "wrist position")
    control = dict(
        camera=_rigid(ik.camera, "camera from base"),
        mount=_rigid(ik.mount, "flange from wrist"),
        wrist=_rigid(wrist, "measured wrist"),
        landmarks=xyz,
    )
    return native_state(flange, q[14:].reshape(2, 20)), control


def wuji_window(actions, *, camera, mount, wrist, landmarks):
    """Convert decoded EEF58 to optical palm targets. All translations here are metres."""
    a = numeric(actions, WUJI_WINDOW_SHAPE, "flange actions").reshape(-1, 2, 29)
    camera = _rigid(camera, "camera from base")
    mount = _rigid(mount, "flange from wrist")
    wrist = _rigid(wrist, "measured wrist")
    xyz = numeric(landmarks, (2, 21, 3), "optical landmarks")
    palm = _frame(xyz[:, 17] - xyz[:, 5], xyz[:, 9] - xyz[:, 0])
    flange_r = _frame(a[..., 3:6], a[..., 6:9])
    result = a.copy()
    for side in range(2):
        rc = camera[side, :3, :3]
        camera_flange = rc @ flange_r[:, side]
        wrist_r = camera_flange @ mount[side, :3, :3]
        wrist_p = (
            camera[side, :3, 3]
            + a[:, side, :3] @ rc.T
            + camera_flange @ mount[side, :3, 3]
        )
        delta = wrist_r @ wrist[side, :3, :3].T
        offset = wrist[side, :3, 3] - xyz[side, 0]
        result[:, side, :3] = wrist_p - delta @ offset
        result[:, side, 3:9] = _six(delta @ palm[side])
    # All forty finger values pass through. IK and hand limits belong to the receiver.
    targets = numeric(result.reshape(WUJI_WINDOW_SHAPE), WUJI_WINDOW_SHAPE, "palm targets")
    return Window("wuji", targets)
