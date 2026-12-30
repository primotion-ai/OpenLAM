"""π0.5 action windows from the YAM controller and the Piper synchronized 40-step path."""

import numpy as np

from openlam.execution import Window, numeric

JOINTS = [*range(6), *range(7, 13)]
GRIPPERS = [6, 13]


def yam_window(actions, *, nominal_limits, driver_limits):
    """Two arms. Preserve joint radians and the normalized opening of each gripper."""
    a = numeric(actions, (50, 14), "joint predictions")[:40]
    nominal = numeric(nominal_limits, (12, 2), "nominal joint limits")
    driver = numeric(driver_limits, (12, 2), "driver joint limits")
    lo = np.maximum(nominal[:, 0], driver[:, 0])
    hi = np.minimum(nominal[:, 1], driver[:, 1])
    if np.any(lo >= hi):
        raise ValueError("Nominal and driver limits must overlap on every joint")
    a[:, JOINTS] = np.clip(a[:, JOINTS], lo, hi)
    a[:, GRIPPERS] = np.clip(a[:, GRIPPERS], 0, 1)
    return Window("yam", a)


def checked_prefix(value):
    """Validate the already committed references in the current observation."""
    a = np.asarray(value)
    if a.ndim != 2 or not 1 <= len(a) <= 10:
        raise ValueError("A Piper prefix must leave forty new steps")
    q = numeric(a, (len(a), 14), "committed targets")
    aperture = q[:, GRIPPERS]
    if np.any(aperture < -1e-8) or np.any(aperture > 0.1 + 1e-8):
        raise ValueError("Committed grippers outside the aperture range")
    q[:, GRIPPERS] = np.clip(aperture, 0, 0.1)
    return q.astype(np.float32)


def sent_prefix(previous, *, sent_cursor, sequence, expected_sequence):
    """Use the receiver's confirmed tick at capture time, never predicted wall time."""
    if previous.platform != "piper" or sequence != expected_sequence:
        raise ValueError("Prefix belongs to another reference")
    previous.arrays()
    ticks = np.asarray(previous.step_ticks)
    if type(sent_cursor) is not int or not 0 <= sent_cursor < ticks[-1]:
        raise ValueError("Invalid send receipt")
    remaining = ticks[ticks > sent_cursor]
    if not 1 <= len(remaining) <= 10:
        raise ValueError("Take a fresh observation in the last ten steps")
    indices = np.r_[sent_cursor, remaining[:-1]]
    return checked_prefix(previous.targets[indices])


def piper_window(actions, *, hold, limits, committed=None, stop_event=None):
    """Use exactly forty fresh targets. Index zero is the prior stationary hold.

    The hold rows are position and velocity. Limits are lower, upper, speed
    and acceleration in joint radians and gripper metres, with time in seconds.
    """
    from .piper_timing import retime_steps

    raw = numeric(actions, (50, 14), "joint predictions")
    q, v = numeric(hold, (2, 14), "incoming hold")
    bounds = numeric(limits, (4, 14), "controller limits")
    lo, hi, speed, accel = bounds
    lo[GRIPPERS] = np.maximum(0, lo[GRIPPERS])
    hi[GRIPPERS] = np.minimum(0.1, hi[GRIPPERS])
    if np.any(lo >= hi) or np.any(speed <= 0) or np.any(accel <= 0):
        raise ValueError("Invalid controller limits")
    k = 0
    if committed is not None:
        prefix = checked_prefix(committed)
        k = len(prefix)
        if not np.allclose(raw[:k], prefix, atol=2e-6, rtol=0):
            raise ValueError("Model changed a committed reference")
    controls = raw[k : k + 40]
    pos, vel, timing = retime_steps(
        dict(q=q, v=v), controls, bounds, stop_event=stop_event
    )
    return Window(
        "piper", pos, velocity=vel, step_ticks=np.asarray(timing["step_ticks"])
    )
