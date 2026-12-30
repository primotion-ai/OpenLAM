"""Synchronous observation, prediction and acknowledged control-window handoff.

The host owns sensor synchronization, calibration, device timing and stop/hold.
This module opens no ports and makes no SDK calls.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Wuji hands off every decoded action. The station interpolates after handoff.
WUJI_WINDOW_SHAPE = (32, 58)


def numeric(value, shape, name):
    """Validate before converting, so complex, text and boolean arrays cannot be commands."""
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError(f"Expected finite {name} of shape {shape}")
    return a.astype(np.float64, copy=True)


@dataclass(frozen=True)
class Window:
    """One atomic reference. The receiver validates the whole window before accepting it."""

    platform: str
    targets: np.ndarray
    velocity: np.ndarray | None = None
    step_ticks: np.ndarray | None = None

    @property
    def prefix(self):
        return WUJI_WINDOW_SHAPE[0] if self.platform == "wuji" else 40

    def arrays(self):
        """Return the platform-specific arrays including the Piper hold at index zero."""
        if self.platform == "piper":
            n = len(self.targets)
            ticks = np.asarray(self.step_ticks)
            if (
                ticks.shape != (40,)
                or ticks.dtype.kind not in "iu"
                or ticks[0] <= 0
                or not np.all(ticks[1:] > ticks[:-1])
                or ticks[-1] > 600
                or n != int(ticks[-1]) + 12
            ):
                raise ValueError(
                    "Expected an anchor, forty step boundaries and eleven hold ticks"
                )
            q = numeric(self.targets, (n, 14), "reference")
            v = numeric(self.velocity, (n, 14), "velocity")
            if not np.all(q[-11:] == q[-12]) or np.any(np.abs(v[-12:]) > 1e-7):
                raise ValueError("Invalid terminal hold")
            return dict(
                position=q,
                velocity=v,
                step_ticks=ticks.copy(),
                gripper_apertures=q[:, [6, 13]],
                time_s=np.arange(n) / 30,
            )
        if self.velocity is not None or self.step_ticks is not None:
            raise ValueError("Unexpected motion fields")
        if self.platform == "yam":
            return dict(
                targets=numeric(self.targets, (40, 14), "absolute targets"),
                time_s=np.arange(40) / 30,
            )
        if self.platform == "wuji":
            return dict(
                palm58=numeric(self.targets, WUJI_WINDOW_SHAPE, "palm poses and fingers")
            )
        raise ValueError("Unknown robot platform")


@dataclass(frozen=True)
class Sample:
    """All fields must come from one sensor and controller snapshot."""

    captured_at: float  # time.monotonic(), seconds
    inputs: dict  # named arguments of the loaded policy
    control: dict  # named arguments of the matching reference builder


def plan(platform, actions, **control):
    if platform == "yam":
        from vla_openlam.execute import yam_window

        return yam_window(actions, **control)
    if platform == "piper":
        from vla_openlam.execute import piper_window

        return piper_window(actions, **control)
    if platform == "wuji":
        from wuji_openlam.execute import wuji_window

        return wuji_window(actions, **control)
    raise ValueError("Choose yam, piper or wuji")


def run_windows(
    policy,
    observe: Callable[[], Sample],
    submit: Callable[[Window, float], bool],
    *,
    count: int,
    seed: int,
    max_age_s: float,
    stopped: Callable[[], bool],
    hold: Callable[[], None],
    clock=time.monotonic,
):
    """Run a finite sequence. submit must block until completion and acknowledge with True.

    The timestamp is in the host's monotonic clock. The receiver must independently
    check freshness, motion limits and stop requests, including while it is moving.
    """
    if (
        type(count) is not int
        or count < 1
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValueError(
            "Use a positive window count and an unsigned 32-bit initial seed"
        )
    if isinstance(max_age_s, bool) or not np.isfinite(max_age_s) or max_age_s <= 0:
        raise ValueError("Specify a positive maximum sensor age in seconds")
    previous = float("-inf")
    try:
        for i in range(count):
            if stopped():
                return i
            sample = observe()
            stamp = sample.captured_at

            def check_age():
                age = clock() - stamp
                if not 0 <= age <= max_age_s or not stamp > previous:
                    raise TimeoutError("Stale, reused or future observation")

            check_age()
            if stopped():
                return i
            actions = policy.predict(**sample.inputs, seed=(seed + i) % 2**32)
            if stopped():
                return i
            check_age()
            control = dict(sample.control)
            if policy.platform == "piper":
                if "committed" in control:
                    raise ValueError("Prefix must be bound to the same policy input")
                control["committed"] = sample.inputs.get("committed")
            reference = plan(policy.platform, actions, **control)
            reference.arrays()
            if stopped():
                return i
            check_age()
            if submit(reference, stamp) is not True:
                raise RuntimeError("The controller did not confirm the whole window")
            previous = stamp
        return count
    finally:
        hold()


def main():
    parser = argparse.ArgumentParser(
        description="Replay a predicted chunk through the same reference builder without a device."
    )
    parser.add_argument("--platform", choices=("yam", "piper", "wuji"), required=True)
    parser.add_argument(
        "--actions", type=Path, required=True, help="Decoded .npy policy output"
    )
    parser.add_argument(
        "--control", type=Path, required=True, help="Numeric .npz controller snapshot"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New .npz replay reference"
    )
    args = parser.parse_args()
    actions = np.load(args.actions, allow_pickle=False)
    with np.load(args.control, allow_pickle=False) as z:
        control = {k: z[k] for k in z.files}
    reference = plan(args.platform, actions, **control)
    data = reference.arrays()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez(f, **data, platform=reference.platform, model_steps=reference.prefix)
    print(
        f"{args.platform} replay used {reference.prefix} predictions. No device connection."
    )


if __name__ == "__main__":
    main()
