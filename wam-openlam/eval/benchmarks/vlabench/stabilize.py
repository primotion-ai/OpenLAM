"""Opt-in diagnostic only. Keep the native 100 control substeps.
On BADQACC or an extreme end-of-command speed, restore this command's integration state, then integrate
the same held command with the full implicit integrator. Never turn a warning into success.
"""
from pathlib import Path
import json
from unittest.mock import patch

import mujoco as mj
import numpy as np
from dm_control.rl.control import PhysicsError

SPEC = mj.mjtState.mjSTATE_INTEGRATION
FAST = mj.mjtIntegrator.mjINT_IMPLICITFAST
IMPLICIT = mj.mjtIntegrator.mjINT_IMPLICIT
WARNING = 'Physics state is invalid. Warning(s) raised: mjWARN_BADQACC'


# Diagnostic guardrail for a command that ends in numerical blow-up one
# substep before MuJoCo would emit BADQACC. This is not a simulator default.
END_VELOCITY_LIMIT = 1e4


class _ExtremeEndVelocity(RuntimeError):
    pass


def get_state(m, d):
    x = np.empty(mj.mj_stateSize(m, SPEC), dtype=np.float64)
    mj.mj_getState(m, d, x, SPEC)
    return x


def restore(m, d, state):
    mj.mj_resetData(m, d)
    mj.mj_setState(m, d, state, SPEC)
    mj.mj_step1(m, d)
    if not np.array_equal(get_state(m, d), state):
        raise RuntimeError('MuJoCo integration state did not restore exactly')


def finite(d):
    return all(np.isfinite(x).all() for x in (d.qpos, d.qvel, d.qacc, d.ctrl))


class Guard:
    """One guard per episode, used only at the original control boundaries."""
    def __init__(self, directory):
        self.root = Path(directory)
        self.implicit = False
        self.events = []
        self.commands = []
        self.times = []
        self.drift = 0.0

    def record(self, **event):
        self.events.append(event)
        with (self.root / 'events.jsonl').open('a') as f:
            f.write(json.dumps(event, allow_nan=False) + '\n')

    def save(self):
        np.savez_compressed(self.root / 'commands.npz', controls=np.asarray(self.commands), times=np.asarray(self.times))
        return dict(physics_steps_per_native_step=1, integrator_after="implicit" if self.implicit else "implicitfast", events=self.events, controls=len(self.commands),
                    max_control_time_error=self.drift, timestep=0.001, control_interval=0.1)

    def step(self, native, env, action, *args, **kwargs):
        if action is None:
            return native(env, action, *args, **kwargs)
        p = env._physics
        m, d = p.model.ptr, p.data.ptr
        dt = m.opt.timestep
        if not (m.opt.integrator == FAST and p.legacy_step and dt == .001 and env._n_sub_steps == 100 and mj.__version__ == '3.2.2'):
            raise RuntimeError('Unexpected simulation settings')
        t0 = d.time
        original = p.step
        i = 0
        state = None
        control = None
        self.commands.append(np.array(action, copy=True))
        self.times.append(t0)
        tick = len(self.commands)
        peaks = [0., 0.]

        def integrate(nstep=1):
            nonlocal i, state, control
            if nstep != 1:
                raise ValueError('Unexpected nested substep count')
            if i == 0:
                state = get_state(m, d)
                control = d.ctrl.copy()
                if not finite(d) or not np.array_equal(control, action):
                    raise RuntimeError('Unexpected initial state or command')
            i += 1
            try:
                original(nstep=1)
                if i == env._n_sub_steps and np.max(np.abs(d.qvel)) > END_VELOCITY_LIMIT:
                    raise _ExtremeEndVelocity("extreme velocity before next observation")
            except (PhysicsError, _ExtremeEndVelocity) as exc:
                early = isinstance(exc, _ExtremeEndVelocity)
                if self.implicit or (not early and str(exc) != WARNING):
                    raise
                # The arena has no per-substep task logic. Recompute only the
                # elapsed part of this held command, without re-querying policy.
                np.savez_compressed(self.root / f'fault_{tick:03d}.npz', integration=state, control=control,
                                    tick=tick, substep=i, time=t0, factor=1)
                self.record(kind='fault', control=tick, substep=i, start=t0,
                            trigger="end_velocity" if early else "BADQACC",
                            warning_time=None if early else t0+(i-1)*dt,
                            velocity_at_boundary=float(np.max(np.abs(d.qvel))) if early else None, scale=1, integrator="implicitfast", error=str(exc),
                            previous_peak_velocity=peaks[0], previous_peak_acceleration=peaks[1])
                m.opt.integrator = IMPLICIT
                restore(m, d, state)
                if not np.array_equal(d.ctrl, control):
                    raise RuntimeError('Changed control at rollback')
                # Replay with exactly the native timestep. Do not ignore
                # warnings from the recovery itself or from subsequent steps.
                for _ in range(i):
                    original(nstep=1)
                if abs(d.time-(t0+i*dt)) > 1e-8 or not finite(d):
                    raise RuntimeError('Non-finite state or unexpected reset after retry')
                if i == env._n_sub_steps and np.max(np.abs(d.qvel)) > END_VELOCITY_LIMIT:
                    raise RuntimeError("Extreme velocity persists after implicit integration")
                self.implicit = True
                self.record(kind='recovered', control=tick, scale=1, dt=m.opt.timestep,
                            integrator='implicit', replayed_steps=i, time_after=d.time, same_control=True)
            if not self.implicit:
                peaks[0] = max(peaks[0], float(np.max(np.abs(d.qvel))))
                peaks[1] = max(peaks[1], float(np.max(np.abs(d.qacc))))

        try:
            if self.implicit:
                m.opt.integrator = IMPLICIT
            with patch.object(p, 'step', integrate):
                result = native(env, action, *args, **kwargs)
            err = abs(d.time - t0 - dt*env._n_sub_steps)
            self.drift = max(self.drift, err)
            if i != env._n_sub_steps or err > 1e-8 or not finite(d) or np.max(np.abs(d.qvel)) > END_VELOCITY_LIMIT:
                raise RuntimeError('Control duration, step count or finite-state check failed')
            return result
        finally:
            m.opt.integrator = FAST

    def install(self, cls):
        native = cls.step
        def guarded(env, action=None, *args, **kwargs):
            return self.step(native, env, action, *args, **kwargs)
        return patch.object(cls, 'step', guarded)

