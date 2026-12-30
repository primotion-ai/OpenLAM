"""Isolate clutter bounds per scene; preserve native sampling and physics checks.

Scientific environment correction: use a NEW manifest/result revision. This
must not be injected into an in-progress run with a previously sealed manifest.
"""
from functools import wraps

REVISION = 'clutter_bounds_per_scene_v1'
EXPECTED_DEFAULTS = (10, [-0.59, 0.59], [-0.34, 0.34], [0.741])


def install(base_task):
    original = base_task.get_cluttered_table
    if getattr(original, '_scene_fix_revision', None) == REVISION:
        return
    if original.__defaults__ != EXPECTED_DEFAULTS:
        raise ValueError('Install before scene initialization; native defaults differ')

    @wraps(original)
    def per_scene(self, cluttered_numbers=10, xlim=None, ylim=None, zlim=None):
        # Native code shifts these lists in-place. Never share them between calls,
        # including explicit caller-owned lists. Do not change any RNG calls.
        return original(
            self, cluttered_numbers,
            list(EXPECTED_DEFAULTS[1] if xlim is None else xlim),
            list(EXPECTED_DEFAULTS[2] if ylim is None else ylim),
            list(EXPECTED_DEFAULTS[3] if zlim is None else zlim),
        )

    per_scene._scene_fix_revision = REVISION
    base_task.get_cluttered_table = per_scene
