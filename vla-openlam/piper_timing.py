"""Piper 30 Hz synchronized re-timing from the physical six-policy comparison.

All forty action knots are retained. This module only computes reference
arrays. Receiver-side collision checks and actual send receipts stay external.
"""

import numpy as np

# Shared 30 Hz clock. A model action is a mandatory knot, never a soft cost.
# Bound each quadratic velocity Bezier control polygon on the half-tick grid.
SYNC_MAX_TICKS = 600


def _sync_profile(
    delta, ticks, vmax, amax, *, build=False, slopes=None, slopes_only=False
):
    # Interior slopes are local, zero at every reversal and plateau.
    # Only durations are changed by the solver. Integrated positions at
    # model knots are fixed. No look-ahead filter is applied to apertures.
    speed = delta * (30.0 / ticks[:, None])
    a, b = speed[:-1], speed[1:]
    mid = np.where(
        a * b > 0,
        np.sign(a)
        * np.minimum(np.minimum(2 * np.abs(a), 2 * np.abs(b)), np.abs(a + b) * 0.5),
        0.0,
    )
    # When a ramp starts or ends at rest next to a nominal step, prefer
    # its nominal slope. The required displacement for speed u at the
    # junction is sum_j w_j max(0,u-j*a/60) / 90. Invert the two linear
    # pieces bracketing the continuous sqrt(2*a*distance) bound.
    x = ticks[:-1, None]
    y = ticks[1:, None]
    z = np.abs(delta)
    unit = amax / 60.0

    def reachable(k):
        p = np.floor(k / 2.0)
        return (90 * z + unit * (k * (k + 1) / 2 + p * (p + 1))) / (1 + k + p)

    k = np.floor(np.sqrt(2 * amax * z) / unit)
    peak = np.minimum(reachable(k), reachable(np.maximum(0.0, k - 1)))
    edge = a * np.r_[np.zeros((1, 14)), a[:-1]] <= 0
    tail = b * np.r_[b[1:], np.zeros((1, 14))] <= 0
    mid = np.sign(mid) * np.where(
        (x > 1) & (y == 1) & edge,
        np.minimum(peak[:-1], abs(b)),
        np.where((y > 1) & (x == 1) & tail, np.minimum(peak[1:], abs(a)), abs(mid)),
    )
    v = np.zeros((len(ticks) + 1, 14))
    v[1:-1] = mid
    if slopes_only:
        return v
    if slopes is not None:
        v = slopes
    sign = np.sign(delta)
    start = sign * v[:-1]
    end = sign * v[1:]
    # In 1/60 s slope increments, the lowest and highest monotone
    # speed profiles are the cones reachable from both boundary velocities.
    width = 2 * ticks
    begins = np.cumsum(width + 1) - (width + 1)
    axis = np.repeat(np.arange(len(ticks)), width + 1)
    offset = np.arange(len(axis)) - begins[axis]
    rem = width[axis] - offset
    step = amax / 60.0
    dl = offset[:, None] * step
    dr = rem[:, None] * step
    lo = np.maximum(0.0, np.maximum(start[axis] - dl, end[axis] - dr))
    hi = np.minimum(vmax, np.minimum(start[axis] + dl, end[axis] + dr))
    weights = np.where((offset % 2 == 0) & (offset > 0) & (rem > 0), 2.0, 1.0)[:, None]
    low = np.add.reduceat(lo * weights, begins, axis=0) / 90
    high = np.add.reduceat(hi * weights, begins, axis=0) / 90
    ok = (
        (np.abs(delta) >= low - 1e-13)
        & (np.abs(delta) <= high + 1e-13)
        & (np.abs(end - start) <= width[:, None] * step + 1e-11)
        & (np.maximum(start, end) <= vmax + 1e-12)
    ).all(axis=1)
    if not build:
        return ok
    if not ok.all():
        raise ValueError("Invalid synchronous interval")
    # Interpolate between feasible speed profiles to get the exact area.
    frac = np.divide(
        np.abs(delta) - low,
        high - low,
        out=np.zeros_like(low),
        where=high - low > 1e-15,
    )
    vel = (lo + (hi - lo) * np.clip(frac[axis], 0.0, 1.0)) * sign[axis]
    i = np.flatnonzero((offset % 2 == 0) & (rem > 0))
    dv = (vel[i] + vel[i + 1] + vel[i + 2]) / 90.0
    return dv, np.vstack((vel[i], v[-1]))


def _junction_range(length, travel, far, available, unit, vmax):
    # Range of allowable speed at one end of a neighbour with fixed speed
    # at its other end. Each pair of acceleration cones intersects once.
    # Enforce the integrated distance inequality at every split in parallel.
    k = 2 * int(length)
    j = np.arange(k + 1)[:, None]
    w = np.where((j % 2 == 0) & (j > 0) & (j < k), 2.0, 1.0)
    sw = np.cumsum(w, axis=0)
    slope = np.cumsum(w * j, axis=0) * unit

    def tail(z):
        y = np.cumsum((w * z)[::-1], axis=0)[::-1]
        return np.vstack((y[1:], np.zeros_like(y[:1])))

    small = tail(np.maximum(0.0, far - (k - j) * unit))
    large = tail(np.minimum(vmax, far + (k - j) * unit))
    low = np.maximum(
        np.maximum(0.0, far - k * unit),
        np.max((90 * travel - large - slope) / sw, axis=0),
    )
    high = np.minimum(
        np.minimum(vmax, far + k * unit),
        np.min((90 * travel - small + slope) / sw, axis=0),
    )
    return np.where(available, low, 0.0), np.where(available, high, 0.0)


def _restore_native(delta, ticks, vmax, amax, stop_event):
    # Necessary bounds on both adjacent speeds, independent of durations.
    # A plateau/reversal has zero slope. All other endpoints are bounded
    # by the area and acceleration cone of the neighbouring interval.
    z = abs(delta)
    unit = amax / 60.0
    peak = np.minimum(
        np.minimum(vmax, 90 * z),
        np.where(z >= amax / 1800.0, 30 * z + unit, np.sqrt(2 * amax * z)),
    )
    same = delta[1:] * delta[:-1] > 0.0
    zero = np.zeros(14)
    left = np.vstack((zero, peak[:-1] * same))
    right = np.vstack((peak[1:] * same, zero))
    max_area = np.minimum(left, right + 2 * unit) + np.minimum(right, left + 2 * unit)
    max_area += np.minimum(vmax, np.minimum(left, right) + unit)
    candidates = np.flatnonzero(
        (ticks > 1) & np.all(z * 90 <= max_area + 1e-11, axis=1)
    )
    if not len(candidates):
        return None
    v = _sync_profile(delta, ticks, vmax, amax, slopes_only=True)
    # For a one-tick interval the control speeds are x, s-x-y and y.
    # Intersect the linear bounds for y, eliminating y to get the range
    # of x. Only the two adjacent knot velocities may change.
    slope = np.array([0.0, -1.0, -2.0, -0.5])
    coeff = (slope[:, None] - slope[None, :])[:, :, None]
    for i in candidates:
        if stop_event is not None and stop_event.is_set():
            raise ValueError("Operator stopped")
        xlo, xhi = (
            (zero, zero)
            if i == 0
            else _junction_range(
                ticks[i - 1], z[i - 1], abs(v[i - 1]), same[i - 1], unit, vmax
            )
        )
        ylo, yhi = (
            (zero, zero)
            if i == len(ticks) - 1
            else _junction_range(
                ticks[i + 1], z[i + 1], abs(v[i + 2]), same[i], unit, vmax
            )
        )
        s = 90 * z[i]
        lower = np.stack((ylo, s - vmax, s - unit, (s - unit) / 2))
        upper = np.stack((yhi, s, s + unit, (s + unit) / 2))
        gap = upper[None, :, :] - lower[:, None, :]
        if np.any(np.diagonal(gap, axis1=0, axis2=1) < -1e-11):
            continue
        rhs = gap / np.where(coeff == 0.0, 1.0, coeff)
        left_bound = np.maximum(
            xlo, np.max(np.where(coeff < 0.0, rhs, -np.inf), axis=(0, 1))
        )
        h = np.minimum(xhi, np.min(np.where(coeff > 0.0, rhs, np.inf), axis=(0, 1)))
        if np.any(left_bound > h + 1e-11):
            continue
        x = np.maximum(0.0, np.clip(s / 3.0, left_bound, h))
        yl = np.max(lower + slope[:, None] * x, axis=0)
        yh = np.min(upper + slope[:, None] * x, axis=0)
        if np.any(yl > yh + 1e-11):
            continue
        y = np.maximum(0.0, np.clip(s / 3.0, yl, yh))
        trial = ticks.copy()
        trial[i] = 1
        vel = v.copy()
        vel[i : i + 2] = np.sign(delta[i]) * np.stack((x, y))
        if _sync_profile(delta, trial, vmax, amax, slopes=vel).all():
            ticks[i] = 1
            v = vel
    return v


def _shorten_intervals(delta, ticks, lower, vmax, amax, slopes, stop_event):
    """Shorten in whole sender cycles. Never move a knot or stretch another step."""
    if slopes is None:
        slopes = _sync_profile(delta, ticks, vmax, amax, slopes_only=True)
    z = abs(delta)
    unit = amax / 60.0
    zero = np.zeros(14)
    same = delta[1:] * delta[:-1] > 0.0
    # An upper bound on the adjacent knot speeds from each neighbour's
    # distance. It excludes most infeasible trials before the exact test.
    peak = np.minimum(
        np.minimum(vmax, 90 * z),
        np.where(z >= amax / 1800.0, 30 * z + unit, np.sqrt(2 * amax * z)),
    )
    left = np.vstack((zero, peak[:-1] * same))
    right = np.vstack((peak[1:] * same, zero))
    for i in np.flatnonzero(ticks > lower):
        while ticks[i] > lower[i]:
            if stop_event is not None and stop_event.is_set():
                raise ValueError("Operator stopped")
            width = 2 * int(ticks[i] - 1)
            j = np.arange(width + 1)[:, None]
            w = np.where((j % 2 == 0) & (j > 0) & (j < width), 2.0, 1.0)
            dl = j * unit
            dr = (width - j) * unit
            s = 90.0 * z[i]

            def area_max(x, y):
                return (w * np.minimum(vmax, np.minimum(x + dl, y + dr))).sum(axis=0)

            def area_min(x, y):
                return (w * np.maximum(0.0, np.maximum(x - dl, y - dr))).sum(axis=0)

            if np.any(s > area_max(left[i], right[i]) + 1e-12):
                break
            # Keep the far ends of both neighbours fixed. Reversals and
            # flat axes still have exactly zero speed at their junctions.
            xl, xh = (
                (zero, zero)
                if i == 0
                else _junction_range(
                    ticks[i - 1], z[i - 1], abs(slopes[i - 1]), same[i - 1], unit, vmax
                )
            )
            yl, yh = (
                (zero, zero)
                if i == len(ticks) - 1
                else _junction_range(
                    ticks[i + 1], z[i + 1], abs(slopes[i + 2]), same[i], unit, vmax
                )
            )
            r = width * unit
            xl, yl = np.maximum(xl, yl - r), np.maximum(yl, xl - r)
            xh, yh = np.minimum(xh, yh + r), np.minimum(yh, xh + r)
            if np.any(xl > xh + 1e-12) or np.any(yl > yh + 1e-12):
                break
            x, y = abs(slopes[i]), abs(slopes[i + 1])
            keep = (
                (abs(x - y) <= r + 1e-12)
                & (area_min(x, y) <= s + 1e-12)
                & (s <= area_max(x, y) + 1e-12)
            )
            lo = area_min(xl, yl)
            hi = area_max(xh, yh)
            if np.any(s < lo - 1e-12) or np.any(s > hi + 1e-12):
                break
            # A convex combination of the two extremal speed curves is
            # admissible and integrates to the original per-axis distance.
            t = np.clip(
                np.divide(
                    s - lo, hi - lo, out=np.zeros_like(lo), where=hi - lo > 1e-14
                ),
                0.0,
                1.0,
            )
            joins = np.stack(
                (
                    np.where(keep, x, xl + t * (xh - xl)),
                    np.where(keep, y, yl + t * (yh - yl)),
                )
            )
            trial = ticks.copy()
            trial[i] -= 1
            v = slopes.copy()
            v[i : i + 2] = np.sign(delta[i]) * np.maximum(0.0, joins)
            around = slice(max(0, i - 1), min(len(delta), i + 2))
            if not _sync_profile(
                delta[around],
                trial[around],
                vmax,
                amax,
                slopes=v[around.start : around.stop + 1],
            ).all():
                break
            ticks[i] -= 1
            slopes = v
    return slopes


def retime_steps(anchor, actions, bounds, *, stop_event=None):
    lo, hi, vmax, amax = (np.array(x, dtype=float, copy=True) for x in bounds)
    src = np.array(actions, dtype=float, copy=True)
    q0 = np.asarray(anchor["q"], float)
    v0 = np.asarray(anchor["v"], float)
    if (
        src.shape != (40, 14)
        or any(
            z.shape != (14,) or not np.isfinite(z).all()
            for z in (q0, v0, lo, hi, vmax, amax)
        )
        or not np.isfinite(src).all()
        or np.any(lo > hi)
        or np.any(vmax <= 0)
        or np.any(amax <= 0)
    ):
        raise ValueError("Invalid step inputs")
    if np.max(abs(v0)) > 1e-7 or np.any(q0 < lo - 1e-8) or np.any(q0 > hi + 1e-8):
        raise ValueError("Expected a stationary, bounded step anchor")
    # Never promote gripper demands beyond the queried physical stroke.
    gr = [6, 13]
    if np.any(src[:, gr] < -1e-8) or np.any(src[:, gr] > hi[gr] + 1e-7):
        raise ValueError("Gripper aperture exceeds verified range")
    amax[gr] = np.minimum(amax[gr], 0.15)
    vmax[gr] = np.minimum(vmax[gr], 0.04)
    knots = np.clip(src, lo, hi)
    delta = np.diff(np.vstack((q0, knots)), axis=0)
    lower = np.maximum(
        1, np.ceil(np.max(abs(delta) / vmax, axis=1) * 30.0 - 1e-9)
    ).astype(int)
    ticks = lower.copy()

    def check():
        if stop_event is not None and stop_event.is_set():
            raise ValueError("Operator stopped")
        if ticks.sum() > SYNC_MAX_TICKS:
            raise ValueError(
                "Forty-step pipeline infeasible under unchanged motion bounds"
            )

    while True:
        check()
        bad = ~_sync_profile(delta, ticks, vmax, amax)
        if not np.any(bad):
            break
        ticks[bad] += 1
    # Non-overlapping groups allow local shortening without affecting
    # the neighbouring tests. A duration only changes the two adjacent slopes.
    while True:
        changed = False
        for phase in range(3):
            check()
            mask = (np.arange(40) % 3 == phase) & (ticks > lower)
            if not mask.any():
                continue
            ok = _sync_profile(delta, ticks - mask.astype(int), vmax, amax)
            take = mask & ok & np.r_[True, ok[:-1]] & np.r_[ok[1:], True]
            if take.any():
                ticks[take] -= 1
                changed = True
        if not changed:
            break
    slopes = _restore_native(delta, ticks, vmax, amax, stop_event)
    baseline = int(ticks.sum())
    slopes = _shorten_intervals(delta, ticks, lower, vmax, amax, slopes, stop_event)
    intervals = np.cumsum(ticks)
    n = int(intervals[-1])
    dq, v = _sync_profile(delta, ticks, vmax, amax, build=True, slopes=slopes)
    q = np.vstack((q0, q0 + np.cumsum(dq, axis=0)))
    if np.max(abs(q[intervals] - knots)) > 1e-9:
        raise ValueError("Waypoint integration mismatch")
    # Confine floating point roundoff on inserted samples to their segment.
    begin = np.vstack((q0, knots[:-1]))
    q[1:] = np.clip(
        q[1:],
        np.repeat(np.minimum(begin, knots), ticks, axis=0),
        np.repeat(np.maximum(begin, knots), ticks, axis=0),
    )
    q[intervals] = knots
    # Zero terminal velocity; no time consumed by the hold if the next
    # segment arrives. Finite stationary tail for missed prefetch.
    tail = 11
    fit = dict(
        commit_ticks=n,
        playback_rate=40.0 / n,
        braking_ticks=tail,
        commit_duration_s=n / 30.0,
        commit_target=knots[-1].tolist(),
        step_ticks=intervals.tolist(),
        timing_mode="sync40-v1",
        spare_ticks_removed=baseline - n,
        limited_axes=[
            dict(
                step=int(i) + 1,
                axis=int(j),
                raw=float(src[i, j]),
                bound=float(knots[i, j]),
            )
            for i, j in np.argwhere(abs(src - knots) > 1e-8)
        ],
    )
    return (
        np.vstack((q, np.tile(q[-1], (tail, 1)))),
        np.vstack((v, np.zeros((tail, 14)))),
        fit,
    )
