"""Physical Native -> canonical alpha80. No residual or latent hand labels.

State: world position + wxyz quaternion; action: world delta + rotvec delta.
Native side order is right, left. Rotation columns are concatenated, not flattened.
These functions preserve float64; cast only the final model input to float32.
"""
import numpy as np
from scipy.spatial.transform import Rotation

BASES = (34, 0)
ROT = np.r_[3:9, 37:43]


def encode(x, mask, kind):
    if kind not in ('state', 'action'):
        raise ValueError(kind)
    width, offset = (31, 7) if kind == 'state' else (28, 6)
    x = np.asarray(x, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if x.shape[-2:] != (2, width) or mask.shape != x.shape:
        raise ValueError(f'Invalid {kind} shape: {x.shape}, {mask.shape}')
    if not np.isfinite(x[mask]).all():
        raise ValueError('Nonfinite active native value')
    y = np.zeros((*x.shape[:-2], 80), np.float64)
    valid = np.zeros_like(y, dtype=bool)
    for side, base in enumerate(BASES):
        z, m = x[..., side, :], mask[..., side, :]
        rmask = m[..., 3:offset]
        active = rmask.all(axis=-1)
        if np.any(rmask.any(axis=-1) != active):
            raise ValueError('Partially masked rotation')
        rot = z[..., 3:offset].copy()
        rot = np.where(active[..., None], rot, [1, 0, 0, 0] if kind == 'state' else 0)
        shape = rot.shape[:-1]
        if kind == 'state':
            matrix = Rotation.from_quat(rot[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix()
        else:
            matrix = Rotation.from_rotvec(rot.reshape(-1, 3)).as_matrix()
        r6 = np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1).reshape(*shape, 6)
        y[..., base:base+3] = z[..., :3]
        valid[..., base:base+3] = m[..., :3]
        y[..., base+3:base+9] = r6
        valid[..., base+3:base+9] = active[..., None]
        n = width-offset
        y[..., base+10:base+10+n] = z[..., offset:]
        valid[..., base+10:base+10+n] = m[..., offset:]
    return np.where(valid, y, 0), valid


def decode_action(y, native_mask):
    y = np.asarray(y, dtype=np.float64)
    mask = np.broadcast_to(np.asarray(native_mask, bool), (*y.shape[:-1], 2, 28))
    if y.shape[-1] != 80:
        raise ValueError('Expected alpha80 output')
    out = np.zeros(mask.shape, np.float64)
    for side, base in enumerate(BASES):
        active = mask[..., side, 3:6].all(axis=-1)
        r = np.where(active[..., None], y[..., base+3:base+9], [1, 0, 0, 0, 1, 0])
        a, b = r[..., :3], r[..., 3:]
        na = np.linalg.norm(a, axis=-1, keepdims=True)
        if np.any(na < 1e-8):
            raise ValueError('Degenerate predicted rotation first column')
        a = a/na
        b = b - (a*b).sum(axis=-1, keepdims=True)*a
        nb = np.linalg.norm(b, axis=-1, keepdims=True)
        if np.any(nb < 1e-8):
            raise ValueError('Degenerate predicted rotation second column')
        b = b/nb
        mat = np.stack((a, b, np.cross(a, b)), axis=-1)
        rv = Rotation.from_matrix(mat.reshape(-1, 3, 3)).as_rotvec().reshape(*y.shape[:-1], 3)
        out[..., side, :3] = y[..., base:base+3]
        out[..., side, 3:6] = rv
        out[..., side, 6:] = y[..., base+10:base+32]
    if not np.isfinite(out[mask]).all():
        raise ValueError('Nonfinite decoded action')
    return np.where(mask, out, 0)


def fit_minmax(x, mask, rot=ROT):
    x, mask = np.asarray(x), np.asarray(mask, bool)
    lo = np.min(np.where(mask, x, np.inf), axis=0)
    hi = np.max(np.where(mask, x, -np.inf), axis=0)
    count = mask.sum(axis=0)
    lo[count == 0], hi[count == 0] = -1, 1
    lo[rot], hi[rot] = -1, 1
    return {'min': lo.tolist(), 'max': hi.tolist(), 'count': count.tolist()}


def fit_quantile(x, mask, rot=ROT):
    stats = fit_minmax(x, mask, rot)
    q01, q99 = np.full(x.shape[-1], -1.0), np.ones(x.shape[-1])
    for i in range(x.shape[-1]):
        values = x[:, i][mask[:, i]]
        if len(values):
            q01[i], q99[i] = np.quantile(values, [0.01, 0.99])
    q01[rot], q99[rot] = -1, 1
    stats.update(q01=q01.tolist(), q99=q99.tolist(), rotation_indices=np.asarray(rot).tolist())
    return stats


def normalize(x, mask, stats):
    lo, hi = np.asarray(stats['q01']), np.asarray(stats['q99'])
    span = hi-lo
    y = 2*(x-lo)/np.maximum(span, 1e-6)-1
    y = np.clip(y, -1, 1)
    rot = stats.get('rotation_indices', ROT)
    y[..., rot] = x[..., rot]
    return np.where(mask, y, 0)


def denormalize(x, mask, stats):
    lo, hi = np.asarray(stats['q01']), np.asarray(stats['q99'])
    y = (np.clip(x, -1, 1)+1)*0.5*(hi-lo)+lo
    rot = stats.get('rotation_indices', ROT)
    y[..., rot] = x[..., rot]
    return np.where(mask, y, 0)
