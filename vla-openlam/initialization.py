"""Compare initialized base parameters and per-camera copies without training."""

import hashlib
import json
from collections.abc import Mapping

from .init_control import CAMERA_TEACHER_HEADS, teacher_heads


def _array_hash(value):
    import numpy as np

    arr = np.asarray(value)
    if arr.dtype.hasobject:
        raise TypeError("Refusing to fingerprint an object array")
    h = hashlib.sha256()
    h.update(json.dumps([str(arr.dtype), list(arr.shape)], separators=(",", ":")).encode() + b"\0")
    # Explicit uint8 view also handles bfloat16 and avoids a second full-size
    # copy of large checkpoint leaves via tobytes().
    h.update(memoryview(np.ascontiguousarray(arr).reshape(-1).view(np.uint8)))
    return h.hexdigest()


def _walk(tree, path=()):
    if isinstance(tree, Mapping):
        for key in sorted(tree, key=lambda k: (type(k).__name__, str(k))):
            yield from _walk(tree[key], path + (key,))
    elif isinstance(tree, (list, tuple)):
        for i, value in enumerate(tree):
            yield from _walk(value, path + (i,))
    else:
        yield path, tree


def initialization_signature(params, projection):
    """Hash the full common backbone and every other common parameter at step 0.

    Canonical receipt is exactly comparable across all six groups (identical
    names, shapes, types, initial bytes). Never apply this to trained heads.
    Accepts NNX State or an ordinary nested pure parameter dictionary.
    """
    if hasattr(params, "to_pure_dict"):
        params = params.to_pure_dict()
    heads = teacher_heads(projection)
    expected = set(heads)
    found = set(params) & {"lam_proj", *CAMERA_TEACHER_HEADS.values()}
    if found != expected:
        raise ValueError(f"Teacher parameter paths differ from {projection}: {sorted(found)}")
    canonical = None
    for name in heads:
        head = params[name]
        if set(head) != {"kernel", "bias"}:
            raise ValueError(f"{name} must contain exactly kernel and bias")
        actual = {key: _array_hash(head[key]) for key in ("kernel", "bias")}
        if canonical is not None and actual != canonical:
            raise ValueError(f"Initial {name} differs from {heads[0]}")
        canonical = actual
    digest = hashlib.sha256()
    count = 0
    for path, leaf in _walk({k: v for k, v in params.items() if k not in expected}):
        digest.update(json.dumps(path, ensure_ascii=True, separators=(",", ":")).encode() + b"\0")
        digest.update(bytes.fromhex(_array_hash(leaf)))
        count += 1
    if not count:
        raise ValueError("Cannot establish step-zero control without a common backbone")
    return {
        "common_leaf_count": count,
        "common_sha256": digest.hexdigest(),
        "teacher_kernel_sha256": canonical["kernel"],
        "teacher_bias_sha256": canonical["bias"],
    }
