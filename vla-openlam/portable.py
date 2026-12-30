"""Lossless, bounded-memory Orbax-to-safetensors export for OpenPI EMA policies.

Read only the params/ OCDBT store. The host prepares a separate reviewed policy
configuration and normalization file. No Python objects are deserialized.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

FORMAT = "openlam.pi05.params.v1"
BLOCK = 64 * 1024**2
DTYPES = {"float16": "F16", "float32": "F32", "bfloat16": "BF16"}


def _arrays(path):
    import tensorstore as ts

    doc = json.loads((path / "_METADATA").read_bytes())
    store = dict(driver="ocdbt", base={"driver": "file", "path": str(path.resolve()) + "/"})
    keys = []
    for record in doc["tree_metadata"].values():
        meta = record["value_metadata"]
        parts = tuple(entry["key"] for entry in record["key_metadata"])
        if (
            len(parts) < 2
            or parts[0] != "params"
            or meta.get("skip_deserialize")
            or any(not isinstance(p, str) or not p or "." in p or "/" in p for p in parts)
        ):
            raise ValueError(f"Expected a pure OpenPI inference state, got {parts!r}")
        keys.append(parts)
    strip = all(parts[-1] == "value" for parts in keys)
    if not strip and any(parts[-1] == "value" for parts in keys):
        raise ValueError("Mixed Orbax key conventions")
    arrays = {}
    driver = "zarr3" if doc["use_zarr3"] else "zarr"
    for parts in sorted(keys):
        name = ".".join(parts[1:-1] if strip else parts[1:])
        if not name or name == "__metadata__" or name in arrays:
            raise ValueError(f"Invalid parameter name: {name}")
        tensor = ts.open(
            dict(driver=driver, kvstore=store, path=".".join(parts)), open=True, read=True
        ).result()
        if tensor.dtype.numpy_dtype.name not in DTYPES:
            raise TypeError(f"Unsupported policy dtype for {name}: {tensor.dtype}")
        arrays[name] = tensor
    if not arrays:
        raise ValueError("Empty inference state")
    return arrays


def _chunks(array):
    """Read each stored chunk once, even when Orbax sharded the innermost axis."""
    shape = array.shape
    tiles = array.chunk_layout.read_chunk.shape
    if not shape or min(shape) < 1 or min(tiles) < 1:
        raise ValueError(f"Invalid policy tensor shape {shape}")
    axes = [range(0, size, tile) for size, tile in zip(shape, tiles, strict=True)]
    for pos in itertools.product(*axes):
        yield tuple(
            slice(i, min(i + tile, size)) for i, tile, size in zip(pos, tiles, shape, strict=True)
        )


def _hash_array(array):
    """Hash non-contiguous slices without an extra copy of a full projection."""
    h = hashlib.sha256()
    width = max(1, BLOCK // (math.prod(array.shape[1:]) * array.dtype.itemsize))
    for i in range(0, len(array), width):
        h.update(memoryview(np.ascontiguousarray(array[i : i + width]).view(np.uint8)))
    return h.digest()


def export_params(params: Path, output: Path) -> dict:
    """Write a single weight file and compare stored tensor bytes before publishing."""
    if sys.byteorder != "little":
        raise RuntimeError("Export requires a little-endian host")
    if output.exists() or output.suffix != ".safetensors":
        raise ValueError("Choose a new .safetensors output")
    arrays = _arrays(params)
    header = {
        "__metadata__": {
            "format": "flax",
            "openlam_format": FORMAT,
            "modification": "Primotion fine-tuned this OpenPI policy. PaliGemma parameters are modified.",
            "notice": "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms",
        }
    }
    offset = 0
    for name, a in arrays.items():
        end = offset + math.prod(a.shape) * a.dtype.numpy_dtype.itemsize
        header[name] = dict(
            dtype=DTYPES[a.dtype.numpy_dtype.name], shape=list(a.shape), data_offsets=[offset, end]
        )
        offset = end
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    output.parent.mkdir(parents=True, exist_ok=True)
    # NFS may retain an open mmap as a hidden file after unlink. Stage a
    # single file next to the destination so there is no directory to remove.
    fd, name = tempfile.mkstemp(dir=output.parent, prefix=".openlam-export-")
    tmp = Path(name)
    try:
        start = len(raw) + 8
        with os.fdopen(fd, "wb") as stream:
            stream.write(struct.pack("<Q", len(raw)))
            stream.write(raw)
            stream.truncate(start + offset)
        for name, a in arrays.items():
            arr = np.memmap(
                tmp,
                dtype=a.dtype.numpy_dtype,
                mode="r+",
                shape=a.shape,
                offset=start + header[name]["data_offsets"][0],
            )
            indices = list(_chunks(a))
            expected = []
            for index in indices:
                row = np.ascontiguousarray(a[index].read().result())
                if not np.isfinite(row).all():
                    raise ValueError(f"Non-finite values in {name}")
                expected.append(_hash_array(row))
                arr[index] = row
                del row
            arr.flush()
            for index, reference in zip(indices, expected, strict=True):
                if _hash_array(arr[index]) != reference:
                    raise ValueError(f"Export checksum mismatch in {name}")
            del arr
        with tmp.open("rb") as stream:
            stream.seek(start)
            payload = hashlib.file_digest(stream, "sha256")
        with safe_open(tmp, framework="pt", device="cpu") as f:
            if set(f.keys()) != set(arrays):
                raise ValueError("Parameter name mismatch")
            for name, a in arrays.items():
                sl = f.get_slice(name)
                if tuple(sl.get_shape()) != a.shape or sl.get_dtype() != header[name]["dtype"]:
                    raise ValueError(f"Export mismatch in {name}")
        os.link(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return {
        "tensors": len(arrays),
        "parameters": sum(math.prod(a.shape) for a in arrays.values()),
        "tensor_bytes": offset,
        "payload_sha256": payload.hexdigest(),
    }


def load_params(path: Path, device):
    """Restore a pure Flax parameter tree while retaining the stored dtypes."""
    import jax
    from flax import traverse_util

    flat = {}
    with safe_open(path, framework="flax", device="cpu") as f:
        if (f.metadata() or {}).get("openlam_format") != FORMAT:
            raise ValueError("Expected a portable OpenLAM π0.5 checkpoint")
        for name in f.keys():
            key = tuple(name.split("."))
            if not all(key) or key in flat:
                raise ValueError(f"Invalid key: {name}")
            flat[key] = jax.device_put(f.get_tensor(name), device)
    return traverse_util.unflatten_dict(flat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export_params(args.params, args.output), indent=2))


if __name__ == "__main__":
    main()
