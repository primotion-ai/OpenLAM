"""Compare the policy architecture with a safetensors header without reading tensor payloads."""

import argparse
import hashlib
import json
from pathlib import Path

from safetensors import safe_open


def compare(model, path):
    expected = {k: list(t.shape) for k, t in model.state_dict().items()}
    with safe_open(path, framework="pt", device="cpu") as f:
        actual = {k: f.get_slice(k).get_shape() for k in f.keys()}
    if actual != expected:
        missing = sorted(expected.keys() - actual.keys())
        extra = sorted(actual.keys() - expected.keys())
        changed = sorted(k for k in actual.keys() & expected.keys() if actual[k] != expected[k])
        raise ValueError(f"missing {missing[:8]}, extra {extra[:8]}, wrong shape {changed[:8]}")
    return {
        "tensors": len(actual),
        "layout_sha256": hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest(),
        "payload_checked": False,
    }


def main():
    from wuji_openlam.profiles import PROFILES

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", required=True, choices=PROFILES)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--foundation", action="store_true")
    opt = p.parse_args()
    from wuji_openlam.policy import skeleton

    m, _ = skeleton(opt.checkpoint, opt.profile, foundation=opt.foundation, baseline=opt.baseline)
    print(json.dumps({"profile": opt.profile, **compare(m, opt.checkpoint)}, indent=2))


if __name__ == "__main__":
    main()
