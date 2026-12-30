"""LAM adapter entry points; inspect and preflight are CPU-only."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path

from .configuration import OpenWAMRecipe
from .inputs import ROOT, inspect_inputs, resolve_inputs
from .registration import CAPABILITIES


def preflight(config: OpenWAMRecipe, config_root: Path) -> dict:
    """Inspect dependencies and manifest publication without importing Torch."""
    config = resolve_inputs(config, config_root)
    return {**inspect_inputs(config), "capabilities": CAPABILITIES, "recipe": config.name}


def train(
    config: OpenWAMRecipe,
    config_root: Path,
    output: Path,
    *,
    resume: bool = False,
    stop_after: int | None = None,
) -> dict:
    """Launch the single cached backend. A <=2-update acceptance run is explicitly bounded."""
    config = resolve_inputs(config, config_root)
    receipt = preflight(config, config_root)
    validate_launch(config, receipt, output, stop_after)
    output = output.resolve()
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    elif not (output / "resolved_recipe.json").is_file():
        raise ValueError("Resume requires this backend run contract")
    values = dataclasses.asdict(config)
    frozen = output / "resolved_recipe.json"
    if resume and json.loads(frozen.read_text()) != values:
        raise ValueError("Resume recipe changed")
    if not resume:
        frozen.write_text(json.dumps(values, indent=2))
    command = [
        config.assets.python,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={config.runtime.device_count}",
        "-m",
        "lam_scaling.downstream.openwam.runtime.trainer",
        "--recipe",
        str(frozen),
        "--output",
        str(output),
    ]
    if resume:
        command.append("--resume")
    if stop_after is not None:
        command.extend(["--stop-after", str(stop_after)])
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + config.assets.dependency)
    from .runtime.acceleration import configure_environment

    configure_environment(env, config.runtime.speed_profile)
    subprocess.run(command, env=env, cwd=ROOT, check=True)
    return json.loads((output / "status.json").read_text())


def load_policy(checkpoint: Path, identity: dict):
    """Load a recipe-bound prepared-input policy; a physical action transform is required."""
    from .inference.policy import load_policy as load

    return load(checkpoint, identity)


def validate_launch(
    config: OpenWAMRecipe, receipt: dict, output: Path, stop_after: int | None
) -> None:
    """Enforce the same run contract in both the public adapter and distributed worker."""
    if receipt["status"] != "passed":
        raise ValueError(f"Preflight failed: {receipt['checks']}")
    if stop_after is not None and not 0 < stop_after <= config.runtime.training_steps:
        raise ValueError("Invalid optimizer step limit")
    acceptance = (
        Path(config.assets.acceptance_receipt) if config.assets.acceptance_receipt else None
    )
    parent_step = 0
    if config.assets.resume_parent:
        from .runtime.resume_parent import inspect_parent

        _, parent = inspect_parent(config.assets.resume_parent, dataclasses.asdict(config))
        parent_step = parent["step"]
    bounded = stop_after is not None and parent_step < stop_after <= parent_step + 2
    if not bounded and os.environ.get("OPENWAM_SKIP_STARTUP_VALIDATION") != "1":
        evidence = json.loads(acceptance.read_text()) if acceptance and acceptance.is_file() else {}
        if (
            evidence.get("status") != "passed"
            or evidence.get("source_sha256") != receipt["source_sha256"]
            or evidence.get("recipe") != dataclasses.asdict(config)
            or evidence.get("input_checks") != receipt["checks"]
            or any(
                evidence.get("checks", {}).get(key) != "passed"
                for key in ("foundation_tensor_load", "gpu_forward_backward", "full_state_resume")
            )
        ):
            raise ValueError(
                "Formal training requires a matching GPU acceptance receipt; none was produced by code integration"
            )
    output = output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError(
            "Use a new run directory outside the runtime tree"
        )
