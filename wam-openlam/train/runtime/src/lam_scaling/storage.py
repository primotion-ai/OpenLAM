"""Shared storage layout: checkpoints live outside the source checkout."""

from pathlib import Path

DEFAULT_CHECKPOINT_ROOT = Path("checkpoints")


def checkpoint_directory(
    stage: str,
    experiment: str,
    run_id: str,
    *,
    backbone: str | None = None,
    root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> Path:
    """Resolve disjoint namespaces for pretraining and downstream SFT checkpoints."""
    if stage not in {"pretraining", "posttraining"}:
        raise ValueError("Checkpoint stage must be pretraining or posttraining")
    labels = [experiment, run_id]
    if stage == "posttraining":
        if not backbone:
            raise ValueError("Posttraining checkpoints require a backbone namespace")
        labels.insert(0, backbone)
    for label in labels:
        if not label or label in {".", ".."} or any(char in label for char in "/\\:"):
            raise ValueError("Checkpoint identifiers must be single safe path components")
    return root.resolve().joinpath(stage, *labels)
