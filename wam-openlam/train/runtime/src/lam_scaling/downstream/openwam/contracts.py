"""Small internal protocols; no Torch import at the public dispatch boundary."""

from typing import Any, Protocol


class ActionTransform(Protocol):
    """Benchmark-owned inverse normalization and 80-D-to-environment mapping."""

    def __call__(self, normalized: Any) -> Any: ...


class ObservationEncoder(Protocol):
    """Only current observations in; prepared policy conditions out."""

    def __call__(self, observation: dict) -> dict: ...
