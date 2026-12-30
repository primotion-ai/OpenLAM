"""Backend-neutral boundaries for independently maintained policy integrations."""

from pathlib import Path
from typing import Any, Protocol, TypeVar


class PolicyRecipe(Protocol):
    """Only cross-backbone fields; each backend owns its typed settings and data semantics."""

    name: str
    backbone: str
    variant: str


RecipeT = TypeVar("RecipeT", bound=PolicyRecipe, contravariant=True)


class InferencePolicy(Protocol):
    """Current observations in, action chunk out. No future frames or offline teacher."""

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]: ...
    def reset(self) -> None: ...


class BackboneAdapter(Protocol[RecipeT]):
    """Native implementation owns numerical behavior; the common entry owns dispatch."""

    def preflight(self, config: RecipeT, config_root: Path) -> dict: ...
    def train(
        self,
        config: RecipeT,
        config_root: Path,
        output: Path,
        *,
        resume: bool = False,
        stop_after: int | None = None,
    ) -> dict: ...
    def load_policy(self, checkpoint: Path, identity: dict) -> InferencePolicy: ...


class BenchmarkAdapter(Protocol):
    """One implementation for each backbone/benchmark pair."""

    def inspect(self, protocol: dict) -> dict: ...
    def environment_snapshot(self, protocol: dict) -> dict: ...
    def freeze(
        self, template: dict, checkpoint: Path, run_directory: Path, environment: Path, output: Path
    ) -> dict: ...
    def run(self, protocol: dict, output: Path) -> dict: ...
