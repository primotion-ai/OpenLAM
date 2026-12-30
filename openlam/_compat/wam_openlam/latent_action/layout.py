"""Ordered native 14B posterior-mean views, independent of the video canvas."""

from dataclasses import dataclass

DEFAULT_CAMERAS = ("front", "wrist_left", "wrist_right")
VIEW_DIM = 7 * 1024


@dataclass(frozen=True)
class ViewLayout:
    cameras: tuple = DEFAULT_CAMERAS
    separate_tokens: bool = False
    modality_causal: bool = False

    @classmethod
    def from_config(cls, la):
        return cls(
            la.cameras,
            la.get("token_layout", "concat") == "per_view",
            la.get("attention_mode", "mutual") == "modality_causal",
        )

    def __post_init__(self):
        if isinstance(self.cameras, (str, bytes)):
            raise ValueError("la.cameras must be an ordered list")
        names = tuple(self.cameras)
        if (
            not names
            or any(not isinstance(n, str) or not n.strip() for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(f"Invalid la.cameras: {names!r}")
        object.__setattr__(self, "cameras", names)

    @property
    def count(self):
        return len(self.cameras)

    @property
    def dim(self):
        return self.count * VIEW_DIM

    def indices_in(self, source):
        missing = set(self.cameras).difference(source)
        if missing:
            raise ValueError(f"la.cameras missing from source: {sorted(missing)}")
        return tuple(source.index(name) for name in self.cameras)
