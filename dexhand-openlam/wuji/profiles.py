"""Three-view Wuji policy contract for the physical robot experiments."""

from dataclasses import dataclass

from wam_openlam.latent_action.layout import ViewLayout


@dataclass(frozen=True)
class Profile:
    cameras: tuple[str, ...]
    batch: int
    steps: int
    warmup: int
    action_dim: int = 80
    mutual: bool = False
    initial_lr: float = 0.0
    schedule: int | None = None
    reference_accumulation: int = 1

    @property
    def attention_mode(self):
        if not self.mutual:
            return "modality_causal"
        return "full_mutual" if self.action_dim == 82 else "mutual"

    @property
    def reference_microsteps(self):
        return self.steps * self.reference_accumulation

    @property
    def layout(self):
        return ViewLayout(self.cameras, separate_tokens=True, modality_causal=not self.mutual)


WUJIVIEWS = ("camera_top", "camera_fisheye_left", "camera_fisheye_right")
PROFILES = {
    "wuji_three": Profile(WUJIVIEWS, 128, 5000, 1000, initial_lr=1e-5, schedule=20000),
}
