"""Only the selected projection family and the six P2 in/out layers can be new."""

import dataclasses
import re

from .init_control import teacher_heads

IO_PROJECTIONS = (
    "rgb_in_proj",
    "rgb_out_proj",
    "right_in_proj",
    "right_out_proj",
    "wrist_in_proj",
    "wrist_out_proj",
)


def verify_base(expected_flat, loaded_flat, projection):
    names = teacher_heads(projection) + IO_PROJECTIONS
    allowed_missing = {f"{name}/{part}" for name in names for part in ("kernel", "bias")}
    missing = expected_flat.keys() - loaded_flat.keys()
    extra = loaded_flat.keys() - expected_flat.keys()
    if missing != allowed_missing or extra:
        raise ValueError(
            f"Foundation parameter keys differ. Unexpected missing={sorted(missing - allowed_missing)}, "
            f"unexpected supplied={sorted((allowed_missing - missing) | extra)}"
        )
    mismatched = [
        k for k in loaded_flat if tuple(expected_flat[k].shape) != tuple(loaded_flat[k].shape)
    ]
    if mismatched:
        raise ValueError(f"Foundation parameter shape mismatch: {mismatched}")
    return "(?:" + "|".join(re.escape(name) for name in names) + ")/(?:kernel|bias)"


@dataclasses.dataclass(frozen=True)
class LatentBaseWeightLoader:
    params_path: str
    projection: str

    def load(self, params):
        import flax.traverse_util
        import numpy as np
        from openpi.models import model as model_api
        from openpi.training import weight_loaders

        loaded = model_api.restore_params(self.params_path, restore_type=np.ndarray)
        expected_flat = flax.traverse_util.flatten_dict(params, sep="/")
        loaded_flat = flax.traverse_util.flatten_dict(loaded, sep="/")
        pattern = verify_base(expected_flat, loaded_flat, self.projection)
        return weight_loaders._merge_params(loaded, params, missing_regex=pattern)
