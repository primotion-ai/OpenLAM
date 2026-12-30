"""Select audited legacy data formats; no cache generation or mutation."""


def build_dataset(config, split="train"):
    """Construct the reader belonging to the explicit data protocol."""
    data, model = config.data, config.model
    if data.protocol in {"robocasa_8100_900", "robocasa_6000_900", "robocasa_3000_900"}:
        from .legacy_robocasa import Human30

        cache = data.validation_cache if split == "val" and data.validation_cache else data.cache
        frame_la = model.representation in {"projected_frame_tokens_mlp", "native_frame_linear"}
        result = Human30(
            cache,
            split,
            include_la=model.architecture != "native_video_action" and not frame_la,
        )
        if frame_la:
            from .frame_la import FrameLADataset

            result = FrameLADataset(result, data.teacher_cache, split, config.teacher)
        if data.protocol in {"robocasa_6000_900", "robocasa_3000_900"}:
            from collections import Counter

            counts = Counter(r["task"] for r in result.rows)
            train_per_task = {"robocasa_6000_900": 20, "robocasa_3000_900": 10}[data.protocol]
            expected_per_task = train_per_task if split == "train" else 3
            if len(counts) != 300 or set(counts.values()) != {expected_per_task}:
                raise ValueError(
                    "Per-task demonstration counts differ from the selected subset protocol"
                )
    elif split != "train":
        raise ValueError("LIBERO recipes have no invented held-out split")
    elif data.protocol == "libero_full":
        if model.architecture == "video_la_action":
            from .legacy_la import LiberoLAWindows

            result = LiberoLAWindows(data.cache)
        else:
            from .legacy_observation import ObservedWindows

            result = ObservedWindows(
                data.cache, with_observation=model.architecture == "obs_la_action"
            )
    elif data.protocol == "libero_tail":
        if model.gap == 16:
            from .legacy_gap import Windows

            result = Windows(data.cache, 16, data.teacher_cache)
        else:
            from .legacy_tail import OfficialCachedWindows

            result = OfficialCachedWindows(data.cache)
    else:
        raise ValueError(f"Unsupported legacy data protocol: {data.protocol}")
    expected = data.train_windows if split == "train" else data.val_windows
    if len(result) != expected:
        raise ValueError(f"Window identity changed: {len(result)} != {expected}")
    return result
