"""Explicit cached-input subset of the upstream RBA acceleration preset."""

from __future__ import annotations

# Cache/VAE/text switches cannot save work already removed by our offline caches.
# These settings are loaded before torchrun imports the optional kernel modules.
_CACHED = {
    "OPENWAM_FAST_INPUT": "1",
    "OPENWAM_SDPA_CUDNN": "1",
    "OPENWAM_FUSED_ROPE": "1",
    "OPENWAM_MIXED_ATTN_CKPT": "0",
    "OPENWAM_COMPILE_BLOCKS": "1",
    "OPENWAM_DS_TIMER_NOSYNC": "1",
    "OPENWAM_DS_OVERLAP_COMM": "1",
    "OPENWAM_FAST_CAT": "1",
    "OPENWAM_GC_FREEZE": "1",
    "OPENWAM_NUMA_BIND": "1",
}


def configure_environment(environment: dict[str, str], profile: str) -> None:
    """Set an explicit profile; prevent unrelated shell switches contaminating it."""
    if profile not in {"off", "rba_cached", "rba_cached_eager"}:
        raise ValueError(f"Unknown speed profile: {profile}")
    for key in _CACHED:
        environment.pop(key, None)
    if profile in {"rba_cached", "rba_cached_eager"}:
        environment.update(_CACHED)
        if profile == "rba_cached_eager":
            environment["OPENWAM_COMPILE_BLOCKS"] = "0"
        environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
