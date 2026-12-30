"""Explicit service extension point; never start a server during package import."""


def serve(protocol: dict):
    """Reject an unvalidated raw-observation transport instead of silently using a native sampler."""
    raise NotImplementedError(
        "PreparedPolicy is implemented; raw RGB service/benchmark preprocessing has no runtime acceptance yet. Supply and validate the benchmark transforms before serving."
    )
