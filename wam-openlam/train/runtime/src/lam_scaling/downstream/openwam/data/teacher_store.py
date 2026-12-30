"""Standard-cache validation is distinct from the imported legacy readers."""


def verify_standard_cache(path, expected_contract_sha256):
    """Verify the published cache without relabeling its temporal or representation contract."""
    from lam_scaling.extraction.cache import verify_cache

    return verify_cache(path, expected_contract_sha256=expected_contract_sha256)
