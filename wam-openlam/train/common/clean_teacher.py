"""Identity shared by LIBERO extraction, cached training and resume."""
import hashlib
import json

def contract_digest(contract):
    packed = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(packed).hexdigest()


def verify_contract(contract, signature):
    if (contract["gap"], contract["representation"], contract["tokens"], contract["width"],
        contract["max_pairs"], contract["max_records_per_rank"]) != (
            1, "posterior_mean", 7, 1024, 0, 0
    ) or contract_digest(contract) != signature:
        raise ValueError("Expected full, internally consistent gap-one posterior-mean labels (7 x 1024)")
