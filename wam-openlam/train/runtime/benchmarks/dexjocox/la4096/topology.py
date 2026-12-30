"""Jihe topology contract from clean-jihe48-b55ef7a, without training-package dependencies."""
import ipaddress
import os
import shlex

PLATFORM_KEYS = (
    "NNODES",
    "NPROC_PER_NODE",
    "WORLD_SIZE",
    "NODE_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
)


def platform_environment(base: dict[str, str], nodes: int, gpus: int) -> dict[str, str]:
    """Normalize standard/PET aliases and outer-node world size, rejecting ambiguity."""
    result = {}
    for key in PLATFORM_KEYS:
        values = [base[k].strip() for k in (key, "PET_" + key) if base.get(k, "").strip()]
        if key == "NPROC_PER_NODE":
            values = [str(gpus) if v.lower() in {"auto", "gpu"} else v for v in values]
        if len(set(values)) > 1:
            raise ValueError(f"Conflicting {key} and PET_{key}")
        if values:
            result[key] = values[0]
    for key, expected in (("NNODES", nodes), ("NPROC_PER_NODE", gpus)):
        if result.get(key, str(expected)) != str(expected):
            raise ValueError(f"Platform {key} differs from resource YAML")
        result[key] = str(expected)
    outer_world = result.get("WORLD_SIZE", "")
    if outer_world not in {"", str(nodes), str(nodes * gpus)}:
        raise ValueError("WORLD_SIZE must describe node launchers or all GPU workers")
    ranks = [result["NODE_RANK"]] if "NODE_RANK" in result else []
    if base.get("GROUP_RANK", "").strip():
        ranks.append(base["GROUP_RANK"].strip())
    if outer_world == str(nodes) and base.get("RANK", "").strip():
        ranks.append(base["RANK"].strip())
    if (
        not ranks
        or len(set(ranks)) != 1
        or not ranks[0].isdigit()
        or not 0 <= int(ranks[0]) < nodes
    ):
        raise ValueError(
            "Platform must provide an unambiguous NODE_RANK; never default all nodes to zero"
        )
    result["NODE_RANK"] = str(int(ranks[0]))
    address = result.get("MASTER_ADDR", "")
    if not address or any(c.isspace() for c in address) or "://" in address:
        raise ValueError("Platform must provide a shared MASTER_ADDR hostname or IP")
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        ip = None
    if nodes > 1 and (
        address.lower() == "localhost" or (ip and (ip.is_loopback or ip.is_unspecified))
    ):
        raise ValueError("Multi-node MASTER_ADDR cannot be loopback or unspecified")
    port = result.get("MASTER_PORT", "")
    if not port.isdigit() or not 1 <= int(port) <= 65535:
        raise ValueError("Platform must provide MASTER_PORT in 1..65535")
    result["WORLD_SIZE"] = str(nodes * gpus)
    return result


def check_training_batch(training, world_size, expected_per_gpu=32, expected_world=16):
    actual = (world_size, training.batch_size, training.gradient_accumulation_steps)
    if actual != (expected_world, expected_per_gpu, 1):
        raise ValueError(f"Expected {expected_world} ranks × per-GPU BS{expected_per_gpu} × accumulation 1 (global {expected_world * expected_per_gpu}), got {actual}")


def check_recipe_batch(cfg, world_size):
    per_view = cfg.la.get("token_layout") == "per_view"
    expected_world = 32 if per_view else 16
    per_gpu = 32 if per_view or cfg.dataloader.type != "dexjocox_faas82_la4096_clean50k" else 64
    check_training_batch(cfg.training, world_size, per_gpu, expected_world)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    for key, value in platform_environment(os.environ, args.nodes, 8).items():
        print("export " + key + "=" + shlex.quote(value))
