"""Human-edited YAML settings; machine receipts remain strict JSON artifacts."""

from __future__ import annotations

import json
import math
import re
import tomllib
from pathlib import Path

import yaml

from lam_scaling.artifacts import file_sha256


class SettingsLoader(yaml.SafeLoader):
    """Safe YAML with duplicate-key rejection and explicit true/false booleans."""


SettingsLoader.yaml_implicit_resolvers = {
    key: [(tag, rule) for tag, rule in rules if tag != "tag:yaml.org,2002:bool"]
    for key, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
SettingsLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|false|True|False|TRUE|FALSE)$"), list("tTfF")
)


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Configuration keys must be unique strings: {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


SettingsLoader.add_constructor("tag:yaml.org,2002:map", _mapping)


def load_settings(path: str | Path) -> dict:
    """Read YAML; retain old JSON/TOML parsing solely for frozen historical recipes."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix in {".yaml", ".yml"}:
        value = yaml.load(text, Loader=SettingsLoader)
    elif path.suffix == ".toml":
        value = tomllib.loads(text)
    elif path.suffix == ".json":
        value = json.loads(text)
    else:
        raise ValueError(f"Unsupported settings file: {path.suffix}")
    if not isinstance(value, dict):
        raise ValueError("Settings must be a mapping")
    # JSON conversion rejects recursive aliases and unsupported YAML object types.
    json.dumps(value, allow_nan=False)
    return value


def resolve_file(values: dict, key: str, root: Path, *, identity_key: str | None = None) -> None:
    """Resolve a selected artifact and record its identity without manual digest entry."""
    path = (root / values[key]).resolve()
    identity_key = identity_key or key + "_sha256"
    actual = file_sha256(path)
    if values.get(identity_key) and values[identity_key] != actual:
        raise ValueError(f"Selected artifact changed: {key}")
    values[key], values[identity_key] = str(path), actual


def public_settings(value):
    """Print useful choices and outcomes; retain detailed identities in saved receipts."""
    if isinstance(value, dict):
        return {
            key: public_settings(item)
            for key, item in value.items()
            if not any(word in key.lower() for word in ("sha256", "digest", "signature"))
        }
    if isinstance(value, (list, tuple)):
        return [public_settings(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite settings value")
    return value
