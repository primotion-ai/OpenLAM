"""Freeze a downstream task/episode selection; this command never launches SFT."""

import argparse
import json
from pathlib import Path

from lam_scaling.settings import load_settings, public_settings

from .selection import freeze_selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.dry_run:
        result = settings
    elif settings.get("kind") == "openwam_robocasa_cached_subset":
        from lam_scaling.downstream.openwam.data.subset import prepare_cached_subset

        result = prepare_cached_subset(args.config, args.output)
    else:
        result = freeze_selection(args.config, args.output)
    print(json.dumps(public_settings(result), indent=2))


if __name__ == "__main__":
    main()
