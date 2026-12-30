"""Report success rates from completed benchmark trials."""

from openlam.evaluation.trials import run

BENCHMARKS = ("DexJoCo-X",)


def main() -> None:
    run(BENCHMARKS)


if __name__ == "__main__":
    main()
