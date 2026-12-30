"""Report success rates from completed benchmark trials."""

from openlam.evaluation.trials import run

BENCHMARKS = ("YAM",)


def predict(model, rng, observation):
    """Return the first 40 controls of the YAM action chunk in policy coordinates."""
    chunk = model.sample_actions(rng, observation, num_steps=10)
    if chunk.shape[-2] != 50:
        raise ValueError("The YAM policy predicts 50 actions")
    return chunk[..., :40, :]


def main() -> None:
    run(BENCHMARKS)


if __name__ == "__main__":
    main()
