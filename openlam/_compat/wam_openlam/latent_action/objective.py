"""LA prediction coordinates shared by supervised training and joint sampling."""

import math

import torch


class LatentObjective:
    def __init__(self, prediction_type="velocity", mean=(), std=()):
        if prediction_type not in ("velocity", "x0"):
            raise ValueError(f"Unknown LA prediction type: {prediction_type}")
        self.prediction_type = prediction_type
        self.mean, self.std = tuple(mean), tuple(std)
        if prediction_type == "x0" or self.mean or self.std:
            if not self.mean or len(self.std) != len(self.mean):
                raise ValueError("Expected one LA mean and scale per view")
            if (
                not all(map(math.isfinite, (*self.mean, *self.std)))
                or min(self.std) <= 0
            ):
                raise ValueError("Invalid LA standardization coefficients")
        self._constants = None

    @property
    def standardized(self):
        return bool(self.std)

    def standardize(self, labels):
        # Keep coefficients in FP32, including under DeepSpeed BF16 module casting.
        if self._constants is None or self._constants[0].device != labels.device:
            self._constants = tuple(
                torch.tensor(v, dtype=torch.float32, device=labels.device).reshape(
                    -1, 1
                )
                for v in (self.mean, self.std)
            )
        mean, std = self._constants
        views = labels.float().unflatten(-1, (len(self.mean), -1))
        return ((views - mean) / std).flatten(-2)

    def step(self, scheduler, prediction, sigma, next_sigma, sample):
        if self.prediction_type == "velocity":
            if self.standardized:
                prediction = prediction.float()
            return scheduler.flow_step(prediction, sigma, next_sigma, sample)
        if not 0 <= next_sigma <= sigma or sigma <= 0:
            raise ValueError(f"Invalid x0 sampling interval: {sigma} -> {next_sigma}")
        if next_sigma == 0:
            return prediction.float()
        return torch.lerp(prediction.float(), sample.float(), next_sigma / sigma)
