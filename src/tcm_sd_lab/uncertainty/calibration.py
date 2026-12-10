import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from tcm_sd_lab.evaluation.metrics import logit_nll, score_matrix, softmax, targets


@dataclass(frozen=True)
class TemperatureScaler:
    temperature: float

    def __post_init__(self):
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be finite and positive")

    @classmethod
    def fit(cls, calibration_scores, y):
        scores = score_matrix(calibration_scores)
        y = targets(y, scores.shape)
        centered = scores - scores.max(axis=1, keepdims=True)
        true_scores = centered[np.arange(len(y)), y]

        def derivative(inverse_temperature):
            probs = softmax(centered * inverse_temperature)
            return float(np.mean((probs * centered).sum(axis=1) - true_scores))

        low, high = 0.01, 100.0
        if np.all(centered == 0):
            return cls(1.0)
        if derivative(low) >= 0:
            inverse = low
        elif derivative(high) <= 0:
            inverse = high
        else:
            inverse = brentq(derivative, low, high)
        new_loss = logit_nll(centered * inverse, y)
        return cls(1 / inverse if new_loss <= logit_nll(centered, y) else 1.0)

    def predict(self, scores):
        scores = score_matrix(scores)
        centered = scores - scores.max(axis=1, keepdims=True)
        return softmax(centered / self.temperature)

    def to_dict(self):
        return {"method": "temperature", "temperature": self.temperature,
                "fit_bounds": [0.01, 100.0]}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data):
        if data["method"] != "temperature":
            raise ValueError("Unexpected calibrator type")
        return cls(float(data["temperature"]))
