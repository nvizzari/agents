"""Small causal end-of-turn scorer. A fresh score is available at each Gradium step."""

import json
from pathlib import Path

import numpy as np


def features(history, energy_db, mode="combined"):
    """Read the last five steps and at most 60 completed 20 ms RMS windows in dBFS."""
    p = np.asarray(history[-5:], dtype=float)
    if p.shape != (5, 4) or len(energy_db) < 10:
        return None
    values = []
    if mode == "current":
        return p[-1]
    if mode == "current_energy":
        values.extend(p[-1])
    elif mode != "energy":
        # A window of one contains the current values. For longer windows
        # retain both the average and direction of change at each horizon.
        values.extend(p[-1])
        for length in range(2, 6):
            w = p[-length:]
            values.extend(w.min(axis=0))
            values.extend(w.max(axis=0))
            values.extend(w.mean(axis=0))
            values.extend((w[-1] - w[0]) / (length - 1))
        values.extend(p[-1, 0] - p[-1, 1:])
    if mode in ("energy", "combined", "current_energy"):
        # Do not let the model learn to distinguish zero padding from low noise.
        db = np.clip(energy_db[-60:], -54, -15)
        for width in (4, 8, 16, 24):
            recent = db[-width:]
            values.extend((recent.mean(), recent.max(), np.mean(recent < -42)))
        values.extend((db.max() - db[-4:].mean(), db[-10:-5].mean() - db[-5:].mean()))
    return np.asarray(values)


class Predictor:
    """Linear classifier with all preprocessing folded into its coefficient vector."""

    def __init__(self, *, weights, bias, threshold, mode):
        self.weights = np.asarray(weights, dtype=float)
        self.bias = bias
        self.threshold = threshold
        self.mode = mode

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    def score(self, history, energy_db):
        """Pass [0.5, 1, 2, 3] second inactivity probabilities, oldest step first."""
        x = features(history, energy_db, self.mode)
        if x is None:
            return 0.0
        logit = x @ self.weights + self.bias
        return float(1 / (1 + np.exp(-np.clip(logit, -40, 40))))
