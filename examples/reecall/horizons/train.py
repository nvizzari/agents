"""Fit models on public Gradium replay traces. Scoring uses receipt time, never label time."""

import json

import numpy as np
from capture import samples
from predict import features
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def sequence(row, mode):
    history = []
    for step in row["steps"]:
        if step["total_ms"] <= 0:
            continue
        history.append(step["p"])
        t = step["at_ms"]
        energy = row["energy_db"][: max(0, int(t // 20))]
        x = features(history, energy, mode)
        if x is not None:
            yield t, x


def dataset(groups, mode):
    rows = []
    for meta, _, path in samples(groups):
        trace = json.loads(path.read_text())
        times, x = zip(*sequence(trace, mode), strict=True)
        rows.append((meta, np.array(times), np.array(x)))
    return rows


def fit(rows, mode):
    all_x = []
    all_y = []
    all_w = []
    for meta, t, x in rows:
        delta = t - meta["end_ms"]
        end = meta["label"] == "end"
        # Each utterance contributes one unit of speech and two of labelled pause.
        # Remove the ambiguous region immediately around the annotation.
        speech = delta < -50
        pause = (delta >= 120) & (delta <= 800) & (t < (meta["resume_ms"] or np.inf))
        for mask, label, weight in [(speech, 0, 1.0), (pause, int(end), 2.0)]:
            if mask.any():
                all_x.extend(x[mask])
                all_y.extend([label] * sum(mask))
                all_w.extend([weight / sum(mask)] * sum(mask))
    if mode == "trees":
        return ExtraTreesClassifier(
            n_estimators=96, max_depth=5, min_samples_leaf=15, random_state=317, n_jobs=1
        ).fit(all_x, all_y, sample_weight=all_w)
    scales = StandardScaler().fit(all_x, sample_weight=all_w)
    model = LogisticRegression(C=0.04, max_iter=500).fit(
        scales.transform(all_x), all_y, sample_weight=all_w
    )
    weights = model.coef_[0] / scales.scale_
    bias = float(model.intercept_[0] - weights @ scales.mean_)
    return {"mode": mode, "weights": weights.tolist(), "bias": bias}
