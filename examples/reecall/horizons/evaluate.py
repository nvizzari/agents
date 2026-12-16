"""Select cutoffs by grouped train CV and score the first causal signal on unseen clips."""

import json

import numpy as np
from capture import CACHE, samples
from predict import Predictor
from sklearn.model_selection import GroupKFold
from train import dataset, fit

TRAIN = ["hf", "extra"]
EVAL = ["holdout", "test"]


def metrics(rows, threshold):
    # The first trigger wins, including early mistakes. Never restart at the annotation.
    delays = []
    premature = wrong = n_end = n_hold = 0
    for meta, t, score in rows:
        eligible = t[score >= threshold]
        signal = eligible[0] if eligible.size else np.inf
        if meta["label"] == "hold":
            n_hold += 1
            wrong += int(signal < meta["resume_ms"])
        else:
            n_end += 1
            delay = signal - meta["end_ms"]
            if delay < 0:
                premature += 1
            elif delay <= 900:
                delays.append(delay)
    return {
        "threshold": round(float(threshold), 4),
        "n_end": n_end,
        "n_hold": n_hold,
        "early": premature,
        "wrong": wrong,
        "by480": sum(int(t <= 480) for t in delays),
        "by600": sum(int(t <= 600) for t in delays),
        "by900": len(delays),
        "median_ms": round(float(np.median(delays))) if delays else None,
        "p90_ms": round(float(np.percentile(delays, 90))) if delays else None,
        "precision": round(len(delays) / max(1, len(delays) + premature + wrong), 3),
    }


def select(rows, thresholds):
    """Reward early correct ends subject to a fixed false-trigger budget on 96 clips."""
    options = [metrics(rows, round(float(threshold), 4)) for threshold in thresholds]
    accepted = [m for m in options if m["early"] <= 1 and m["wrong"] <= 5]
    return max(
        accepted, key=lambda m: (m["by600"], m["by900"], -m["wrong"], -m["early"], m["threshold"])
    )


def score_rows(rows, model):
    if not isinstance(model, dict):
        scores = model.predict_proba(np.vstack([x for _, _, x in rows]))[:, 1]
        split = np.cumsum([len(t) for _, t, _ in rows])[:-1]
        return [(r, t, s) for (r, t, _), s in zip(rows, np.split(scores, split), strict=True)]
    return [(r, t, 1 / (1 + np.exp(-x @ model["weights"] - model["bias"]))) for r, t, x in rows]


def compare(name, train_scores, eval_scores, threshold):
    print(name, "training", json.dumps(metrics(train_scores, threshold)))
    for group in [*EVAL, "pooled"]:
        subset = [s for s in eval_scores if group == "pooled" or s[0]["group"] == group]
        print(name, group, json.dumps(metrics(subset, threshold)))


def baselines(groups):
    rms = []
    gradium = []
    raw = {h: [] for h in range(4)}
    for meta, _, path in samples(groups):
        trace = json.loads(path.read_text())
        energy = np.array(trace["energy_db"])
        high = energy > 20 * np.log10(300 / 32768)
        # Match gradium.VAD: 100 ms of speech, then measure consecutive quiet time.
        quiet = voiced = 0
        speaking = False
        silence = []
        for active in high:
            voiced = voiced + 20 if active else 0
            speaking = speaking or voiced >= 100
            quiet = 0 if active or not speaking else quiet + 20
            silence.append(quiet)
        rms.append((meta, np.arange(1, len(silence) + 1) * 20, np.array(silence)))
        steps = [s for s in trace["steps"] if s["total_ms"] > 0]
        times = np.array([s["at_ms"] for s in steps])
        p = np.array([s["p"] for s in steps])
        # The plugin ignores VAD trips until Gradium has sent a word by default.
        start = trace["text_ms"][0] if trace["text_ms"] else np.inf
        gradium.append((meta, times, np.where(times >= start, p[:, 2], 0)))
        # Also compare a threshold that can fire before a word, after voice onset.
        onset = next(
            (20 * (i + 1) for i in range(4, len(high)) if high[i - 4 : i + 1].all()), np.inf
        )
        for h in raw:
            raw[h].append((meta, times, np.where(times >= onset, p[:, h], 0)))
    return rms, gradium, raw


def check_export(path, scored):
    """Check that streaming predictions use only the completed input windows."""
    model = Predictor.load(path)
    count = 0
    for (_, _, cached), (meta, _, expected) in zip(samples(EVAL), scored, strict=True):
        trace = json.loads(cached.read_text())
        if trace["id"] != meta["id"]:
            raise ValueError("Unexpected replay order")
        history = []
        actual = []
        for step in trace["steps"]:
            if step["total_ms"] <= 0:
                continue
            history.append(step["p"])
            n = max(0, int(step["at_ms"] // 20))
            energy = trace["energy_db"][max(0, n - 60) : n]
            if len(history) >= 5 and len(energy) >= 10:
                actual.append(model.score(history[-5:], energy))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
        count += len(actual)
    print("Verified", count, "streaming predictions")


def main():
    all_groups = TRAIN + EVAL
    recordings = {}
    for row, _, path in samples(all_groups):
        key = row["id"].split("__user_turn_")[0]
        if recordings.setdefault(key, row["group"]) != row["group"]:
            raise ValueError(f"Recording split across groups: {key}")
        trace = json.loads(path.read_text())
        if trace["horizons_s"] != [0.5, 1.0, 2.0, 3.0]:
            raise ValueError("Unexpected Gradium horizon layout")
    print(len(recordings), "recordings")
    rms, gradium, raw = baselines(TRAIN)
    rms_eval, gradium_eval, raw_eval = baselines(EVAL)
    compare("RMS", rms, rms_eval, 300)
    compare("plugin", gradium, gradium_eval, 0.9)
    for h in raw:
        best = select(raw[h], np.arange(0.05, 1.001, 0.025))
        compare(f"horizon-{h}", raw[h], raw_eval[h], best["threshold"])

    # Confirm the three-second horizon over three consecutive steps.
    def confirmed(rows):
        return [
            (r, t, np.lib.stride_tricks.sliding_window_view(np.pad(q, (2, 0)), 3).min(axis=1))
            for r, t, q in rows
        ]

    stable = confirmed(raw[3])
    cutoff = select(stable, np.arange(0.05, 1.001, 0.025))["threshold"]
    compare("confirmed-3s", stable, confirmed(raw_eval[3]), cutoff)
    for mode in ("energy", "current", "current_energy", "history", "combined", "trees"):
        feature_set = "combined" if mode == "trees" else mode
        train = dataset(TRAIN, feature_set)
        test = dataset(EVAL, feature_set)
        groups = [row[0]["id"].split("__user_turn_")[0] for row in train]
        cv = []
        for training, validation in GroupKFold(5).split(train, groups=groups):
            model = fit([train[i] for i in training], mode)
            cv.extend(score_rows([train[i] for i in validation], model))
        best = select(cv, np.arange(0.2, 1.001, 0.025))
        model = fit(train, mode)
        scored = score_rows(test, model)
        compare(mode, cv, scored, best["threshold"])
        if mode == "combined":
            model["threshold"] = best["threshold"]
            path = CACHE / "expanded.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(model))
            tmp.replace(path)
            check_export(path, scored)
            for threshold in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
                print("sweep", threshold, json.dumps(metrics(scored, threshold)))


if __name__ == "__main__":
    main()
