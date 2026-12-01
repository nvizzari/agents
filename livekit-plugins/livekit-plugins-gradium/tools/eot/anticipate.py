"""Train, evaluate and export the end-of-turn anticipator of the `anticipate` preset.

    python tools/eot/anticipate.py report                 # out-of-fold curves, by feature family
    python tools/eot/anticipate.py export                 # stt_v2/weights/anticipate.json
    python tools/eot/anticipate.py export --exclude en --out data/anticipate-no-en.json
                                                          # for an honest English simulation

The anticipator (`stt_v2/anticipation.py`) scores every step with the probability that
the annotated end of turn (the start of the end-of-turn silence) is at most `--horizon`
seconds after it. Features: the scorer's own (`FeatureWindow`, Gradium's inactivity
probabilities and word timing) and the level of the audio sent (`EnergyTrack`), both
computed by the plugin's code on the passive recordings and the turn's audio.

Training frames: every step from the turn's first annotated word to `TAIL` seconds into
the end-of-turn silence, holds included (a hold is a silence the anticipator must not
read as the end). Folds are grouped by conversation, so no speaker is scored by a model
that heard them.

Timing of the signals, measured on the passive recordings (`report` prints it): the
inactivity probabilities rise about 0.3 s after the annotated silence start (they react
to speech onset within one step, so this is the model waiting for evidence, not a
delay); words arrive 0.8 s and more after they end; the audio level is known when the
audio is sent. The annotated silence start is about 80 ms after the energy drop.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    DATA_DIR,
    LANGUAGES,
    WEIGHTS_DIR,
    Driver,
    energy_steps,
    iter_rows,
    read_records,
)
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from livekit.plugins.gradium.stt_v2.anticipation import (  # noqa: E402
    ANTICIPATION_FEATURES,
    ENERGY_FEATURES,
    FORMAT_VERSION,
    AnticipationWeights,
)
from livekit.plugins.gradium.stt_v2.scorer import FEATURES, FeatureWindow  # noqa: E402
from livekit.plugins.gradium.stt_v2.signals import Step, Word  # noqa: E402

EPS = 1e-6
TAIL = 0.6
TABLE = DATA_DIR / "derived" / "anticipate.parquet"
GRADIUM = [f for f in FEATURES if f.startswith("p")]
WORDS = ["since_word", "word_start_age", "n_words"]
ENERGY = list(ENERGY_FEATURES)
FAMILIES = {"gradium+words": GRADIUM + WORDS, "energy": ENERGY, "all": GRADIUM + WORDS + ENERGY}
FAMILY_TEXT = {
    "gradium+words": "Gradium's probabilities and word timing",
    "energy": "the level of the audio sent alone",
    "all": "Gradium's probabilities, word timing and the level of the audio sent",
}
PARAMS: dict[str, Any] = {
    "max_iter": 100,
    "learning_rate": 0.1,
    "max_leaf_nodes": 24,
    "min_samples_leaf": 40,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}
# Knobs written with a fresh export; `simulate.py --anticipate tune-anticipate`
# calibrates them and `export --knobs` writes the result.
DEFAULT_KNOBS = {
    "flush_threshold": 0.15,
    "arm_window": 0.32,
    "flush_min_silence": 0.24,
    "commit_threshold": 0.6,
    "settle": 0.32,
    "resume_steps": 2,
    "max_flushes_per_turn": 50,
}


class _Recorder:
    def __init__(self) -> None:
        self.window = FeatureWindow()
        self.times: list[float] = []
        self.vectors: list[list[float]] = []

    def on_step(self, step: Step) -> float:
        self.vectors.append(self.window.on_step(step))
        self.times.append(step.audio_time)
        return 0.0

    def on_word(self, word: Word, audio_time: float) -> None:
        self.window.on_word(word, audio_time)

    def on_flush(self) -> None:
        self.window.on_flush()

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        pass


def build_table(rebuild: bool = False) -> pd.DataFrame:
    """One row per training step (module docstring), cached in `data/derived/`."""
    if TABLE.exists() and not rebuild:
        return pd.read_parquet(TABLE)
    frames = []
    for lang in LANGUAGES:
        meta = {r["id"]: r for r in iter_rows(lang, ["id", "silence_spans", "words"])}
        energy = energy_steps([lang])
        rows: list[tuple[Any, ...]] = []
        vecs: list[list[float]] = []
        for rec in read_records("passive", [lang]):
            row = meta[rec["id"]]
            spans = row["silence_spans"]
            eots = [float(s["start"]) for s in spans if s["label"] == "eot"]
            if not eots or not row["words"] or rec["id"] not in energy:
                continue
            eot = eots[-1]
            holds = [(float(s["start"]), float(s["end"])) for s in spans if s["label"] != "eot"]
            first = float(row["words"][0]["start"])
            r = _Recorder()
            d = Driver(r)
            for m in rec["messages"]:
                d.feed(m)
            e_times, e_vals = energy[rec["id"]]
            for t, v in zip(r.times, r.vectors, strict=True):
                if t < first - EPS or t > eot + TAIL + EPS:
                    continue
                j = int(np.searchsorted(e_times, t + 0.004, side="right")) - 1
                if j < 0:
                    continue
                in_hold = any(a - EPS <= t < b - EPS for a, b in holds)
                rows.append((rec["id"], lang, rec["cohort"], t, eot, in_hold))
                vecs.append(v + e_vals[j].tolist())
        df = pd.DataFrame(rows, columns=["id", "language", "cohort", "t", "eot_start", "in_hold"])
        df[list(ANTICIPATION_FEATURES)] = np.asarray(vecs, dtype=np.float32)
        frames.append(df)
        print(f"{lang}: {len(df)} steps, {df.id.nunique()} turns", flush=True)
    table = pd.concat(frames, ignore_index=True)
    table["conv"] = table.id.str.replace(r"__user_turn_\d+$", "", regex=True)
    table["to_end"] = table.eot_start - table.t
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(TABLE)
    return table


def fit(df: pd.DataFrame, features: list[str], horizon: float) -> HistGradientBoostingClassifier:
    y = (df.to_end.to_numpy() <= horizon + EPS).astype(int)
    return HistGradientBoostingClassifier(**PARAMS).fit(df[features].to_numpy(np.float32), y)


def oof(df: pd.DataFrame, features: list[str], horizon: float) -> np.ndarray:
    out = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=5).split(df, groups=df.conv):
        m = fit(df.iloc[tr], features, horizon)
        out[te] = m.predict_proba(df.iloc[te][features].to_numpy(np.float32))[:, 1]
    return out


def curve(df: pd.DataFrame, score: np.ndarray, quantiles: list[float]) -> list[dict[str, float]]:
    """Per threshold (a quantile of the before-end scores): when each turn's first fire
    in its last second (before the end, or up to `TAIL` after it) falls relative to the
    annotated end; the share of turns that fire before the end; mid-turn fires (rising
    edges more than 0.5 s before the end) per turn; holds with a fire in them or in the
    0.3 s before them."""
    df = df.assign(s=score).sort_values(["id", "t"])
    before = df.to_end.to_numpy() > EPS
    ids = df.id.to_numpy()
    bounds = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
    to_end = df.to_end.to_numpy()
    hold = df.in_hold.to_numpy()
    s = df.s.to_numpy()
    out = []
    for q in quantiles:
        thr = float(np.quantile(s[before], q))
        above = s >= thr
        offsets, early, anticipated, holds, holds_hit = [], 0, 0, 0, 0
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            ab, te, hh = above[a:b], to_end[a:b], hold[a:b]
            rise = ab & ~np.r_[False, ab[:-1]]
            early += int((rise & (te > 0.5)).sum())
            last = np.flatnonzero(ab & (te <= 1.0 + EPS))
            if len(last):
                offsets.append(-te[last[0]])
                anticipated += te[last[0]] > EPS
            else:
                offsets.append(np.inf)
            onsets = np.flatnonzero(hh & ~np.r_[False, hh[:-1]])
            ends = np.flatnonzero(hh & ~np.r_[hh[1:], False])
            for on, end in zip(onsets, ends, strict=True):
                holds += 1
                lo = max(0, on - 4)
                holds_hit += bool(ab[lo : end + 1].any())
        o = np.asarray(offsets)
        fired = np.isfinite(o)
        n = len(o)
        out.append(
            {
                "quantile": q,
                "threshold": thr,
                "fired": fired.mean(),
                "before_end": anticipated / n,
                "p10": float(np.percentile(o[fired], 10)) if fired.any() else np.nan,
                "p50": float(np.percentile(o[fired], 50)) if fired.any() else np.nan,
                "p90": float(np.percentile(o[fired], 90)) if fired.any() else np.nan,
                "midturn_per_turn": early / n,
                "holds_hit": holds_hit / max(holds, 1),
            }
        )
    return out


def print_curve(name: str, rows: list[dict[str, float]]) -> None:
    print(f"\n{name}")
    print(
        f"{'q':>6} {'thr':>6} | {'fired':>6} {'<end':>6} | fire - end ms: {'p10':>5} "
        f"{'p50':>5} {'p90':>5} | mid-turn/turn  holds hit"
    )
    for r in rows:
        print(
            f"{r['quantile']:6.3f} {r['threshold']:6.3f} | {r['fired']:6.1%} "
            f"{r['before_end']:6.1%} |               {r['p10'] * 1000:5.0f} "
            f"{r['p50'] * 1000:5.0f} {r['p90'] * 1000:5.0f} | {r['midturn_per_turn']:13.2f} "
            f"{r['holds_hit']:9.1%}"
        )


def signal_timing(df: pd.DataFrame) -> None:
    rel = np.round((df.t - df.eot_start) / 0.08) * 0.08
    m = df.assign(rel=rel.round(2)).groupby("rel")[["p0", "p2", "e_silrun"]].median()
    print("median by step relative to the annotated end (s): p0, p2, silent frames")
    print(m.loc[-0.48:0.56].round(3).to_string())


def cmd_report(args: argparse.Namespace) -> None:
    df = build_table(args.rebuild)
    signal_timing(df)
    quantiles = [0.9, 0.95, 0.97, 0.98, 0.99, 0.995]
    speech = df[df.to_end > EPS].reset_index(drop=True)
    results: dict[str, Any] = {}
    for horizon in args.horizon:
        y_all = (df.to_end.to_numpy() <= horizon + EPS).astype(int)
        for name, cols in FAMILIES.items():
            sets = [("speech", speech, (speech.to_end.to_numpy() <= horizon + EPS).astype(int))]
            if name != "gradium+words":
                # the energy features see the silence start: their curve with the first
                # silent steps in training is the one the preset runs
                sets.append(("all", df, y_all))
            for frames, d, y in sets:
                s = oof(d, cols, horizon)
                key = f"H={horizon:.2f} {name} trained on {frames} frames"
                b = d.to_end.to_numpy() > EPS
                print(
                    f"\n{key}: AUC {roc_auc_score(y, s):.3f}, AP {average_precision_score(y, s):.3f} "
                    f"(base {y.mean():.3f}); before the end only: AUC "
                    f"{roc_auc_score(y[b], s[b]):.3f}, AP {average_precision_score(y[b], s[b]):.3f}"
                )
                rows = curve(d, s, quantiles)
                print_curve(key, rows)
                results[key] = rows
    out = DATA_DIR / "anticipate_report.json"
    out.write_text(json.dumps(results, indent=1, default=float))
    print(f"wrote {out}")


def cmd_export(args: argparse.Namespace) -> None:
    df = build_table(args.rebuild)
    train = df[~df.language.isin(args.exclude or [])]
    features = FAMILIES[args.features]
    horizon = args.horizon[0]
    model = fit(train, features, horizon)
    from train import export_forest

    # the forest indexes its own feature list; the plugin maps names to vector columns
    knobs = dict(DEFAULT_KNOBS)
    if args.knobs:
        knobs.update(json.loads(Path(args.knobs).read_text()))
    records = list(read_records("passive", ["en"]))[:1]
    ready = records[0]["ready"]
    langs = sorted(set(train.language))
    data = {
        "format": FORMAT_VERSION,
        "name": args.name,
        "description": (
            f"End-of-turn anticipation: P(annotated end within {horizon:.2f} s) at each step, "
            f"from {FAMILY_TEXT[args.features]}. Trained on the "
            f"passive eot-bench validation recordings of {', '.join(langs)}: its benchmark "
            f"numbers on these languages are in-sample."
        ),
        "model": ready["model_ext"],
        "delay_in_frames": int(ready["delay_in_frames"]),
        "horizon": horizon,
        "tail": TAIL,
        "params": PARAMS,
        "knobs": knobs,
        "forest": export_forest(model, features),
    }
    AnticipationWeights.from_dict(data)  # validates as the plugin reads it
    out = Path(args.out) if args.out else WEIGHTS_DIR / "anticipate.json"
    out.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {out} ({len(train)} steps, {train.id.nunique()} turns, {', '.join(langs)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="rebuild the step table")
    ap.add_argument("--horizon", type=float, action="append", help="repeatable; default 0.24")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("report")
    ex = sub.add_parser("export")
    ex.add_argument("--exclude", nargs="*", choices=LANGUAGES, help="languages left out")
    ex.add_argument("--out", help="default: the bundled stt_v2/weights/anticipate.json")
    ex.add_argument("--name", default="gradium-anticipate-v1")
    ex.add_argument("--knobs", help="JSON object of knobs (a `tune-anticipate` output)")
    ex.add_argument(
        "--features",
        choices=sorted(FAMILIES),
        default="all",
        help="`energy`: a decision from the audio level alone (acoustic only)",
    )
    args = ap.parse_args()
    args.horizon = args.horizon or [0.24]
    {"report": cmd_report, "export": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    main()
