"""Turn viewer: what the plugin read and decided on recorded turns, as one HTML page.

    python tools/eot/visualize.py --tag passive --lang en --sample 6
    python tools/eot/visualize.py --tag pf-balanced-en --lang en --pick slow --cohort short_turns
    python tools/eot/visualize.py --tag passive --lang en --scorer acoustic --id en__633_9__user_turn_008

Each turn is replayed through the plugin's own `TurnMachine` by `simulate.simulate`, so
the page shows the decisions the plugin takes on that stream, with the limits on
exactness that `simulate.py` documents (a passive recording replayed with preflight on is
approximate after the first flush). The page has four time-aligned panels:

- the audio, with the annotated silences, the transcript, and the events of the turn
  (flushes, preflights, the predicted and the annotated end of turn);
- the predictor's state;
- Gradium's four inactivity probabilities;
- the scores: the one the predictor reads and, with `--scorer acoustic`, the acoustic
  score and the Gradium-only score next to it.

The profile is the one the recording was made with (`collect.py --mode machine`), else
the balanced preset; `--preset` and `--set` override it.

The page is self-contained (no network access) and is written under `data/viz/`. It
embeds the turns' audio, which comes from the benchmark dataset: `--no-audio` leaves it
out.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import math
import random
import sys
import wave
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from common import (  # noqa: E402
    DATA_DIR,
    LANGUAGES,
    TOOLS_DIR,
    iter_rows,
    parse_overrides,
    read_records,
    turn_pcm,
    turn_profile,
)
from simulate import (  # noqa: E402
    DEFAULT_FLUSH_RTT,
    EAGERNESS,
    ScorerFactory,
    Trace,
    Turn,
    TurnScore,
    attach_acoustic,
    load_turns,
    score_turn,
    simulate,
)

from livekit.plugins.gradium.stt_v2 import acoustic  # noqa: E402
from livekit.plugins.gradium.stt_v2.machine import (  # noqa: E402
    EndOfSpeech,
    Final,
    Preflight,
    SendFlush,
    StartOfSpeech,
    TurnState,
)
from livekit.plugins.gradium.stt_v2.profiles import TurnProfile  # noqa: E402
from livekit.plugins.gradium.stt_v2.scorer import (  # noqa: E402
    FallbackScorer,
    LearnedScorer,
    Scorer,
    Weights,
    load_weights,
)
from livekit.plugins.gradium.stt_v2.signals import (  # noqa: E402
    Flushed,
    Signal,
    Step,
    Word,
    WordEnd,
)

TEMPLATE = TOOLS_DIR / "visualize.html"
OUT_DIR = DATA_DIR / "viz"
DATA_MARKER = "/*TURNS*/null"
ENVELOPE_SAMPLES = acoustic.SAMPLE_RATE // 100  # one min/max pair per 10 ms
PICKS = ("random", "slow", "cut", "wasted")


class RecordingScorer:
    """A scorer that keeps every score the predictor read, by step audio time.

    With `semantic`, a second scorer is fed the same calls and its scores are kept next
    to the first: the Gradium-only trees beside the fused ones.
    """

    def __init__(self, inner: Scorer, semantic: Scorer | None = None) -> None:
        self._inner = inner
        self._semantic = semantic
        self.fused: dict[float, float] = {}
        self.semantic: dict[float, float] = {}

    @property
    def name(self) -> str:
        return self._inner.name

    def reset(self) -> None:
        self._each("reset")

    def on_step(self, step: Step) -> float:
        score = self.fused[step.audio_time] = self._inner.on_step(step)
        if self._semantic is not None:
            self.semantic[step.audio_time] = self._semantic.on_step(step)
        return score

    def on_word(self, word: Word, audio_time: float) -> None:
        self._each("on_word", word, audio_time)

    def on_flush(self) -> None:
        self._each("on_flush")

    def on_turn_end(self) -> None:
        self._each("on_turn_end")

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        self._each("on_acoustic", score, audio_time)

    def _each(self, method: str, *args: Any) -> None:
        getattr(self._inner, method)(*args)
        if self._semantic is not None:
            getattr(self._semantic, method)(*args)


class Recorder:
    """`simulate` observer: the steps, words, state changes and actions of one replay."""

    def __init__(self) -> None:
        self.steps: list[tuple[float, tuple[float, ...], str]] = []
        self.words: list[dict[str, Any]] = []
        self.transitions: list[dict[str, Any]] = []
        self.actions: list[dict[str, Any]] = []

    def __call__(
        self, now: float, sig: Signal, prev: TurnState, new: TurnState, actions: Sequence[Any]
    ) -> None:
        if isinstance(sig, Step):
            self.steps.append((sig.audio_time, sig.probs, new.value))
        elif isinstance(sig, Word):
            self.words.append({"text": sig.text, "start": sig.start_time, "arrival": now})
        elif isinstance(sig, WordEnd) and self.words:
            self.words[-1]["end"] = sig.stop_time
        elif isinstance(sig, Flushed):
            self.actions.append({"t": now, "kind": "flushed", "text": f"flush {sig.flush_id}"})
        if prev is not new:
            self.transitions.append({"t": now, "from": prev.value, "to": new.value})
        for a in actions:
            if isinstance(a, SendFlush):
                self.actions.append({"t": now, "kind": "flush", "text": f"flush {a.flush_id}"})
            elif isinstance(a, StartOfSpeech):
                self.actions.append(
                    {"t": now, "kind": "start_of_speech", "text": f"from {a.start_time:.2f} s"}
                )
            elif isinstance(a, Preflight):
                self.actions.append({"t": now, "kind": "preflight", "text": a.text})
            elif isinstance(a, Final):
                self.actions.append({"t": now, "kind": "final", "text": a.text})
            elif isinstance(a, EndOfSpeech):
                self.actions.append(
                    {"t": now, "kind": "end_of_speech", "text": f"speech ended {a.end_time:.2f} s"}
                )


def replay(
    turn: Turn, profile: TurnProfile, kind: str, weights: Weights | None
) -> tuple[Trace, Recorder, RecordingScorer]:
    """One turn through the machine with fresh scorers, everything recorded."""
    if weights is None:
        scorer = RecordingScorer(FallbackScorer())
    elif kind == "acoustic":
        scorer = RecordingScorer(LearnedScorer(weights, acoustic=True), LearnedScorer(weights))
    else:
        scorer = RecordingScorer(LearnedScorer(weights))
    recorder = Recorder()
    trace = simulate(turn, profile, scorer, observer=recorder)
    return trace, recorder, scorer


def exactness(turn: Turn, profile: TurnProfile, trace: Trace) -> str:
    """How far the replay can be trusted, in the terms of `simulate.py`."""
    if turn.lockstep:
        if trace.diverged_at is None:
            return "Exact: the recording holds the flushes this profile sends."
        return (
            f"Exact until {trace.diverged_at:.2f} s, where this profile and the recording "
            "disagree on a flush."
        )
    if profile.preflight:
        return (
            "Approximate after the first flush: the recording is passive, so the steps "
            "after a flush are not those a flushed stream returns."
        )
    return "Exact up to the first end of turn (passive recording, preflight off)."


def summary(score: TurnScore, trace: Trace) -> dict[str, Any]:
    def ms(v: float) -> int | None:
        return None if math.isnan(v) else round(v * 1000)

    return {
        "decision_ms": ms(score.decision),
        "delivery_ms": ms(score.delivery),
        "never": score.never,
        "ended_early": score.ended_early,
        "holds": score.holds,
        "cut": score.cut,
        "speech_commits": score.speech_commits,
        "preflights": score.preflights,
        "wasted": score.wasted,
        "commits": len(trace.commits),
    }


def envelope(pcm: np.ndarray) -> dict[str, Any]:
    """Min and max of each 10 ms of audio, scaled to -127..127."""
    n = len(pcm) // ENVELOPE_SAMPLES
    frames = pcm[: n * ENVELOPE_SAMPLES].reshape(n, ENVELOPE_SAMPLES).astype(np.int32)
    scale = 127 / 32768
    return {
        "dt": ENVELOPE_SAMPLES / acoustic.SAMPLE_RATE,
        "min": np.round(frames.min(axis=1) * scale).astype(int).tolist(),
        "max": np.round(frames.max(axis=1) * scale).astype(int).tolist(),
    }


def wav_data_uri(pcm: np.ndarray) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(acoustic.SAMPLE_RATE)
        w.writeframes(pcm.astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_audio(tag: str, turns: Sequence[Turn]) -> dict[str, np.ndarray]:
    """The audio of `turns` as it was sent to Gradium, noise of the recording included."""
    out: dict[str, np.ndarray] = {}
    for lang in sorted({t.language for t in turns}):
        wanted = {t.id for t in turns if t.language == lang}
        records = {r["id"]: r["settings"].get("noise") for r in read_records(tag, [lang])}
        noise_spec = next(iter(records.values()), None)
        babble = None
        if noise_spec is not None and noise_spec["kind"] == "babble":
            from collect import babble_bed

            # babble is built from the turns not replayed, as when the recording was made
            babble = babble_bed(lang, set(records))
        for row in iter_rows(lang, ["id", "audio", "silence_spans"]):
            if row["id"] in wanted:
                out[row["id"]] = turn_pcm(row, noise_spec, babble)
                if len(out) == len(turns):
                    break
    return out


def turn_payload(
    turn: Turn,
    profile: TurnProfile,
    kind: str,
    weights: Weights | None,
    pcm: np.ndarray,
    *,
    flush_rtt: float,
    with_audio: bool,
) -> dict[str, Any]:
    trace, rec, scorer = replay(turn, profile, kind, weights)
    score = score_turn(turn, trace, profile, flush_rtt)
    times = [s[0] for s in rec.steps]
    return {
        "id": turn.id,
        "language": turn.language,
        "cohort": turn.cohort,
        "duration": max([len(pcm) / acoustic.SAMPLE_RATE, *times[-1:]]),
        "spans": turn.spans,
        "envelope": envelope(pcm),
        "audio": wav_data_uri(pcm) if with_audio else None,
        "steps": {
            "t": times,
            "p": [list(s[1]) for s in rec.steps],
            "state": [s[2] for s in rec.steps],
            # None during the profile's warm-up, when the predictor does not score
            "fused": [scorer.fused.get(t) for t in times],
            "semantic": [scorer.semantic.get(t) for t in times] if scorer.semantic else None,
        },
        "acoustic": [[t, s] for t, s in turn.acoustic] if kind == "acoustic" else None,
        "words": rec.words,
        "transitions": rec.transitions,
        "commits": [c[0] for c in trace.commits],
        "actions": rec.actions,
        "summary": summary(score, trace),
        "exactness": exactness(turn, profile, trace),
    }


def pick_turns(
    turns: list[Turn],
    args: argparse.Namespace,
    profile: TurnProfile,
    kind: str,
    weights: Weights | None,
) -> list[Turn]:
    """The turns to draw: those named with `--id`, else `--sample` of them by `--pick`."""
    if args.id:
        by_id = {t.id: t for t in turns}
        missing = [i for i in args.id if i not in by_id]
        if missing:
            raise SystemExit(f"not in data/raw/{args.tag}: {', '.join(missing)}")
        return [by_id[i] for i in args.id]
    if args.cohort:
        turns = [t for t in turns if t.cohort == args.cohort]
    if not turns:
        raise SystemExit("no turn matches --lang and --cohort")
    random.Random(args.seed).shuffle(turns)
    if args.pick == "random":
        return turns[: args.sample]
    factory = ScorerFactory(weights, acoustic=kind == "acoustic")
    scored = []
    for t in turns:
        trace = simulate(t, profile, factory(t, profile))
        scored.append((t, score_turn(t, trace, profile, args.flush_rtt)))
    if args.pick == "cut":
        keep = [t for t, s in scored if s.cut or s.speech_commits]
    elif args.pick == "wasted":
        keep = [t for t, s in scored if s.wasted]
    else:
        late = [(t, s.decision) for t, s in scored if s.eot and not math.isnan(s.decision)]
        keep = [t for t, _ in sorted(late, key=lambda e: -e[1])]
    if not keep:
        raise SystemExit(f"--pick {args.pick}: no such turn among the {len(turns)} replayed")
    return keep[: args.sample]


def resolve_profile(args: argparse.Namespace, kind: str, langs: Iterable[str]) -> TurnProfile:
    overrides = parse_overrides(args.set)
    if args.preset is None:
        first = next(read_records(args.tag, langs))
        recorded = first["settings"].get("profile")
        if first.get("mode") == "machine" and recorded:
            return dataclasses.replace(TurnProfile(**recorded), **overrides)
    profile: TurnProfile = turn_profile(kind, args.preset or "balanced", overrides)
    return profile


def render(payload: dict[str, Any]) -> str:
    template = TEMPLATE.read_text()
    if DATA_MARKER not in template:
        raise SystemExit(f"{TEMPLATE} has no {DATA_MARKER} marker")
    # "</" would end the script element the data sits in
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return template.replace(DATA_MARKER, data)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tag", default="passive", help="recording under data/raw")
    ap.add_argument("--lang", nargs="+", choices=LANGUAGES, default=["en"])
    ap.add_argument(
        "--scorer",
        choices=("learned", "acoustic", "fallback"),
        default="learned",
        help="acoustic: the learned scorer with its acoustic trees and presets",
    )
    ap.add_argument(
        "--preset", choices=EAGERNESS, help="default: the recorded profile, or balanced"
    )
    ap.add_argument("--set", action="append", default=[], metavar="KNOB=VALUE", help="repeatable")
    ap.add_argument("--id", nargs="+", help="turn ids to draw")
    ap.add_argument("--sample", type=int, default=6, help="turns to draw when no --id is given")
    ap.add_argument(
        "--pick",
        choices=PICKS,
        default="random",
        help="slow: latest end-of-turn decisions; cut: a false cut-off;\n"
        "wasted: a preflight followed by a resume (these replay every candidate turn)",
    )
    ap.add_argument("--cohort", help="only turns of this cohort (general, accented, short_turns)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flush-rtt", type=float, default=DEFAULT_FLUSH_RTT)
    ap.add_argument("--no-audio", action="store_true", help="draw the waveform, embed no sound")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    kind = args.scorer
    profile = resolve_profile(args, kind, args.lang)
    if kind != "fallback" and not profile.weights:
        kind = "fallback"  # the recorded profile ran the fallback
    weights = None if kind == "fallback" else load_weights("default")
    turns = load_turns(args.tag, args.lang)
    if kind == "acoustic":
        assert weights is not None
        attach_acoustic(turns, weights)
    chosen = pick_turns(turns, args, profile, kind, weights)
    audio = load_audio(args.tag, chosen)
    payload = {
        "tag": args.tag,
        "scorer": kind,
        "scorer_name": weights.name + ("+acoustic" if kind == "acoustic" else "")
        if weights is not None
        else FallbackScorer().name,
        "profile": dataclasses.asdict(profile),
        "flush_rtt": args.flush_rtt,
        "turns": [
            turn_payload(
                t,
                profile,
                kind,
                weights,
                audio[t.id],
                flush_rtt=args.flush_rtt,
                with_audio=not args.no_audio,
            )
            for t in chosen
        ],
    }
    picked = "ids" if args.id else args.pick
    out = args.out or OUT_DIR / f"{args.tag}-{kind}-{args.preset or 'default'}-{picked}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(payload))
    print(f"{len(chosen)} turns, {out.stat().st_size / 1e6:.1f} MB: {out}")


if __name__ == "__main__":
    main()
