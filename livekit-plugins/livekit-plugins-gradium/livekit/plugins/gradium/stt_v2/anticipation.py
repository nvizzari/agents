"""End-of-turn anticipation: a score, at every step, that the turn ends within the next
few hundred milliseconds, read by the `anticipate` preset only.

The learned scorer (`scorer.py`) reads Gradium's inactivity probabilities, which rise
about 0.3 s after the caller's last sound: the model waits for evidence of silence. The
words lag by the model delay (0.8 s). So the earliest the `responsive` preset can flush
is about 0.4 s after the last sound. This module adds what the client knows at once, the
level of the audio it sends:

- `EnergyTrack` follows the audio of a connection, with the level definition of the
  acoustic trigger (`acoustic.AudioTail`: 10 ms frames, silent when 35 dB below the
  loudest frame of the last 10 s), and gives `ENERGY_FEATURES` at every 80 ms step
  boundary.
- `Anticipator` reads them next to the scorer's own features (`scorer.FeatureWindow`)
  and returns the probability that the annotated end of turn is at most `horizon`
  seconds after the step, from gradient-boosted trees stored in their own weights file
  (`weights/anticipate.json`), which only the `anticipate` preset loads.

The training tools (`tools/eot/train.py anticipate`) run this same code on the PCM the
plugin sends, so live and training features cannot drift. The features are frozen like
the scorer's: a feature that must compute differently gets a new name. No network I/O.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .scorer import FEATURES, FeatureWindow, _finite, _Forest, weights_path
from .signals import Step, Word

SAMPLE_RATE = 24000
_FRAME = 240  # 10 ms
_FRAMES_PER_STEP = 8  # one 80 ms Gradium step
_REFERENCE_FRAMES = 1000  # the loudest 10 ms frame of the last 10 s sets the level
_SILENCE_DB = 35.0
_MIN_REFERENCE_DB = -50.0
_HISTORY = 64  # frames of level kept: the longest window a feature reads
_LONG_SILENCE = 10  # frames: a silence this long ends a speech run
_MAX_SILENT_RUN = 100.0
_MAX_SPEECH_RUN = 1000.0

ENERGY_FEATURES: tuple[str, ...] = (
    "e_silrun",  # silent 10 ms frames in a row up to the step (capped at 100)
    "e_l80",  # mean level of the last 80 ms, dB relative to the reference
    "e_l160",
    "e_l320",
    "e_drop",  # level of the last 80 ms minus that of the 160 ms before
    "e_loud320",  # share of non-silent frames in the last 320 ms
    "e_max80",  # loudest frame of the last 80 ms, relative to the reference
    "e_speechrun",  # frames since the last silence of 100 ms or more ended (capped)
    "e_l640",
)

ANTICIPATION_FEATURES: tuple[str, ...] = FEATURES + ENERGY_FEATURES
"""Every feature an anticipation forest may read: the scorer's, then the energy ones."""

FORMAT_VERSION = 1
"""Layout of `weights/anticipate.json`."""

DEFAULT_ANTICIPATION_WEIGHTS = "anticipate"


@dataclass(frozen=True)
class EnergyStep:
    """`ENERGY_FEATURES` of the audio up to `time` (a step boundary)."""

    time: float
    values: tuple[float, ...]

    @property
    def silent_run(self) -> float:
        """Seconds of silence up to `time`."""
        return self.values[0] * _FRAME / SAMPLE_RATE


class EnergyTrack:
    """Level features of a connection's audio at each step boundary.

    Times are connection audio times (samples pushed / 24 kHz), the clock of
    `Step.audio_time`: create one per connection and push every sample sent.
    """

    def __init__(self) -> None:
        self._partial = np.zeros(0, dtype=np.int16)
        self._frames = 0
        self._loudest: deque[tuple[int, float]] = deque()  # sliding max, (frame, dB)
        self._rel: deque[float] = deque(maxlen=_HISTORY)
        self._silent: deque[bool] = deque(maxlen=_HISTORY)
        self._run = 0
        self._last_long = -1  # last frame at which a silence reached `_LONG_SILENCE`

    def push(self, pcm: bytes | memoryview | np.ndarray) -> list[EnergyStep]:
        """Append mono 24 kHz int16 audio; return one `EnergyStep` per step boundary
        crossed, in time order."""
        x: np.ndarray = pcm if isinstance(pcm, np.ndarray) else np.frombuffer(pcm, dtype=np.int16)
        data: np.ndarray = np.concatenate((self._partial, x)) if len(self._partial) else x
        n = len(data) // _FRAME
        self._partial = data[n * _FRAME :].copy()
        if n == 0:
            return []
        power = (data[: n * _FRAME].astype(np.float64) / 32768.0) ** 2
        levels = 10.0 * np.log10(power.reshape(n, _FRAME).mean(axis=1) + 1e-10)
        out: list[EnergyStep] = []
        for db in levels.tolist():
            self._on_frame(float(db))
            if self._frames % _FRAMES_PER_STEP == 0:
                out.append(self._features())
        return out

    def _on_frame(self, db: float) -> None:
        i = self._frames
        self._frames += 1
        loudest = self._loudest
        while loudest and loudest[-1][1] <= db:
            loudest.pop()
        loudest.append((i, db))
        if loudest[0][0] <= i - _REFERENCE_FRAMES:
            loudest.popleft()
        reference = loudest[0][1]
        silent = reference > _MIN_REFERENCE_DB and db < reference - _SILENCE_DB
        self._rel.append(db - reference)
        self._silent.append(silent)
        self._run = self._run + 1 if silent else 0
        if self._run >= _LONG_SILENCE:
            self._last_long = i

    def _features(self) -> EnergyStep:
        rel = list(self._rel)
        silent = list(self._silent)

        def mean(values: list[float]) -> float:
            return sum(values) / len(values) if values else 0.0

        k = self._frames
        before = rel[-24:-8] if len(rel) > 8 else []
        drop = mean(rel[-8:]) - mean(before) if before else 0.0
        speech_run = float(k - self._last_long) if self._last_long >= 0 else float(k)
        values = (
            min(float(self._run), _MAX_SILENT_RUN),
            mean(rel[-8:]),
            mean(rel[-16:]),
            mean(rel[-32:]),
            drop,
            1.0 - mean([float(s) for s in silent[-32:]]),
            max(rel[-8:]),
            min(speech_run, _MAX_SPEECH_RUN),
            mean(rel[-64:]),
        )
        return EnergyStep(time=k * _FRAME / SAMPLE_RATE, values=values)


_NO_ENERGY = (0.0, -100.0, -100.0, -100.0, 0.0, 0.0, -100.0, 0.0, -100.0)


@dataclass(frozen=True)
class AnticipationKnobs:
    """How the `anticipate` preset acts on the anticipation score. Seconds of audio."""

    flush_threshold: float
    """Score that arms the predictor: it flushes (enters EAGER) on the first step within
    `arm_window` whose audio has been silent for `flush_min_silence`."""
    arm_window: float
    """How long an anticipation stays armed."""
    flush_min_silence: float
    """Silence, by the audio level, needed on the step that flushes. A flush returns the
    words of the audio sent before it only: flushing on silence keeps the last word."""
    commit_threshold: float
    """Score needed, on the step that completes the flush reply, to end the turn there.
    Below it the turn stays EAGER and the preset's other knobs decide."""
    settle: float
    """Audio past the start of the silence the server must have processed, after the
    flush reply, before the reply counts as complete: Gradium sends a word only after
    processing 0.16 to 0.32 s of audio past its end."""
    resume_steps: int
    """Steps with sound after the flush point that mean the speaker went on."""
    max_flushes_per_turn: int

    def __post_init__(self) -> None:
        for name in ("flush_threshold", "commit_threshold"):
            v = getattr(self, name)
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {v!r}")
        for name in ("settle", "arm_window", "flush_min_silence"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} must be a non-negative number, got {v!r}")
        if self.flush_min_silence >= 0.6:
            raise ValueError(
                "flush_min_silence must be below 0.6 s, the silence after which a turn "
                f"heard only by its level is forgotten (got {self.flush_min_silence})"
            )
        if self.resume_steps < 1:
            raise ValueError(f"resume_steps must be at least 1, got {self.resume_steps}")
        if self.max_flushes_per_turn < 1:
            raise ValueError(
                f"max_flushes_per_turn must be at least 1, got {self.max_flushes_per_turn}"
            )


@dataclass(frozen=True)
class AnticipationWeights:
    """A validated `anticipate.json`: one forest, the knobs calibrated for it."""

    name: str
    model: str
    """Server model the probabilities were recorded with."""
    delay_in_frames: int
    horizon: float
    """Seconds: the label the forest was trained on is "the end of turn is at most this
    far after the step"."""
    knobs: AnticipationKnobs
    forest: _Forest
    meta: dict[str, Any]

    @classmethod
    def from_dict(cls, data: Any) -> AnticipationWeights:
        if not isinstance(data, dict):
            raise ValueError("anticipation weights must hold a JSON object")
        if data.get("format") != FORMAT_VERSION:
            raise ValueError(f"unsupported anticipation weights format {data.get('format')!r}")
        try:
            knobs = data["knobs"]
            return cls(
                name=str(data["name"]),
                model=str(data["model"]),
                delay_in_frames=int(data["delay_in_frames"]),
                horizon=_finite(data["horizon"]),
                knobs=AnticipationKnobs(
                    flush_threshold=float(knobs["flush_threshold"]),
                    arm_window=float(knobs["arm_window"]),
                    flush_min_silence=float(knobs["flush_min_silence"]),
                    commit_threshold=float(knobs["commit_threshold"]),
                    settle=float(knobs["settle"]),
                    resume_steps=int(knobs["resume_steps"]),
                    max_flushes_per_turn=int(knobs["max_flushes_per_turn"]),
                ),
                forest=_Forest(data["forest"], ANTICIPATION_FEATURES),
                meta={k: v for k, v in data.items() if k != "forest"},
            )
        except (KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"malformed anticipation weights: {e!r}") from e


@lru_cache(maxsize=4)
def _read(path: Path, mtime_ns: int) -> AnticipationWeights:
    with path.open("rb") as f:
        return AnticipationWeights.from_dict(json.load(f))


def load_anticipation_weights(
    weights: str | Path = DEFAULT_ANTICIPATION_WEIGHTS,
) -> AnticipationWeights:
    """Read and validate an anticipation weights file (a bundled name or a path).

    Raises:
        OSError: The file cannot be read.
        ValueError: The file is not a valid anticipation weights file.
    """
    path = weights_path(weights).resolve()
    return _read(path, path.stat().st_mtime_ns)


class Anticipator:
    """The anticipation score of a stream, step by step.

    Fed the same calls as the scorer (steps, words, flushes, turn ends), plus the energy
    features of the audio sent (`on_energy`, before the step they describe, as the
    plugin sends audio ahead of the steps it receives). A step whose features have not
    arrived reuses the last ones; before any, a placeholder no training step had.
    """

    def __init__(self, weights: AnticipationWeights) -> None:
        self._weights = weights
        self._window = FeatureWindow()
        self._energy: deque[EnergyStep] = deque(maxlen=64)
        self.last_energy: EnergyStep | None = None
        """The energy features the last step was scored with."""

    @property
    def weights(self) -> AnticipationWeights:
        return self._weights

    @property
    def knobs(self) -> AnticipationKnobs:
        return self._weights.knobs

    def reset(self) -> None:
        self._window.reset()
        self._energy.clear()
        self.last_energy = None

    def on_energy(self, energy: EnergyStep) -> None:
        self._energy.append(energy)

    def on_step(self, step: Step) -> float:
        vector = self._window.on_step(step)
        energy = self._energy_at(step.audio_time)
        self.last_energy = energy
        values = energy.values if energy is not None else _NO_ENERGY
        return self._weights.forest.predict(vector + list(values))

    def on_word(self, word: Word, audio_time: float) -> None:
        self._window.on_word(word, audio_time)

    def on_flush(self) -> None:
        self._window.on_flush()

    def on_turn_end(self) -> None:
        self._window.on_turn_end()

    def _energy_at(self, audio_time: float) -> EnergyStep | None:
        """The energy features at the step boundary `audio_time` (the server's clock
        drifts by up to a millisecond from the sample count)."""
        found = None
        while self._energy and self._energy[0].time <= audio_time + 0.004:
            found = self._energy.popleft()
        return found if found is not None else self.last_energy
