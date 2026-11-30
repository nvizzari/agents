"""Acoustic end-of-turn score: a frozen speech encoder and a linear head on the last 8 s.

The scorer reads Gradium's inactivity probabilities and word timing; it never hears the
audio. This module scores the audio itself, once per silence:

- `AudioTail` follows the audio sent on a connection. An energy trigger fires when the
  audio has been silent for `_SILENCE_FRAMES` (at an 80 ms step boundary), at most once
  per silence, and reports when the silence ends.
- `AcousticModel` runs the Whisper-tiny encoder (MIT), exported to int8 ONNX for an 8 s
  window, on the 8 s ending at the trigger, and a logistic head stored in the weights
  file turns the pooled embedding into a probability that the turn has ended. The
  probability reaches the scorer through `Scorer.on_acoustic`, as features `ac` and
  `ac_age` of its acoustic trees.

The log-mel front end is Whisper's (25 ms window, 10 ms hop, 80 Slaney mel bands up to
8 kHz, log10 with an 8-decade floor), computed in numpy directly at 24 kHz, the rate the
plugin sends to Gradium, so no resampler is needed: a 600-sample window at 24 kHz covers
the same 25 ms and 40 Hz bins as Whisper's 400 samples at 16 kHz, with the power scaled
by (400 / 600)^2 to the 16 kHz level.

The training tools (`tools/eot/`) run this same code on the PCM the plugin sends, so
live and training scores cannot drift. The trigger is part of what the head and trees
were trained on: changing what it computes needs a new `TRIGGER` version, which weights
files trained on the old one refuse. No network I/O; `onnxruntime` is an optional
dependency (`livekit-plugins-gradium[acoustic]`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import threading
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..log import logger

if TYPE_CHECKING:
    from .scorer import AcousticWeights

SAMPLE_RATE = 24000
WINDOW_SAMPLES = 8 * SAMPLE_RATE
"""Audio the encoder reads: the last 8 s, zero-padded at the start when shorter."""
ENCODER_FILE = Path(__file__).parent / "weights" / "whisper-tiny-encoder-8s-int8.onnx"
"""Whisper-tiny encoder for an 8 s window, int8, pooled to 768 values: the mean of the
last 2 s of encoder frames followed by the mean of the last 0.5 s. Produced by
`tools/eot/export_encoder.py`."""

TRIGGER = "energy-v1"
"""Version of the trigger below. Weights files name the version they were trained on."""
_FRAME = 240  # 10 ms
_STEP = 1920  # 80 ms, one Gradium step: the trigger fires on step boundaries
_REFERENCE_FRAMES = 1000  # the loudest 10 ms frame of the last 10 s sets the level
_SILENCE_DB = 35.0  # silent: this far below that level
_MIN_REFERENCE_DB = -50.0  # nothing is silent before the audio has been this loud
_SILENCE_FRAMES = 20  # 0.2 s of silence fires

_N_FFT = 600
_HOP = 240
_N_MELS = 80
_N_FRAMES = WINDOW_SAMPLES // _HOP
_POWER_SCALE = (400 / _N_FFT) ** 2


@dataclass(frozen=True)
class Silence:
    """The audio up to `time` has been silent long enough: score `audio`, its last 8 s."""

    time: float
    audio: np.ndarray


@dataclass(frozen=True)
class SilenceEnded:
    """The silence that fired ended: the audio made a sound up to `time`."""

    time: float


class AudioTail:
    """The last 8 s of a connection's audio and the energy trigger over it.

    Times are connection audio times (samples pushed / 24 kHz), the clock of
    `Step.audio_time`: create one per connection and push every sample sent.
    """

    def __init__(self) -> None:
        self._ring = np.zeros(WINDOW_SAMPLES, dtype=np.int16)
        self._samples = 0
        self._partial = np.zeros(0, dtype=np.int16)
        self._frames = 0
        self._loudest: deque[tuple[int, float]] = deque()  # sliding max, (frame, dB)
        self._run = 0  # silent frames in a row
        self._fired = False  # the current silence already fired

    def push(self, pcm: bytes | memoryview | np.ndarray) -> list[Silence | SilenceEnded]:
        """Append mono 24 kHz int16 audio; return the trigger's events, in time order."""
        x: np.ndarray = pcm if isinstance(pcm, np.ndarray) else np.frombuffer(pcm, dtype=np.int16)
        data: np.ndarray = np.concatenate((self._partial, x)) if len(self._partial) else x
        n = len(data) // _FRAME
        self._partial = data[n * _FRAME :].copy()
        if n == 0:
            return []
        power = (data[: n * _FRAME].astype(np.float64) / 32768.0) ** 2
        levels = 10.0 * np.log10(power.reshape(n, _FRAME).mean(axis=1) + 1e-10)
        events: list[Silence | SilenceEnded] = []
        for k, db in enumerate(levels.tolist()):
            # the ring advances with the trigger, one 10 ms frame at a time, so a window
            # holds the same audio however the caller chunks it
            self._append(data[k * _FRAME : (k + 1) * _FRAME])
            events.extend(self._on_frame(float(db)))
        return events

    def _append(self, x: np.ndarray) -> None:
        x = x[-WINDOW_SAMPLES:]
        start = self._samples % WINDOW_SAMPLES
        first = min(len(x), WINDOW_SAMPLES - start)
        self._ring[start : start + first] = x[:first]
        self._ring[: len(x) - first] = x[first:]
        self._samples += len(x)

    def _on_frame(self, db: float) -> list[Silence | SilenceEnded]:
        i = self._frames
        self._frames += 1
        loudest = self._loudest
        while loudest and loudest[-1][1] <= db:
            loudest.pop()
        loudest.append((i, db))
        if loudest[0][0] <= i - _REFERENCE_FRAMES:
            loudest.popleft()
        reference = loudest[0][1]
        end = (i + 1) * _FRAME
        if not (reference > _MIN_REFERENCE_DB and db < reference - _SILENCE_DB):
            fired, self._fired, self._run = self._fired, False, 0
            return [SilenceEnded(end / SAMPLE_RATE)] if fired else []
        self._run += 1
        if self._fired or self._run < _SILENCE_FRAMES or end % _STEP:
            return []
        self._fired = True
        return [Silence(end / SAMPLE_RATE, self._window(end))]

    def _window(self, end: int) -> np.ndarray:
        """The 8 s ending at sample `end`, the last sample in the ring."""
        assert end == self._samples
        out = np.zeros(WINDOW_SAMPLES, dtype=np.int16)
        have = min(end, WINDOW_SAMPLES)
        idx = np.arange(end - have, end) % WINDOW_SAMPLES
        out[WINDOW_SAMPLES - have :] = self._ring[idx]
        return out


# --- encoder ------------------------------------------------------------------------


def _hz_to_mel(f: np.ndarray | float) -> np.ndarray:
    # Slaney scale: linear below 1 kHz, logarithmic above
    f = np.asarray(f, dtype=np.float64)
    log_step = math.log(6.4) / 27.0
    return np.where(
        f < 1000.0, 3.0 * f / 200.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / log_step
    )


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    log_step = math.log(6.4) / 27.0
    return np.where(m < 15.0, 200.0 * m / 3.0, 1000.0 * np.exp(log_step * (m - 15.0)))


@lru_cache(maxsize=1)
def _mel_filters() -> np.ndarray:
    """(n_fft // 2 + 1, 80) Slaney-normalized triangular filters, 0 to 8 kHz."""
    fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2, _N_FFT // 2 + 1)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), _N_MELS + 2))
    widths = np.diff(edges)
    slopes = edges[None, :] - fft_freqs[:, None]
    filters = np.maximum(0.0, np.minimum(-slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:]))
    filters *= 2.0 / (edges[2:] - edges[:-2])
    return filters.astype(np.float32)


@lru_cache(maxsize=1)
def _hann() -> np.ndarray:
    n = np.arange(_N_FFT)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / _N_FFT)).astype(np.float32)


def log_mel(pcm: np.ndarray) -> np.ndarray:
    """Whisper's normalized log-mel of the last 8 s of 24 kHz int16 `pcm`, (1, 80, 800).
    Shorter audio is zero-padded at the start."""
    x = np.asarray(pcm[-WINDOW_SAMPLES:], dtype=np.float32) / 32768.0
    if len(x) < WINDOW_SAMPLES:
        x = np.concatenate((np.zeros(WINDOW_SAMPLES - len(x), np.float32), x))
    x = np.pad(x, _N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, _N_FFT)[::_HOP][:_N_FRAMES]
    power = np.abs(np.fft.rfft(frames * _hann(), axis=-1)) ** 2
    mel = (power.astype(np.float32) * _POWER_SCALE) @ _mel_filters()
    spec = np.log10(np.maximum(mel, 1e-10))
    spec = np.maximum(spec, spec.max() - 8.0)
    return ((spec + 4.0) / 4.0).T[None].astype(np.float32)


class Encoder:
    """The ONNX encoder: 8 s of audio in, pooled embedding out. Thread-safe."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self._input = session.get_inputs()[0].name

    def embed(self, pcm: np.ndarray) -> np.ndarray:
        """Embedding of the last 8 s of 24 kHz int16 `pcm`, shape (768,)."""
        (out,) = self._session.run(None, {self._input: log_mel(pcm)})
        return np.asarray(out, dtype=np.float64).reshape(-1)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def runtime_available() -> bool:
    """`onnxruntime` is installed (the `acoustic` extra)."""
    return importlib.util.find_spec("onnxruntime") is not None


def load_encoder(path: Path = ENCODER_FILE) -> Encoder:
    """Load the ONNX encoder on the CPU, one intra-op thread.

    Raises:
        ImportError: `onnxruntime` is not installed.
        Exception: The file is missing or not a model onnxruntime can run.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    return Encoder(session)


class AcousticModel:
    """The encoder and the head of one weight set: 8 s of audio in, a probability out."""

    def __init__(self, encoder: Encoder, weights: AcousticWeights) -> None:
        self._encoder = encoder
        self._coef = np.asarray(weights.head_coef, dtype=np.float64)
        self._intercept = weights.head_intercept

    def score(self, pcm: np.ndarray) -> float:
        z = float(self._coef @ self._encoder.embed(pcm)) + self._intercept
        return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z))))


_lock = threading.Lock()
_encoder: Encoder | None = None
_failure: str | None = None


def load_model(weights: AcousticWeights) -> AcousticModel | None:
    """The acoustic model for `weights`, or None when it cannot run here.

    The encoder is loaded once per process. It cannot run without `onnxruntime`, when its
    file does not load, or when the weights were trained on another encoder or trigger;
    the reason is logged once per process, at warning level unless the extra is simply
    not installed.
    """
    global _encoder, _failure
    with _lock:
        if _encoder is None and _failure is None:
            if not runtime_available():
                _failure = "not installed"
                logger.info("Gradium acoustic model off: install livekit-plugins-gradium[acoustic]")
            else:
                try:
                    _encoder = load_encoder()
                except Exception as e:
                    _failure = repr(e)
                    logger.warning("Gradium acoustic model failed to load: %r", e)
        encoder = _encoder
    if encoder is None:
        return None
    mismatch = _mismatch(weights)
    if mismatch:
        logger.warning("Gradium acoustic model off for these weights: %s", mismatch)
        return None
    return AcousticModel(encoder, weights)


@lru_cache(maxsize=1)
def _encoder_sha256() -> str:
    return file_sha256(ENCODER_FILE)


def _mismatch(weights: AcousticWeights) -> str | None:
    if weights.trigger != TRIGGER:
        return f"trained with trigger {weights.trigger!r}, this plugin runs {TRIGGER!r}"
    if weights.encoder_sha256 != _encoder_sha256():
        return "trained on another encoder file"
    if len(weights.head_coef) != 768:
        return f"head has {len(weights.head_coef)} coefficients, the encoder gives 768"
    return None
