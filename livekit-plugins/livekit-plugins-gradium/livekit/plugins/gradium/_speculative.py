"""One speculative Gradium flush per LiveKit turn, on the recognizer's own socket."""

from __future__ import annotations

import asyncio
import json
import math
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from importlib.resources import files
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from livekit import rtc

from .log import logger

SpeculativeFlushMode: TypeAlias = Literal["padded_gated", "learned"]

# The decoder sometimes sends the last word one step after its flush reply.
_SETTLE = 0.080
# Keep listening longer when Gradium has little evidence for a sustained pause.
_GUARD = 0.480
# A missing speculative reply must not swallow a LiveKit flush.
_ACK_TIMEOUT = 0.600


@lru_cache(maxsize=1)
def _model() -> tuple[NDArray[np.float64], float, float]:
    # Exported by examples/reecall/horizons/evaluate.py. Scaling is folded into the weights.
    data = json.loads(files(__package__).joinpath("_horizons.json").read_bytes())
    return np.asarray(data["weights"], dtype=float), data["bias"], data["threshold"]


def _score(history: deque[list[float]], energy: deque[float]) -> float:
    """Score only the completed audio windows available when the step arrived."""
    if len(history) < 5 or len(energy) < 10:
        return 0.0
    p = np.asarray(history, dtype=float)
    values = list(p[-1])
    for length in range(2, 6):
        w = p[-length:]
        values.extend(w.min(axis=0))
        values.extend(w.max(axis=0))
        values.extend(w.mean(axis=0))
        values.extend((w[-1] - w[0]) / (length - 1))
    values.extend(p[-1, 0] - p[-1, 1:])
    db = np.clip(np.asarray(energy), -54, -15)
    for width in (4, 8, 16, 24):
        recent = db[-width:]
        values.extend((recent.mean(), recent.max(), np.mean(recent < -42)))
    values.extend((db.max() - db[-4:].mean(), db[-10:-5].mean() - db[-5:].mean()))
    weights, bias, _ = _model()
    logit = float(weights @ values) + bias
    return 1 / (1 + math.exp(-max(-40, min(40, logit))))


class Speculation:
    """Coordinate microphone input, flush replies and LiveKit's request for a final.

    The recognizer owns the words throughout. Aborting a preview leaves that buffer
    intact for a normal flush, including any words withheld by the backchannel filter.
    """

    def __init__(
        self,
        mode: SpeculativeFlushMode,
        *,
        start: Callable[[], int],
        fallback: Callable[[], None],
    ) -> None:
        self.mode = mode
        self._start = start
        self._fallback = fallback
        self._pcm = bytearray()
        self._energy: deque[float] = deque(maxlen=60)
        self._history: deque[list[float]] = deque(maxlen=5)
        self._timer: asyncio.TimerHandle | None = None
        self.reset()

    def reset(self) -> None:
        self._clear_preview()
        self._pcm.clear()
        self._energy.clear()
        self._history.clear()
        self._index: int | None = None
        self._armed = self._attempted = False
        self._voiced = self._quiet = 0
        self._inactivity = 0.0

    def _clear_preview(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.flush_id: int | None = None
        self._confirmed_at: float | None = None
        self._ready_at = 0.0
        self._preview: Callable[[], None] | None = None
        self._finalize: Callable[[], None] | None = None

    def invalidate(self) -> None:
        """Fall back exactly once if LiveKit is already waiting for this reply."""
        confirmed = self._confirmed_at is not None
        self._clear_preview()
        if confirmed:
            self._fallback()

    def audio(self, frame: rtc.AudioFrame) -> None:
        # Audio packet sizes vary, including packets ending halfway through a window.
        size = frame.sample_rate // 50 * 2
        if size <= 0 or frame.sample_rate % 50 or frame.num_channels != 1:
            self.invalidate()
            self._attempted = True
            return
        self._pcm.extend(frame.data.cast("B"))
        while len(self._pcm) >= size:
            x = np.frombuffer(self._pcm[:size], dtype="<i2").astype(float)
            del self._pcm[:size]
            rms = math.sqrt(float(x @ x) / len(x))
            db = 20 * math.log10(max(1, rms) / 32768)
            self._energy.append(db)
            active = db > -42 if self.mode == "learned" else rms > 300
            self._voiced = self._voiced + 1 if active else 0
            self._armed |= self._voiced >= 5
            self._quiet = 0 if active else self._quiet + 1
            if active:
                self._inactivity = 0.0
                if self.flush_id is not None:
                    self.invalidate()
        if self.mode == "padded_gated" and self._armed and self._quiet >= 15:
            self._consider()

    def step(self, index: int, inactivity: dict[float, float]) -> None:
        if self._index is not None and index != self._index + 1:
            self._history.clear()
            self.invalidate()
        self._index = index
        if self.mode == "padded_gated":
            self._inactivity = inactivity.get(3, 0.0)
            if self._confirmed_at is not None and self._finalize is not None:
                self._schedule()
            return
        try:
            self._history.append([inactivity[h] for h in (0.5, 1, 2, 3)])
        except KeyError:
            self._history.clear()
            self.invalidate()
            return
        if self._armed and not self._attempted and self._quiet >= 5:
            if _score(self._history, self._energy) >= _model()[2]:
                self._consider()

    def _consider(self) -> None:
        if not self._attempted:
            self._attempted = True
            self.flush_id = self._start()

    def word(self) -> None:
        # Words before the ack belong to the flush. Later words supersede the draft.
        if self._finalize is not None:
            self.invalidate()

    def confirm(self) -> bool:
        """Return whether the speculative flush can answer LiveKit's request."""
        if self.flush_id is None:
            return False
        if self._confirmed_at is not None:
            self.invalidate()
            return False
        loop = asyncio.get_running_loop()
        self._confirmed_at = loop.time()
        if self._finalize is None:
            self._timer = loop.call_later(_ACK_TIMEOUT, self.invalidate)
        else:
            self._schedule()
        return True

    def acknowledged(self, *, preview: Callable[[], None], finalize: Callable[[], None]) -> None:
        if self._finalize is not None:
            return
        self._ready_at = asyncio.get_running_loop().time() + _SETTLE
        self._finalize = finalize
        if self.mode == "learned":
            preview()
        else:
            self._preview = preview
        if self._confirmed_at is not None:
            self._schedule()

    def _schedule(self) -> None:
        assert self._confirmed_at is not None
        loop = asyncio.get_running_loop()
        if self._timer is not None:
            self._timer.cancel()
        deadline = self._ready_at
        if self.mode == "padded_gated" and self._inactivity < 0.70:
            deadline = max(deadline, self._confirmed_at + _GUARD)
        if deadline <= loop.time():
            self._finish()
        else:
            if self._preview is not None:
                self._preview()
                self._preview = None
            self._timer = loop.call_at(deadline, self._finish)

    def _finish(self) -> None:
        finalize = self._finalize
        self.reset()
        if finalize is not None:
            logger.debug("Reusing Gradium speculative flush")
            finalize()
