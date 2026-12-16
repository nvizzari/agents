"""Experimental streaming LiveKit turn detector using the same socket as Gradium STT."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from livekit import rtc
from livekit.agents import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions, LanguageCode, llm
from livekit.agents.voice.turn import TurnDetectionEvent
from livekit.plugins import gradium

if TYPE_CHECKING:
    from horizons.predict import Predictor


class HorizonDetector:
    """Pair one detector with the Gradium STT instance of one AgentSession."""

    model = "gradium-horizons"
    provider = "local"

    def __init__(self, stt: gradium.STT, predictor: Predictor) -> None:
        self.stt = stt
        self.predictor = predictor

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> HorizonStream:
        return HorizonStream(self.stt, self.predictor)


class HorizonStream:
    model = HorizonDetector.model
    provider = HorizonDetector.provider
    is_fallback = False
    prediction_timeout = 0.4

    def __init__(self, stt: gradium.STT, predictor: Predictor) -> None:
        self._stt = stt
        self._predictor = predictor
        self._history: deque[list[float]] = deque(maxlen=5)
        self._energy: deque[float] = deque(maxlen=60)
        self._pcm = bytearray()
        self._pending: asyncio.Future[TurnDetectionEvent] | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._last: gradium.VADStep | None = None
        self._ended_at: float | None = None
        self._score = 0.0
        self._received = 0.0
        stt.on("vad_step", self._observe)

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        # Keep only completed windows. A packet can span several 20 ms windows.
        if frame.num_channels != 1 or frame.sample_rate <= 0 or frame.sample_rate % 50:
            raise ValueError("Expected mono input with a whole number of samples in 20 ms")
        size = frame.sample_rate // 50 * 2
        self._pcm.extend(frame.data.cast("B"))
        while len(self._pcm) >= size:
            x = np.frombuffer(self._pcm[:size], dtype="<i2").astype(float)
            del self._pcm[:size]
            rms = math.sqrt(float(x @ x) / len(x))
            self._energy.append(20 * math.log10(max(1, rms) / 32768))

    def _observe(self, step: gradium.VADStep) -> None:
        if self._last and (
            step.stream is not self._last.stream or step.step_index != self._last.step_index + 1
        ):
            self._history.clear()
        self._last = step
        try:
            self._history.append([step.inactivity[h] for h in (0.5, 1, 2, 3)])
        except KeyError:
            self._history.clear()
            self._score = 0.0
            return
        self._received = asyncio.get_running_loop().time()
        self._score = self._predictor.score(list(self._history), list(self._energy))
        if self._ended_at is not None and self._score >= self._predictor.threshold:
            self._resolve()

    def predict(
        self, chat_ctx: llm.ChatContext | None = None
    ) -> asyncio.Future[TurnDetectionEvent]:
        # LiveKit asks after 200 ms of raw silence and cancels if speech resumes.
        self.cancel_inference()
        self._pending = asyncio.get_running_loop().create_future()
        return self._pending

    def on_end_of_user_speech(self, ended_at: float) -> None:
        if self._pending is None or self._pending.done():
            return
        self._ended_at = ended_at
        if (
            asyncio.get_running_loop().time() - self._received <= 0.16
            and self._score >= self._predictor.threshold
        ):
            self._resolve()
        else:
            # Give a low score up to two more model steps to cross the threshold.
            self._timer = asyncio.get_running_loop().call_later(0.16, self._resolve)

    def _resolve(self) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self._pending is not None and not self._pending.done() and self._ended_at is not None:
            self._pending.set_result(
                TurnDetectionEvent(
                    type="eot_prediction",
                    end_of_turn_probability=self._score
                    if asyncio.get_running_loop().time() - self._received <= 0.16
                    else 0.0,
                    last_speaking_time=self._ended_at,
                )
            )

    def cancel_inference(self, *, timed_out: bool = False) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None
        self._ended_at = None

    def flush(self, reason: str | None = None) -> None:
        self.cancel_inference()
        self._history.clear()
        self._energy.clear()
        self._pcm.clear()
        self._last = None
        self._score = 0.0
        self._received = 0.0

    async def unlikely_threshold(self, language: LanguageCode | None) -> float:
        return self._predictor.threshold

    async def backchannel_threshold(self, language: LanguageCode | None) -> None:
        return None

    async def supports_language(self, language: LanguageCode | None) -> bool:
        return True

    def on_start_of_user_speech(self, started_at: float, *, new_turn: bool) -> None:
        self.cancel_inference()

    def on_start_of_agent_speech(self, started_at: float) -> None:
        pass

    def on_end_of_agent_speech(self, ended_at: float) -> None:
        pass

    def end_input(self) -> None:
        self.cancel_inference()

    async def aclose(self) -> None:
        self._stt.off("vad_step", self._observe)
        self.flush()
