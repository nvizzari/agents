"""Contract checks for the experimental Reecall turn detector."""

from __future__ import annotations

import asyncio

import pytest

from examples.reecall.horizon_detector import HorizonDetector
from livekit import rtc
from livekit.agents.voice.turn import _StreamingTurnDetectorStream
from livekit.plugins import gradium

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


class _Score:
    threshold = 0.75

    def __init__(self) -> None:
        self.samples = []

    def score(self, history, energy):
        self.samples.append((history, energy))
        return history[-1][0] if len(history) == 5 else 0.0


def _step(stt, source, index, probability=0.9):
    # The model depends on horizon labels, not the order received.
    stt.emit(
        "vad_step",
        gradium.VADStep(
            stream=source,
            step_index=index,
            audio_duration=index * 0.08,
            inactivity={3: 0.2, 1: 0.7, 0.5: probability, 2: 0.4},
        ),
    )


async def test_horizon_detector_respects_window_order_and_cancels_on_resumption():
    stt = gradium.STT(api_key="test-key")
    score = _Score()
    stream = HorizonDetector(stt, score).stream()
    assert isinstance(stream, _StreamingTurnDetectorStream)
    source = object()
    try:
        # Split a window across two packets, then push longer than the feature window.
        for samples in (160, 160, 320 * 61):
            stream.push_audio(rtc.AudioFrame.create(16000, 1, samples))
        for i in range(1, 8):
            _step(stt, source, i)
        history, energy = score.samples[-1]
        assert history == [[0.9, 0.7, 0.4, 0.2]] * 5
        assert len(energy) == 60
        assert energy[-1] == pytest.approx(-90.309, abs=0.001)

        pending = stream.predict()
        assert not pending.done()
        stream.on_end_of_user_speech(42.0)
        verdict = await pending
        assert verdict.end_of_turn_probability == 0.9
        assert verdict.last_speaking_time == 42.0
        _step(stt, source, 8, 0.1)
        pending = stream.predict()
        stream.on_end_of_user_speech(44.0)
        assert not pending.done()
        stream.on_start_of_user_speech(44.1, new_turn=False)
        assert pending.cancelled()
        _step(stt, source, 9)
        assert pending.cancelled()
        _step(stt, source, 1)
        assert len(score.samples[-1][0]) == 1
        stream.flush()
        _step(stt, source, 2)
        assert score.samples[-1] == ([[0.9, 0.7, 0.4, 0.2]], [])
    finally:
        await stream.aclose()
    n = len(score.samples)
    _step(stt, source, 3)
    assert len(score.samples) == n


async def test_horizon_detector_waits_for_a_fresh_score_then_fails_closed():
    stt = gradium.STT(api_key="test-key")
    stream = HorizonDetector(stt, _Score()).stream()
    source = object()
    try:
        for i in range(1, 6):
            _step(stt, source, i, 0.1)
        pending = stream.predict()
        stream.on_end_of_user_speech(4.0)
        _step(stt, source, 6)
        assert (await pending).end_of_turn_probability == 0.9
        await asyncio.sleep(0.2)
        pending = stream.predict()
        stream.on_end_of_user_speech(5.0)
        assert not pending.done()
        assert (await pending).end_of_turn_probability == 0
    finally:
        await stream.aclose()
