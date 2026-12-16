"""Reecall energy thresholds, stream boundaries and input framing."""

import pytest

from livekit import rtc
from livekit.agents.vad import VADEventType as Event
from livekit.plugins import gradium

pytestmark = pytest.mark.unit


def pcm(level: int, ms: int, rate: int = 16000) -> rtc.AudioFrame:
    n = rate * ms // 1000
    return rtc.AudioFrame(level.to_bytes(2, "little", signed=True) * n, rate, 1, n)


@pytest.mark.parametrize("rate", [16000, 24000, 48000])
async def test_energy_windows(rate):
    stream = gradium.VAD().stream()
    for level, ms in [(300, 20), (-301, 7), (-301, 93), (0, 280), (500, 20), (0, 300)]:
        stream.push_frame(pcm(level, ms, rate))
    stream.end_input()
    events = [ev async for ev in stream]
    await stream.aclose()
    start, end = [ev for ev in events if ev.type != Event.INFERENCE_DONE]
    assert len(events) == 36 + 2
    assert start.type == Event.START_OF_SPEECH and start.speaking
    assert start.samples_index == rate * 120 // 1000
    assert start.speech_duration == 0.1
    assert end.type == Event.END_OF_SPEECH and not end.speaking
    assert end.silence_duration == 0.3 and end.speech_duration == 0.4
    assert end.samples_index == rate * 720 // 1000
    assert len(end.frames) == 35


async def test_energy_flush_discards_partial_windows_and_speech():
    stream = gradium.VAD().stream()
    stream.push_frame(pcm(900, 110))
    stream.flush()
    stream.push_frame(pcm(301, 90))
    stream.push_frame(pcm(0, 320))
    stream.end_input()
    events = [ev.type async for ev in stream if ev.type != Event.INFERENCE_DONE]
    await stream.aclose()
    assert events == [Event.START_OF_SPEECH]


async def test_custom_detector_rounds_up_to_whole_windows():
    detector = gradium.VAD(rms_threshold=500, window_ms=10, min_speech_ms=21, min_silence_ms=35)
    assert detector.capabilities.update_interval == 0.01
    stream = detector.stream()
    stream.push_frame(pcm(500, 30))
    stream.push_frame(pcm(501, 30))
    stream.push_frame(pcm(0, 40))
    stream.end_input()
    events = [ev async for ev in stream if ev.type != Event.INFERENCE_DONE]
    await stream.aclose()
    assert [(ev.type, ev.timestamp) for ev in events] == [
        (Event.START_OF_SPEECH, 0.06),
        (Event.END_OF_SPEECH, 0.1),
    ]
    assert events[1].speech_duration == 0.03
    assert events[1].silence_duration == 0.04


@pytest.mark.parametrize("option", ["window_ms", "min_speech_ms", "min_silence_ms"])
def test_invalid_vad_timing(option):
    with pytest.raises(ValueError, match=option):
        gradium.VAD(**{option: 0})
