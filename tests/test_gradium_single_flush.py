"""One Gradium result can serve as both the preview and LiveKit's eventual final."""

import asyncio

import pytest

from examples.reecall.single_flush import SingleFlush
from livekit import rtc
from livekit.agents import stt
from livekit.agents.stt import SpeechEventType as Event

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]


class _GradiumStream:
    def __init__(self):
        self.events = asyncio.Queue()
        self.flushes = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def __aiter__(self):
        while True:
            yield await self.events.get()

    def push_frame(self, frame):
        pass

    def flush(self):
        self.flushes += 1

    def emit(self, text, kind=Event.FINAL_TRANSCRIPT):
        self.events.put_nowait(
            stt.SpeechEvent(type=kind, alternatives=[stt.SpeechData(language="en", text=text)])
        )


def _feed(stream, voiced, count):
    frame = rtc.AudioFrame((b"\x00\x04" if voiced else b"\x00\x00") * 320, 16000, 1, 320)
    for _ in range(count):
        stream.push_frame(frame)


def _preview(stream):
    _feed(stream, True, 5)
    _feed(stream, False, 15)


def _ignore(*args, **kwargs):
    pass


@pytest.mark.parametrize("confirm_first", [False, True])
async def test_quiet_pause_uses_one_flush_in_either_reply_order(confirm_first):
    source = _GradiumStream()
    async with SingleFlush(source, _ignore) as stream:
        events = aiter(stream)
        _feed(stream, False, 30)
        assert not source.flushes
        _preview(stream)
        if confirm_first:
            stream.flush()
        source.emit("good morning")
        preview = await anext(events)
        assert preview.type == Event.PREFLIGHT_TRANSCRIPT
        final = asyncio.create_task(anext(events))
        await asyncio.sleep(0.06)
        assert not final.done()
        if not confirm_first:
            await asyncio.sleep(0.04)
            assert not final.done()
            stream.flush()
        result = await final
        assert result.type == Event.FINAL_TRANSCRIPT
        assert result.alternatives == preview.alternatives
        assert source.flushes == 1


async def test_new_words_during_settling_replace_the_preview():
    source = _GradiumStream()
    async with SingleFlush(source, _ignore) as stream:
        events = aiter(stream)
        _preview(stream)
        stream.flush()
        source.emit("ship it")
        assert (await anext(events)).type == Event.PREFLIGHT_TRANSCRIPT
        await asyncio.sleep(0.05)
        source.emit("tomorrow", Event.INTERIM_TRANSCRIPT)
        assert (await anext(events)).type == Event.INTERIM_TRANSCRIPT
        assert source.flushes == 2
        await asyncio.sleep(0.1)
        source.emit("tomorrow")
        final = await anext(events)
        assert final.type == Event.FINAL_TRANSCRIPT
        assert final.alternatives[0].text == "ship it tomorrow"


async def test_resumption_before_reply_keeps_both_parts_without_a_stale_draft():
    source = _GradiumStream()
    async with SingleFlush(source, _ignore) as stream:
        _preview(stream)
        _feed(stream, True, 8)
        _feed(stream, False, 30)
        assert source.flushes == 1
        stream.flush()
        assert source.flushes == 2
        source.emit("one")
        source.emit("more")
        event = await anext(aiter(stream))
        assert event.type == Event.FINAL_TRANSCRIPT
        assert event.alternatives[0].text == "one more"


async def test_empty_preview_waits_for_confirmed_flush():
    source = _GradiumStream()
    async with SingleFlush(source, _ignore) as stream:
        _preview(stream)
        source.emit("")
        stream.flush()
        await asyncio.sleep(0)
        assert source.flushes == 2
        source.emit("stop")
        event = await anext(aiter(stream))
        assert event.type == Event.FINAL_TRANSCRIPT
        assert event.alternatives[0].text == "stop"


async def test_livekit_flush_before_quiet_period_disables_speculation():
    source = _GradiumStream()
    async with SingleFlush(source, _ignore) as stream:
        stream.flush()
        _preview(stream)
        assert source.flushes == 1
        source.emit("yes")
        event = await anext(aiter(stream))
        assert event.type == Event.FINAL_TRANSCRIPT
        assert event.alternatives[0].text == "yes"


@pytest.mark.parametrize("wait", [0.02, 0.1])
async def test_gated_draft_stays_private_until_livekit_asks(wait):
    source = _GradiumStream()
    async with SingleFlush(source, _ignore, gate_draft=True) as stream:
        _preview(stream)
        events = aiter(stream)
        source.emit("goodbye")
        waiting = asyncio.create_task(anext(events))
        await asyncio.sleep(wait)
        assert not waiting.done()
        stream.flush()
        result = await waiting
        if wait < 0.08:
            assert result.type == Event.PREFLIGHT_TRANSCRIPT
            result = await anext(events)
        assert result.type == Event.FINAL_TRANSCRIPT
        assert result.alternatives[0].text == "goodbye"
        assert source.flushes == 1


async def test_horizon_preview_requires_the_matching_stream_and_an_unbroken_history():
    from livekit.plugins import gradium

    class Predictor:
        threshold = 0.75

        def score(self, history, energy):
            return 0.9 if len(history) == 5 else 0

    recognizer = gradium.STT(api_key="test-key")
    source = _GradiumStream()

    def step(stream, index):
        recognizer.emit(
            "vad_step",
            gradium.VADStep(
                stream=stream,
                step_index=index,
                audio_duration=index * 0.08,
                inactivity={0.5: 0.9, 1: 0.8, 2: 0.4, 3: 0.2},
            ),
        )

    async with SingleFlush(
        source, _ignore, quiet_ms=100, predictor=Predictor(), recognizer=recognizer
    ) as stream:
        _preview(stream)
        for i in range(1, 8):
            step(object(), i)
        for i in (1, 2, 4, 5, 6, 7):
            step(source, i)
        assert not source.flushes
        step(source, 8)
        assert source.flushes == 1
        source.emit("done")
        assert (await anext(aiter(stream))).type == Event.PREFLIGHT_TRANSCRIPT
    step(source, 9)
    assert source.flushes == 1
