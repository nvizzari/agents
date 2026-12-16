"""Replay one caller utterance per fresh session using LiveKit's test audio devices."""

import argparse
import asyncio
import time
import wave
from pathlib import Path
from uuid import uuid4

from agent import create_call, persona

from livekit import rtc
from livekit.agents import ConversationItemAddedEvent, llm
from livekit.agents.utils import http_context
from tests.fake_io import FakeAudioInput, FakeAudioOutput


async def replay(path: Path) -> None:
    with wave.open(str(path)) as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or not wav.getnframes():
            raise ValueError("Expected a non-empty mono PCM16 WAV")
        rate = wav.getframerate()
        samples = rate // 50  # 20 ms microphone frames
        mic = FakeAudioInput()
        done = asyncio.Event()
        clock: dict[str, float] = {}
        session, agent, focus = create_call(uuid4().hex, replay_clock=clock)
        session.input.audio = focus.wrap(mic) if focus.enabled else mic
        session.output.audio = FakeAudioOutput(can_pause=True)

        @session.on("conversation_item_added")
        def received(event: ConversationItemAddedEvent) -> None:
            item = event.item
            if (
                isinstance(item, llm.ChatMessage)
                and item.role == "assistant"
                and "e2e_latency" in item.metrics
            ):
                done.set()

        async with session.tts, session.llm, session.stt, session:
            await session.start(agent=agent)
            await session.say(persona["greeting"])
            clock["wav_end"] = time.time() + wav.getnframes() / rate
            deadline = time.monotonic()
            while not done.is_set():
                # Keep the microphone running through silence so STT can finalize.
                pcm = wav.readframes(samples) or bytes(samples * 2)
                mic.push(rtc.AudioFrame(pcm, rate, 1, len(pcm) // 2))
                deadline += len(pcm) / (2 * rate)
                await asyncio.sleep(max(0, deadline - time.monotonic()))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    async with http_context.open():
        for _ in range(args.repeat):
            async with asyncio.timeout(90):  # Bound silent inputs and stalled providers.
                await replay(args.wav)


if __name__ == "__main__":
    asyncio.run(main())
