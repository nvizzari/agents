"""Check VAD timing on private recordings, entirely offline."""

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import wave
from contextlib import aclosing
from pathlib import Path

from livekit import rtc
from livekit.agents import vad
from livekit.plugins import gradium, silero


async def measure(detector, pcm):
    events = []
    async with aclosing(detector.stream()) as stream:
        for i in range(0, len(pcm), 640):
            stream.push_frame(rtc.AudioFrame(pcm[i : i + 640].ljust(640, b"\0"), 16000, 1, 320))
        stream.end_input()
        async for event in stream:
            if event.type == vad.VADEventType.END_OF_SPEECH:
                events.append(("end", round(event.timestamp * 1000)))
            if (
                event.type == vad.VADEventType.INFERENCE_DONE
                and event.speaking
                and event.speech_duration >= 0.5
            ):
                if not events or events[-1][0] != "active":
                    events.append(("active", round(event.timestamp * 1000)))
    return events


async def main(root):
    os.umask(0o077)
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    detectors = {
        "silero-550": silero.VAD.load(),
        "silero-300": silero.VAD.load(min_silence_duration=0.3, min_speech_duration=0.1),
        "silero-400": silero.VAD.load(min_silence_duration=0.4, min_speech_duration=0.1),
        "responsive": silero.VAD.load(min_silence_duration=0.3, min_speech_duration=0.05),
        "energy": gradium.VAD(),
        "energy-100": gradium.VAD(rms_threshold=100, min_silence_ms=360),
    }
    cache = root / "vad"
    cache.mkdir(exist_ok=True)
    version = Path(__file__).read_bytes()
    for name, detector in detectors.items():
        stats = {"hold": [], "end": [], "backchannel": [], "interrupt": []}
        for row in rows:
            with wave.open(row["wav"]) as wav:
                pcm = wav.readframes(wav.getnframes())
            key = hashlib.sha256(pcm + version).hexdigest()[:16]
            path = cache / f"{name}-{key}.json"
            if not path.exists():
                events = await measure(detector, pcm)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(events))
                tmp.replace(path)
            events = json.loads(path.read_text())
            label = row["label"]
            end = row["end_ms"]
            if label == "end":
                # First EOS anywhere in the turn reveals premature segmentation too.
                value = next((t - end for kind, t in events if kind == "end"), None)
            elif label == "hold":
                value = any(kind == "end" and t < row["resume_ms"] for kind, t in events)
            else:
                value = any(kind == "active" and t <= end + 300 for kind, t in events)
            stats[label].append(value)
        ends = [t for t in stats["end"] if t is not None]
        print(
            name,
            "first EOS p50 (ms)",
            statistics.median(ends) if ends else None,
            "early",
            sum(t < 0 for t in ends),
            "missing",
            len(stats["end"]) - len(ends),
            "EOS before resume",
            sum(stats["hold"]),
            "500 ms speech gates",
            {k: f"{sum(stats[k])}/{len(stats[k])}" for k in ("backchannel", "interrupt")},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("EVAL_DIR", "/tmp/reecall-eval")) / "david"
    )
    asyncio.run(main(parser.parse_args().root))
