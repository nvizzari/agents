"""Record timed Gradium VAD steps on public LiveKit clips without sending manual flushes."""

import argparse
import asyncio
import base64
import fcntl
import hashlib
import json
import os
import random
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np
from dotenv import dotenv_values
from scipy.signal import resample_poly

ROOT = Path(os.getenv("EVAL_DIR", "/tmp/reecall-eval"))
CACHE = Path(os.getenv("HORIZON_CACHE", "/tmp/reecall-horizons"))
FORMAT = 1
PRE_MS = 400
TAIL_MS = 1600
SOURCE = "livekit/eot-bench-data"


def read_audio(row, directory):
    wav = Path(row["wav"]).resolve()
    if (
        row["metadata"]["source"] != SOURCE
        or wav.parent != directory.resolve()
        or wav.stem != row["id"]
    ):
        raise ValueError("Expected a public LiveKit benchmark clip")
    with wave.open(str(wav)) as src:
        if src.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Expected 16 kHz mono PCM16")
        samples = np.frombuffer(src.readframes(src.getnframes()), "<i2")
    audio = resample_poly(samples.astype(float), 3, 2).round().clip(-32768, 32767).astype("<i2")
    length_ms = 80 * ((row["end_ms"] + TAIL_MS + 79) // 80)
    pcm = np.zeros((PRE_MS + length_ms) * 24, dtype="<i2")
    available = min(len(audio), length_ms * 24)
    pcm[PRE_MS * 24 : PRE_MS * 24 + available] = audio[:available]
    return pcm


def samples(groups):
    for group in groups:
        directory = ROOT / group
        for line in (directory / "manifest.jsonl").read_text().splitlines():
            row = json.loads(line)
            pcm = read_audio(row, directory)
            fields = {k: row[k] for k in ("id", "label", "language", "end_ms", "resume_ms")}
            fields.update(source=SOURCE, group=group, format=FORMAT, delay_in_frames=6)
            key = hashlib.sha256(
                json.dumps(fields, sort_keys=True).encode() + pcm.tobytes()
            ).hexdigest()[:16]
            path = CACHE / "traces" / f"{row['id']}-{key}.json"
            yield fields, pcm, path


async def capture(session, key, meta, pcm):
    async with session.ws_connect(
        "wss://api.gradium.ai/api/speech/asr", headers={"x-api-key": key}
    ) as socket:
        await socket.send_json(
            {
                "type": "setup",
                "input_format": "pcm",
                "model_name": "default",
                "json_config": {"language": meta["language"], "delay_in_frames": 6},
            }
        )
        ready = await socket.receive_json(timeout=8)
        if ready["type"] != "ready":
            raise ValueError(f"Unexpected setup response: {ready['type']}")
        if (
            ready["sample_rate"] != 24000
            or ready["frame_size"] != 1920
            or ready["delay_in_frames"] != 6
        ):
            raise ValueError("Unexpected Gradium model configuration")
        rms = np.sqrt(np.mean(np.square(pcm[PRE_MS * 24 :].reshape(-1, 480).astype(float)), axis=1))
        data = dict(
            meta,
            model=ready["model_name"],
            steps=[],
            text_ms=[],
            energy_db=np.round(20 * np.log10(np.maximum(1, rms) / 32768), 2).tolist(),
            sent_ms=[],
        )
        origin = time.monotonic() + PRE_MS / 1000

        def now():
            return round((time.monotonic() - origin) * 1000, 2)

        async def receive():
            async for msg in socket:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    raise RuntimeError(f"Unexpected websocket message {msg.type}")
                value = msg.json()
                ms = now()
                if value["type"] == "step":
                    horizons = [item["horizon_s"] for item in value["vad"]]
                    if data.setdefault("horizons_s", horizons) != horizons:
                        raise ValueError("The VAD horizon order changed")
                    data["steps"].append(
                        {
                            "at_ms": ms,
                            "total_ms": round(value["total_duration_s"] * 1000, 2),
                            "index": value["step_idx"],
                            "p": [item["inactivity_prob"] for item in value["vad"]],
                        }
                    )
                elif value["type"] == "text":
                    data["text_ms"].append(ms)
                elif value["type"] == "error":
                    raise RuntimeError("Gradium returned an error during replay")
            raise RuntimeError("Socket closed before replay ended")

        reader = asyncio.create_task(receive())
        try:
            for i, chunk in enumerate(pcm.reshape(-1, 1920)):
                scheduled = (i + 1) * 80 - PRE_MS
                await asyncio.sleep(max(0, (scheduled - now()) / 1000))
                if reader.done():
                    await reader
                data["sent_ms"].append(now())
                await socket.send_json(
                    {"type": "audio", "audio": base64.b64encode(chunk.tobytes()).decode()}
                )
            if reader.done():
                await reader
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if not data["steps"] or data["steps"][-1]["at_ms"] < meta["end_ms"] + 1200:
            raise RuntimeError("Missing or late Gradium steps")
        data["lag_ms"] = round(
            max(t + PRE_MS - (i + 1) * 80 for i, t in enumerate(data["sent_ms"])), 2
        )
        if data["lag_ms"] > 40:
            raise RuntimeError("Audio replay fell behind")
        return data


async def main(args):
    (CACHE / "traces").mkdir(exist_ok=True, parents=True)
    lock = (CACHE / "capture.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = [item for item in samples(dict.fromkeys(args.groups)) if not item[-1].exists()]
    random.Random(12).shuffle(jobs)
    jobs = jobs[: args.limit]
    print(f"{len(jobs)} uncached clips", flush=True)
    if not jobs:
        return
    key = (
        os.getenv("GRADIUM_API_KEY")
        or dotenv_values(os.getenv("REECALL_ENV", Path.home() / ".bench"))["GRADIUM_API_KEY"]
    )
    slots = asyncio.Semaphore(args.workers)
    async with aiohttp.ClientSession() as session:

        async def execute(meta, pcm, path):
            async with slots:
                result = await asyncio.wait_for(capture(session, key, meta, pcm), timeout=23)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result))
                tmp.replace(path)
                print(meta["id"], len(result["steps"]), result["horizons_s"], flush=True)

        results = await asyncio.gather(*(execute(*job) for job in jobs), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--groups", nargs="+", choices=["hf", "holdout", "extra", "test"], default=["hf", "holdout"]
    )
    parser.add_argument("--workers", type=int, choices=range(1, 8), default=6)
    parser.add_argument("--limit", type=int)
    asyncio.run(main(parser.parse_args()))
