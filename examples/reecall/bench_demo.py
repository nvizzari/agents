"""Replay the same public clips through Demo-Apps' Reecall server with real Gradium STT."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import time
import wave
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from scipy.signal import resample_poly
from voice_common.metrics import now_ms
from voice_common.server.engine import Session, Settings
from voice_common.server.testing import FakeTts, FakeWs, ScriptedLlm, StreamOf, chunk
from voice_common.turn_taking import classify_turn


class Llm(ScriptedLlm):
    def create(self, **kwargs):
        async def stream():
            await asyncio.sleep(0.2)
            yield chunk("OK.")

        return StreamOf(stream())


class Tts(FakeTts):
    async def send(self, message):
        if json.loads(message)["type"] == "text":
            await asyncio.sleep(0.09)
        await super().send(message)


class Probe(Session):
    async def open_tts(self):
        return Tts()

    def trace(self, name, *args, **fields):
        if name == "stt_flush":
            self.mark(fields["phase"])
        elif name == "stt_vad":
            self.mark(
                "verdict",
                verdict=classify_turn(self.stt.peek(), self.stt.inactivity_prob, self.language),
            )
        elif name == "stt_error":
            self.mark("error")

    def mark(self, kind, **fields):
        self.events.append({"kind": kind, "t": round(now_ms() - self.origin, 1), **fields})

    def draft(self, *args, **kwargs):
        self.mark("request", preflight=bool(kwargs.get("extra_user")))
        return super().draft(*args, **kwargs)

    def start_response(self, draft, **kwargs):
        turn = kwargs["turn"]
        words = re.findall(r"\w+", self.history[-1]["content"].casefold())
        self.mark(
            "commit",
            used=turn.preflight_used,
            draft=round(draft.started_at - self.origin, 1),
            final=round(turn.t["stt_final"] - self.origin, 1),
            speech_end=round(turn.t["speech_ended"] - self.origin, 1),
            suffix=bool(words and self.target and words[-1] == self.target[-1]),
        )
        super().start_response(draft, **kwargs)

    async def emit_metrics(self, turn, r, outcome):
        if outcome == "answered":
            self.mark("play")
        turn.emitted = True


async def replay(cfg, row, pcm):
    session = Probe(FakeWs(), cfg)
    session.language = session.stt.language = row["language"]
    session.target = re.findall(r"\w+", row["metadata"]["words"].casefold())
    session.events = []
    session.origin = now_ms()
    try:
        await session.stt.start()
        for _ in range(20):
            await session.on_audio(bytes(960))
            await asyncio.sleep(0.02)
        session.origin = now_ms()
        start = time.monotonic()
        limit = row["resume_ms"] + 400 if row["resume_ms"] else row["end_ms"] + 3050
        lag = 0
        for ms in range(0, limit, 20):
            await asyncio.sleep(max(0, start + ms / 1000 - time.monotonic()))
            lag = max(lag, (time.monotonic() - start) * 1000 - ms)
            await session.on_audio(pcm[ms * 48 : ms * 48 + 960].ljust(960, b"\0"))
            if session.decision and session.decision.done() and not session.decision.cancelled():
                session.decision.result()
            if any(e["kind"] == "play" for e in session.events):
                break
        if lag > 80 or any(e["kind"] in ("timeout", "error") for e in session.events):
            raise RuntimeError(f"Trial needs retry: {row['id']}, lag {lag:.1f} ms")
        return {
            "id": row["id"],
            "label": row["label"],
            "end": row["end_ms"],
            "resume": row["resume_ms"],
            "lag_ms": round(lag, 1),
            "events": session.events.copy(),
        }
    finally:
        if session.decision:
            session.decision.cancel()
            await asyncio.gather(session.decision, return_exceptions=True)
        await session.cancel_response("end of replay")
        await session.stt.close()


async def settings():
    load_dotenv(os.getenv("REECALL_ENV") or None)
    root = Path(os.environ["DEMO_APPS"])
    # The demo validates tool credentials on startup. No LLM, tool or TTS calls are made.
    os.environ.update(
        LLM_BASE_URL="http://127.0.0.1:9/v1",
        BRAVE_API_KEY="unused",
        FILLER="off",
        TOOL_HOLD_MIN_MS="0",
    )
    original = Settings.from_env("reecall", root / "reecall", root / "life-companion/agent.json")
    cfg = replace(original, llm=Llm(lambda _: []))
    await original.llm.close()
    return cfg


async def run(args):
    cfg = None if args.report else await settings()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    slots = asyncio.Semaphore(3)
    rows = [
        json.loads(line) for line in (args.root / "hf" / "manifest.jsonl").read_text().splitlines()
    ]

    async def job(row):
        if (
            row["metadata"]["source"] != "livekit/eot-bench-data"
            or Path(row["wav"]).resolve().parent != (args.root / "hf").resolve()
        ):
            raise ValueError("Only public benchmark clips are supported")
        with wave.open(row["wav"]) as wav:
            assert wav.getparams()[:3] == (1, 2, 16000)
            raw = wav.readframes(wav.getnframes())
        key = hashlib.sha256(
            raw + json.dumps([row, args.revision], sort_keys=True).encode()
        ).hexdigest()[:16]
        path = out / f"{row['id']}-{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        if cfg is None:
            raise RuntimeError(f"Missing trial {row['id']}")
        pcm = (
            resample_poly(np.frombuffer(raw, "<i2").astype(float), 3, 2)
            .clip(-32768, 32767)
            .astype("<i2")
            .tobytes()
        )
        async with slots, asyncio.timeout(20):
            r = await replay(cfg, row, pcm)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r))
            tmp.replace(path)
            print(
                r["id"],
                r["label"],
                [(e["kind"], round(e["t"] - r["end"])) for e in r["events"]],
                flush=True,
            )
            return r

    return await asyncio.gather(*(job(row) for row in rows[: args.limit]))


def report(rows):
    def event(row, kind):
        return next((e for e in row["events"] if e["kind"] == kind), None)

    def percentiles(values):
        return tuple(round(float(x)) for x in np.percentile(values, [50, 90])) if values else None

    ends = [r for r in rows if r["label"] == "end"]
    holds = [r for r in rows if r["label"] == "hold"]
    valid = [r for r in ends if (c := event(r, "commit")) and c["t"] >= r["end"]]
    commits = [event(r, "commit") for r in valid]
    early = sum(bool((c := event(r, "commit")) and c["t"] < r["resume"]) for r in holds)
    wrong = sum(bool(event(r, "play")) for r in holds)
    print(
        f"Valid ends {len(valid)}/{len(ends)}, early commits {early}/{len(holds)}, wrong starts {wrong}/{len(holds)}"
    )
    if not valid:
        return
    print("Times from annotation in ms, median and p90")
    for kind in ("sent", "flushed", "request", "commit", "play"):
        print(kind, percentiles([event(r, kind)["t"] - r["end"] for r in valid if event(r, kind)]))
    print("final", percentiles([event(r, "commit")["final"] - r["end"] for r in valid]))
    print("RMS end", percentiles([event(r, "commit")["speech_end"] - r["end"] for r in valid]))
    print("RMS end to commit", percentiles([c["t"] - c["speech_end"] for c in commits]))
    print("First verdict", dict(Counter(event(r, "verdict")["verdict"] for r in valid)))
    print("Last word matches", sum(c["suffix"] for c in commits))
    print("Draft reuse", dict(Counter(c["used"] for c in commits)))
    print("Reused draft lead", percentiles([c["t"] - c["draft"] for c in commits if c["used"]]))
    for reused in (True, False):
        print(
            f"Commit to audio (reused={reused})",
            percentiles(
                [
                    event(r, "play")["t"] - event(r, "commit")["t"]
                    for r in valid
                    if bool(event(r, "commit")["used"]) == reused and event(r, "play")
                ]
            ),
        )
    print(
        "No-draft estimate", percentiles([event(r, "commit")["t"] - r["end"] + 290 for r in valid])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("EVAL_DIR", "/tmp/reecall-eval"))
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/reecall-latency/runs"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--revision", default="4f23768-1")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    report(asyncio.run(run(args)))
