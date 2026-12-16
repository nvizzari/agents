"""Small real-time, paired STT and end-of-turn replay. See README for the score definitions."""

import argparse
import asyncio
import contextvars
import fcntl
import hashlib
import json
import logging
import math
import os
import random
import re
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from horizon_detector import HorizonDetector
from single_flush import SingleFlush
from turn_profiles import PROFILES as AGENT_PROFILES, Profile

from livekit import rtc
from livekit.agents import Agent, AgentSession, llm
from livekit.agents.utils import http_context
from livekit.plugins import gradium
from tests.fake_io import FakeAudioInput, FakeAudioOutput
from tests.fake_llm import FakeLLM
from tests.fake_tts import FakeTTS

# The learned detector uses the same VAD and endpointing delays as "balanced".
# Its turn detector is installed after the session's STT instance is available.
PROFILES = {**AGENT_PROFILES, "horizon": Profile(detector="vad")}
# These use the same Cloud detector and interruption settings as silero480.
SINGLE = {"single": 300, "single_model": 100, "single_padded": 300, "single_gated": 300}
PROFILES.update(dict.fromkeys(SINGLE, AGENT_PROFILES["silero480"]))

# A trial owns one Gradium STT stream. Speech generation uses local test doubles.
current = contextvars.ContextVar("trial", default=None)


class Trace(logging.Handler):
    def emit(self, record):
        add = current.get()
        if add is None:
            return
        if record.msg == "eot prediction":
            add("prediction", probability=record.probability, threshold=record.unlikely_threshold)
        elif record.msg == "Sending Gradium flush":
            add("wire_flush", purpose="preview" if record.speculative else "manual")
        elif record.msg == "Reusing Gradium speculative flush":
            add("reused_flush")
        elif record.levelno >= logging.WARNING:
            add("warning", message=str(record.msg)[:100])


def audio(row):
    with wave.open(row["wav"]) as wav:
        if wav.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Expected 16 kHz mono PCM16")
        return wav.readframes(wav.getnframes())


async def trial(
    row, p, vad, *, predictor=None, single_ms=None, padding=None, gate_draft=False, audit=False
):
    overlap = row["label"] in ("noise", "backchannel", "interrupt")
    events = []
    start = time.monotonic()

    def add(kind, **fields):
        events.append(dict(t=round((time.monotonic() - start) * 1000, 1), kind=kind, **fields))

    current.set(add)
    latest_request = None

    class Probe(Agent):
        async def stt_node(self, audio, model_settings):
            async for event in Agent.default.stt_node(self, audio, model_settings):
                if event.type.value in ("final_transcript", "preflight_transcript"):
                    add(event.type.value, chars=len(event.alternatives[0].text))
                if (
                    audit
                    and event.type.value == "interim_transcript"
                    and any(e["kind"] == "commit" for e in events)
                ):
                    add("late_word", chars=len(event.alternatives[0].text))
                yield event

        async def on_user_turn_completed(self, turn_ctx, new_message):
            target = re.findall(r"\w+", row.get("metadata", {}).get("words", "").casefold())
            actual = re.findall(r"\w+", (new_message.text_content or "").casefold())
            # Measure word edits locally without saving any transcript text.
            costs = list(range(len(actual) + 1))
            for i, word in enumerate(target, 1):
                prev, costs = costs, [i]
                for j, other in enumerate(actual, 1):
                    costs.append(min(prev[j] + 1, costs[-1] + 1, prev[j - 1] + (word != other)))
            add(
                "commit",
                words=len(target),
                edits=costs[-1],
                draft_matches=latest_request == new_message.text_content,
                chars=len(new_message.text_content or ""),
                suffix=bool(target and actual and actual[-1] == target[-1]),
            )

        async def llm_node(self, chat_ctx, tools, model_settings):
            nonlocal latest_request
            latest_request = next(
                (
                    item.text_content
                    for item in reversed(chat_ctx.items)
                    if getattr(item, "role", None) == "user"
                ),
                None,
            )
            add("request")
            await asyncio.sleep(0.2)
            yield "OK."

        async def tts_node(self, text, model_settings):
            async for _ in text:
                await asyncio.sleep(0.09)
                yield rtc.AudioFrame.create(16000, 1, 3200)
                break

    class Output(FakeAudioOutput):
        def pause(self):
            if not self._paused_at:
                add("pause")
            super().pause()

        def clear_buffer(self):
            if self._pushed_duration:
                add("cut")
            super().clear_buffer()

        def on_playback_started(self, *, created_at):
            add("play")
            super().on_playback_started(created_at=created_at)

    class STT(gradium.STT):
        def stream(self, **kw):
            stream = super().stream(**kw)
            if single_ms is not None:
                return SingleFlush(
                    stream,
                    add,
                    quiet_ms=single_ms,
                    predictor=predictor,
                    gate_draft=gate_draft,
                    recognizer=self,
                )
            flush = stream.flush

            def traced():
                add("flush")
                flush()

            stream.flush = traced
            return stream

    predicate = p.backchannel_filter(row["language"], lambda: session.agent_state == "speaking")
    config = {"language": row["language"], "delay_in_frames": p.delay}
    if padding is not None:
        config["additional_flush_frames"] = padding
    stt = STT(
        backchannel_filter=predicate,
        speculative_flush=p.speculative_flush,
        vad_bucket=None if single_ms is not None else 2,
        extra_json_config=config,
    )
    handling = p.handling()
    if predictor is not None and single_ms is None:
        handling["turn_detection"] = HorizonDetector(stt, predictor)
    session = AgentSession(
        stt=stt,
        vad=vad,
        llm=FakeLLM(),
        tts=FakeTTS(),
        aec_warmup_duration=None,
        turn_handling=handling,
    )
    session.input.audio = mic = FakeAudioInput()
    session.output.audio = Output(can_pause=True)
    session.on(
        "overlapping_speech",
        lambda e: add(
            "overlap", interrupt=e.is_interruption, ended=e.agent_ended, rtt=e.total_duration
        ),
    )
    session.on("user_state_changed", lambda e: add(e.new_state))
    session.on("error", lambda e: add("error", source=type(e.source).__name__))
    ctx = llm.ChatContext()
    for message in row.get("metadata", {}).get("messages", [])[-4:]:
        if message.get("content") and message["role"] in ("user", "assistant"):
            ctx.add_message(role=message["role"], content=message["content"])
    pcm = audio(row)
    deadline = (
        row["resume_ms"] + 400
        if row.get("resume_ms")
        else row["end_ms"] + (1750 if overlap else 3050)
    )

    async def agent_audio():
        for _ in range(8):
            yield rtc.AudioFrame.create(16000, 1, 16000)

    async with stt, session:
        await session.start(agent=Probe(instructions="Answer briefly.", chat_ctx=ctx))
        if overlap:
            speech = session.say(
                "Let me explain how this works.", audio=agent_audio(), allow_interruptions=True
            )
            async with asyncio.timeout(4):
                while not any(e["kind"] == "play" for e in events):
                    await asyncio.sleep(0.01)
        # Allow service handshakes and keep overlaps away from the first-second boundary.
        for _ in range(65 if overlap else 20):
            mic.push(0.02)
            await asyncio.sleep(0.02)
        start = time.monotonic()
        events[:] = [e for e in events if e["kind"] in ("error", "warning")]
        lag = 0
        # Extend only completed turns to catch words arriving after the first audio.
        extra_ms = 600 if audit and row["label"] == "end" else 0
        for ms in range(0, int(deadline + extra_ms), 20):
            await asyncio.sleep(max(0, start + ms / 1000 - time.monotonic()))
            lag = max(lag, (time.monotonic() - start) * 1000 - ms)
            mic.push(rtc.AudioFrame(pcm[ms * 32 : ms * 32 + 640].ljust(640, b"\0"), 16000, 1, 320))
            if overlap and speech.interrupted:
                break
            if not overlap:
                play = next((e["t"] for e in events if e["kind"] == "play"), None)
                if play is not None and (not extra_ms or ms >= play + extra_ms):
                    break
                if play is None and ms + 20 >= deadline:
                    break
        interrupted = overlap and speech.interrupted
        result = {
            "id": row["id"],
            "label": row["label"],
            "language": row["language"],
            "end": row["end_ms"],
            "resume": row.get("resume_ms"),
            "interrupted": interrupted,
            "lag_ms": round(lag, 2),
            "events": events.copy(),
        }
    return result


def report(completed, sort):
    """Report one row per profile, keeping failed turns in the denominators."""

    def first(row, kind):
        return next((e["t"] for e in row["events"] if e["kind"] == kind), math.inf)

    def percentile(values, q=50):
        return round(float(np.percentile(values, q))) if values else None

    def ratio(count, rows):
        return f"{count}/{len(rows)}" if rows else "-"

    results = []
    for name, rows in completed.items():
        ends = [r for r in rows if r["label"] == "end"]
        holds = [r for r in rows if r["label"] == "hold"]
        acks = [r for r in rows if r["label"] == "backchannel"]
        noises = [r for r in rows if r["label"] == "noise"]
        controls = [r for r in rows if r["label"] == "interrupt"]
        valid = [r for r in ends if r["end"] <= first(r, "commit") < math.inf]
        latencies = [first(r, "commit") - r["end"] for r in valid]
        stops = [
            first(r, "pause") for r in controls if r["interrupted"] and first(r, "pause") < math.inf
        ]
        mistakes = sum(first(r, "play") < math.inf for r in holds)

        def disrupted(group):
            return sum(r["interrupted"] or first(r, "pause") < math.inf for r in group)

        false_pauses = disrupted(acks) + disrupted(noises)
        keys = {
            "latency": percentile(latencies) if latencies else math.inf,
            "backchannel": false_pauses / (len(acks) + len(noises)) if acks or noises else math.inf,
            "wrong": mistakes / len(holds) if holds else math.inf,
        }
        suffix = sum(next(e["suffix"] for e in r["events"] if e["kind"] == "commit") for r in valid)
        # A flush can split a phrase even when its last word looks correct.
        # Audit mode extends observation by 600 ms past the first playback event.
        late = sum(
            any(
                e["kind"] in ("preflight_transcript", "final_transcript")
                and e["chars"]
                and e["t"] > first(r, "commit")
                for e in r["events"]
            )
            for r in valid
        )
        timeouts = sum(
            any(
                e["kind"] == "warning" and "prediction timed out" in e["message"]
                for e in r["events"]
            )
            for r in rows
        )
        results.append(
            (
                (keys[sort], keys["latency"], name),
                [
                    name,
                    percentile(latencies),
                    percentile(latencies, 90),
                    ratio(len(valid), ends),
                    ratio(suffix, ends),
                    ratio(late, ends),
                    ratio(sum(first(r, "commit") < r["resume"] for r in holds), holds),
                    ratio(mistakes, holds),
                    ratio(disrupted(acks), acks),
                    ratio(disrupted(noises), noises),
                    ratio(sum(r["interrupted"] for r in controls), controls),
                    percentile(stops),
                    timeouts,
                ],
            )
        )
    print(
        "profile  p50  p90  valid  suffix  late  early_commit  wrong_audio  ack  noise  detected  pause_ms  EOT_timeouts"
    )
    for _, values in sorted(results):
        print("  ".join(str(value) if value is not None else "-" for value in values))


def audit_report(completed):
    """Compare paired clips. A draft counts only if it matched the eventual commit."""

    def events(row, kind):
        return [event for event in row["events"] if event["kind"] == kind]

    def timing(row, kind):
        return next((e["t"] - row["end"] for e in events(row, kind)), None)

    def valid_ends(name):
        return {
            r["id"]: r
            for r in completed.get(name, [])
            if r["label"] == "end"
            and (commit := timing(r, "commit")) is not None
            and commit >= 0
            and timing(r, "play") is not None
        }

    def median(values):
        return round(float(np.median(values))) if values else "-"

    baseline = valid_ends("silero480")
    print(
        "profile  ends  audio_p50  audio_p90  early_flush  reused  corrections  "
        "drafts_kept  requests_end  requests_hold  late_words  edits/words"
    )
    for name in sorted(completed):
        ends = valid_ends(name)
        audio = [timing(r, "play") for r in ends.values()]
        holds = [r for r in completed[name] if r["label"] == "hold"]
        commits = [events(r, "commit")[0] for r in ends.values()]
        purposes = [e["purpose"] for r in ends.values() for e in events(r, "wire_flush")]
        kept = sum(
            len(events(r, "request")) == 1
            and events(r, "commit")[0]["draft_matches"]
            and timing(r, "final_transcript") is not None
            and timing(r, "request") < timing(r, "final_transcript")
            for r in ends.values()
        )
        print(
            name,
            len(ends),
            median(audio),
            round(float(np.percentile(audio, 90))) if audio else "-",
            purposes.count("preview"),
            sum(bool(events(r, "reused_flush")) for r in ends.values()),
            sum(
                any(e["purpose"] == "preview" for e in events(r, "wire_flush"))
                and any(e["purpose"] != "preview" for e in events(r, "wire_flush"))
                for r in ends.values()
            ),
            kept,
            sum(len(events(r, "request")) for r in ends.values()),
            sum(len(events(r, "request")) for r in holds),
            sum(bool(events(r, "late_word")) for r in ends.values()),
            f"{sum(c['edits'] for c in commits)}/{sum(c['words'] for c in commits)}",
            sep="  ",
        )
        common = baseline.keys() & ends.keys()
        if not common or name == "silero480":
            continue

        commit = [timing(baseline[k], "commit") - timing(ends[k], "commit") for k in common]
        play = [timing(baseline[k], "play") - timing(ends[k], "play") for k in common]
        edits = [
            events(ends[k], "commit")[0]["edits"] - events(baseline[k], "commit")[0]["edits"]
            for k in common
        ]
        print(
            f"  Paired with silero480 on {len(common)} ends. Median savings "
            f"{median(commit)} ms to commit, {median(play)} ms to audio. "
            f"Over 100 ms faster/slower {sum(d > 100 for d in play)}/{sum(d < -100 for d in play)}. "
            f"Fewer/more word edits {sum(d < 0 for d in edits)}/{sum(d > 0 for d in edits)}."
        )


async def run(args):
    load_dotenv(os.getenv("REECALL_ENV") or None)
    root = args.root
    cache = root / "runs"
    completed = defaultdict(list)
    jobs = []
    detectors = {}
    configs = {name: PROFILES[name].settings() for name in args.profiles}
    if args.audit:
        for config in configs.values():
            config["audit_ms"] = 600
    predictor = None
    for name in SINGLE.keys() & configs.keys():
        configs[name].update(quiet_ms=SINGLE[name], settle_ms=80, vad_bucket=None)
    for name in {"single_padded", "single_gated"} & configs.keys():
        configs[name]["additional_flush_frames"] = 4
    if "single_gated" in configs:
        configs["single_gated"]["gate_draft"] = True
    models = {"horizon", "single_model"}.intersection(args.profiles)
    if models:
        from horizons.predict import Predictor

        predictor = Predictor.load(args.horizon_model)
        if args.horizon_threshold is not None:
            predictor.threshold = args.horizon_threshold

        for name in models:
            configs[name].update(
                detector="horizon" if name == "horizon" else "v1",
                threshold=predictor.threshold,
                model_sha256=hashlib.sha256(args.horizon_model.read_bytes()).hexdigest(),
            )

    for name in args.profiles:
        p = PROFILES[name]
        for group in args.groups:
            rows = [
                json.loads(line)
                for line in (root / group / "manifest.jsonl").read_text().splitlines()
            ]
            for row in rows[: args.limit]:
                key = hashlib.sha256(
                    json.dumps([configs[name], row, args.revision], sort_keys=True).encode()
                    + audio(row)
                ).hexdigest()[:16]
                path = cache / f"{name}-{row['id']}-{key}.json"
                cached = json.loads(path.read_text()) if path.exists() else None
                if cached is None or cached["lag_ms"] > args.max_lag_ms:
                    jobs.append((name, p, row, path))
                elif args.report:
                    completed[name].append(cached)
    if args.report:
        if jobs:
            raise SystemExit(
                f"{len(jobs)} trials missing or delayed. Run the same command without --report first."
            )
        report(completed, args.sort)
        if args.audit:
            audit_report(completed)
        return
    cache.mkdir(parents=True, exist_ok=True)
    lock = (root / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for namespace in ("livekit.agents", "livekit.plugins.gradium"):
        logger = logging.getLogger(namespace)
        logger.addHandler(Trace())
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
    random.Random(42).shuffle(jobs)
    print(f"{len(jobs)} uncached trials", flush=True)
    slots = asyncio.Semaphore(args.workers)

    async def execute(name, p, row, path):
        async with slots:
            if (p.vad, p.silence, p.rms) not in detectors:
                detectors[p.vad, p.silence, p.rms] = p.make_vad()
            async with asyncio.timeout(24):
                r = await trial(
                    row,
                    p,
                    detectors[p.vad, p.silence, p.rms],
                    predictor=predictor if name in models else None,
                    single_ms=SINGLE.get(name),
                    padding=configs[name].get("additional_flush_frames"),
                    gate_draft=name == "single_gated",
                    audit=args.audit,
                )
            r.update(profile=name, settings=configs[name], revision=args.revision)
            if any(e["kind"] == "error" for e in r["events"]):
                print("provider error", name, r["id"], r["events"], flush=True)
                raise RuntimeError(f"Provider error on {name} {row['id']}")
            if r["lag_ms"] > args.max_lag_ms:
                raise RuntimeError(f"Replay fell behind on {r['id']}. Rerun with fewer workers.")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(r))
            tmp.replace(path)
            print(name, r["id"], r["label"], [(e["kind"], e["t"]) for e in r["events"]], flush=True)

    async with http_context.open():
        results = await asyncio.gather(*(execute(*job) for job in jobs), return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("EVAL_DIR", "/tmp/reecall-eval"))
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=["hf", "holdout", "overlap", "test"],
        default=["hf", "overlap"],
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=PROFILES,
        default=["cloud", "bounded", "both", "adaptive", "silero480"],
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Summarize the selected cached trials without calling any services.",
    )
    parser.add_argument(
        "--horizon-model", type=Path, help="Fitted model for the experimental horizon profile."
    )
    parser.add_argument(
        "--horizon-threshold", type=float, help="Override the model's decision threshold."
    )
    parser.add_argument("--sort", choices=["latency", "backchannel", "wrong"], default="latency")
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Check for late words through 600 ms after playback starts on completed turns.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--revision",
        default="2",
        help="Change this to invalidate cached trials after a code or service change.",
    )
    parser.add_argument(
        "--max-lag-ms",
        type=int,
        default=80,
        help="Reject trials exceeding this microphone scheduling delay.",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=8)
    args = parser.parse_args()
    uses_model = {"horizon", "single_model"}.intersection(args.profiles)
    if uses_model and not args.horizon_model:
        parser.error("horizon and single_model require --horizon-model")
    if args.horizon_threshold is not None and not uses_model:
        parser.error("--horizon-threshold requires horizon or single_model")
    if args.horizon_threshold is not None and not 0 < args.horizon_threshold < 1:
        parser.error("--horizon-threshold must be between 0 and 1")
    if args.max_lag_ms <= 0:
        parser.error("--max-lag-ms must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.groups = list(dict.fromkeys(args.groups))
    args.profiles = list(dict.fromkeys(args.profiles))
    asyncio.run(run(args))
