"""Reecall on LiveKit Cloud Inference with per-turn JSONL timings."""

import json
import os
import time
from collections.abc import AsyncIterable, AsyncIterator
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from turn_profiles import PROFILES
from voice_common.agent_config import load_agent_config
from voice_common.tools.base import CallContext
from voice_common.tools.catalogue import build_tools

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    ConversationItemAddedEvent,
    FlushSentinel,
    JobContext,
    ModelSettings,
    TurnHandlingOptions,
    cli,
    inference,
    llm,
)
from livekit.plugins import gradium, silero

load_dotenv(os.getenv("REECALL_ENV") or None)
server = AgentServer()
config = load_agent_config(Path(os.environ["DEMO_APPS"]) / "life-companion/agent.json")
language = os.getenv("REECALL_LANGUAGE", config["default_language"])
persona = config["languages"][language]
model = os.getenv("LLM_MODEL", "google/gemma-4-31b-it")
ttl = float(os.getenv("WARM_SOCKET_TTL", "10"))
delay = int(os.getenv("DELAY_IN_FRAMES", "6"))


profile_name = os.getenv("REECALL_TURN_PROFILE")
if profile_name and profile_name not in PROFILES:
    raise SystemExit(f"Unknown REECALL_TURN_PROFILE. Choose from {', '.join(PROFILES)}.")
profile = PROFILES[profile_name] if profile_name else None
early_flush = os.getenv("EARLY_FLUSH") == "1"
if profile and (early_flush or os.getenv("REECALL_VAD") or os.getenv("REECALL_VAD_CONFIG")):
    raise SystemExit(
        "Unset EARLY_FLUSH, REECALL_VAD and REECALL_VAD_CONFIG when using a turn profile."
    )
vad_mode = os.getenv("REECALL_VAD", "silero")
if vad_mode not in ("silero", "silero-300", "energy"):
    raise SystemExit("REECALL_VAD must be silero, silero-300 or energy")


vad_options = json.loads(os.getenv("REECALL_VAD_CONFIG", "{}"))
focus_options = json.loads(os.getenv("REECALL_FOCUS_CONFIG", "{}"))
if not isinstance(vad_options, dict) or not isinstance(focus_options, dict):
    raise SystemExit("VAD and focus configs must be JSON objects")
if vad_options and vad_mode != "energy":
    raise SystemExit("REECALL_VAD_CONFIG requires REECALL_VAD=energy")


def create_call(
    call_id: str, *, replay_clock: dict[str, float] | None = None
) -> tuple[AgentSession, Agent, gradium.UserFocus]:
    today = datetime.now(ZoneInfo(os.getenv("REECALL_TIMEZONE", "UTC")))
    prompt = config["instructions"].format(
        agent_name=persona["agent_name"],
        language_name=persona["name"],
        today=f"{today:%A} {today.day} {today:%B %Y}",
    )
    names = [
        name
        for name in config["server_tools"]
        if name != "web_search" or os.getenv("BRAVE_API_KEY")
    ]
    catalogue = build_tools({**config, "server_tools": names})
    if profile:
        detector = profile.make_vad()
    elif vad_mode == "energy":
        detector = gradium.VAD(**vad_options)
    elif vad_mode == "silero-300":
        detector = silero.VAD.load(min_speech_duration=0.1, min_silence_duration=0.3)
    else:
        detector = silero.VAD.load()
    focus = gradium.UserFocus(**focus_options)
    handling = (
        profile.handling() if profile else TurnHandlingOptions(interruption={"mode": "adaptive"})
    )
    predicate = (
        profile.backchannel_filter(language, lambda: session.agent_state == "speaking")
        if profile
        else None
    )
    if early_flush:
        handling["turn_detection"] = "vad"
        handling["endpointing"] = {"mode": "fixed", "min_delay": 0.3}
    session = AgentSession(
        stt=gradium.STT(
            backchannel_filter=predicate,
            speculative_flush=profile.speculative_flush if profile else None,
            extra_json_config={"language": language, "delay_in_frames": delay},
        ),
        vad=detector,
        llm=inference.LLM(model),
        tts=gradium.TTS(
            model_name="gradium-tts-beta-202611", voice_id=persona["voice"], warm_socket_ttl=ttl
        ),
        turn_handling=handling,
    )
    focus.attach(session)
    tools: list[llm.Tool] = []
    for definition in catalogue.definitions():

        async def handler(raw_arguments: dict[str, object], _name: str = definition["name"]) -> str:
            started = time.time()
            result = await catalogue.run(
                _name, json.dumps(raw_arguments), CallContext(call_id, language, time.time() * 1000)
            )
            spans.append((_name, started, time.time()))
            if _name == "end_call":
                session.shutdown(drain=True)
            return json.dumps(result, ensure_ascii=False)

        tools.append(
            llm.function_tool(
                handler, raw_schema={k: v for k, v in definition.items() if k != "type"}
            )
        )

    # Keep attempts separate so speculative calls and tool follow-ups can overlap.
    spans: list[tuple[str, float, float]] = []

    class TimedAgent(Agent):
        async def llm_node(
            self, chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
        ) -> AsyncIterator[llm.ChatChunk | str | FlushSentinel]:
            start = time.time()
            first = True
            async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
                if first and (
                    isinstance(chunk, str)
                    and chunk
                    or isinstance(chunk, llm.ChatChunk)
                    and chunk.has_response()
                ):
                    spans.append(("LLM", start, time.time()))
                    first = False
                yield chunk

        async def tts_node(
            self, text: AsyncIterable[str], model_settings: ModelSettings
        ) -> AsyncIterator[rtc.AudioFrame]:
            start = None

            async def tokens() -> AsyncIterator[str]:
                nonlocal start
                async for token in text:
                    if start is None:
                        start = time.time()
                    yield token

            first = True
            async for frame in Agent.default.tts_node(self, tokens(), model_settings):
                if first and start is not None:
                    spans.append(("TTS", start, time.time()))
                    first = False
                yield frame

    stopped = None
    pending: dict[str, float] | None = None
    turn = 0

    @session.on("conversation_item_added")
    def record(event: ConversationItemAddedEvent) -> None:
        nonlocal pending, turn, stopped
        item = event.item
        if not isinstance(item, llm.ChatMessage):
            return
        if item.role == "user":
            stopped = item.metrics.get("stopped_speaking_at")
            turn += 1
            pending = {
                f"{k}_ms": v * 1000
                for k, v in item.metrics.items()
                if k in ("transcription_delay", "end_of_turn_delay")
            }
        elif item.role == "assistant" and pending is not None and "e2e_latency" in item.metrics:
            fields = ("llm_node_ttft", "tts_node_ttfb", "e2e_latency")
            origin = (
                stopped
                if stopped is not None
                else item.metrics.get("started_speaking_at", item.created_at)
                - item.metrics["e2e_latency"]
            )
            row = {
                "spans": [
                    [name, (a - origin) * 1000, (b - origin) * 1000]
                    for name, a, b in spans
                    if b >= origin and a <= origin + item.metrics["e2e_latency"]
                ],
                "call": call_id,
                "vad": profile.vad if profile else vad_mode,
                "turn_profile": profile_name,
                "turn_settings": {**profile.settings(), "delay": delay} if profile else None,
                "vad_config": vad_options,
                "focus_config": focus_options,
                "early_flush": early_flush,
                "turn": turn,
                "language": language,
                "model": model,
                "delay_in_frames": delay,
                "warm_socket_ttl": ttl,
                "interrupted": item.interrupted,
                **pending,
                **{f"{k}_ms": v * 1000 for k, v in item.metrics.items() if k in fields},
            }
            if replay_clock and "wav_end" in replay_clock:
                offset = (origin - replay_clock["wav_end"]) * 1000
                row["wav_to_audio_ms"] = offset + row["e2e_latency_ms"]
                if "transcription_delay_ms" in pending:
                    row["wav_to_final_ms"] = offset + pending["transcription_delay_ms"]
            with Path(os.getenv("RESULTS", "turns.jsonl")).open("a") as out:
                print(json.dumps(row), file=out)
            print(json.dumps(row), flush=True)
            spans.clear()
            pending = None

    return session, TimedAgent(instructions=prompt, tools=tools), focus


@server.rtc_session(agent_name="reecall-bench")
async def entrypoint(ctx: JobContext) -> None:
    session, agent, focus = create_call(ctx.job.id)
    ctx.add_shutdown_callback(session.tts.aclose)
    await session.start(agent=agent, room=ctx.room)
    if focus.enabled and session.input.audio is not None:
        session.input.audio = focus.wrap(session.input.audio)
    session.say(persona["greeting"])


if __name__ == "__main__":
    cli.run_app(server)
