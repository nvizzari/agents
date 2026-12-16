"""Reecall with Gradium speech and LiveKit Cloud inference."""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import cast
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from voice_common.agent_config import load_agent_config
from voice_common.tools.base import CallContext
from voice_common.tools.catalogue import build_tools
from voice_common.turn_taking import is_backchannel

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
    llm,
)
from livekit.agents.vad import VAD
from livekit.plugins import gradium, silero

load_dotenv(os.getenv("REECALL_ENV") or None)
server = AgentServer()
config = load_agent_config(Path(os.environ["DEMO_APPS"]) / "life-companion/agent.json")
language = os.getenv("REECALL_LANGUAGE", config["default_language"])
persona = config["languages"][language]

profile = cast(gradium.SpeculativeFlushMode | None, os.getenv("REECALL_TURN_PROFILE"))
if profile is not None and profile not in ("padded_gated", "learned"):
    raise SystemExit("REECALL_TURN_PROFILE must be padded_gated or learned")

vad_mode = os.getenv("REECALL_VAD", "silero")
if vad_mode not in ("silero", "energy"):
    raise SystemExit("REECALL_VAD must be silero or energy")
vad_options = json.loads(os.getenv("REECALL_VAD_CONFIG", "{}"))
focus_options = json.loads(os.getenv("REECALL_FOCUS_CONFIG", "{}"))
if not isinstance(vad_options, dict) or not isinstance(focus_options, dict):
    raise SystemExit("VAD and focus configs must be JSON objects")
if vad_options and vad_mode != "energy":
    raise SystemExit("REECALL_VAD_CONFIG requires REECALL_VAD=energy")


@server.rtc_session(agent_name="reecall-bench")
async def entrypoint(ctx: JobContext) -> None:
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
    focus = gradium.UserFocus(**focus_options)

    def ignore_acknowledgement(text: str) -> bool:
        return session.agent_state == "speaking" and is_backchannel(text, language)

    handling = TurnHandlingOptions(interruption={"mode": "adaptive"})
    if profile:
        handling["turn_detection"] = inference.TurnDetector(version="v1", local_fallback=False)
        handling["endpointing"] = {"mode": "fixed", "min_delay": 0.72, "max_delay": 2.5}
        handling["interruption"] = {"mode": "adaptive", "min_words": 0}

    detector: VAD
    if vad_mode == "energy":
        detector = gradium.VAD(**vad_options)
    elif profile:
        detector = silero.VAD.load(min_speech_duration=0.05, min_silence_duration=0.48)
    else:
        detector = silero.VAD.load()

    voice = gradium.TTS(
        model_name="gradium-tts-beta-202611",
        voice_id=persona["voice"],
        warm_socket_ttl=float(os.getenv("WARM_SOCKET_TTL", "10")),
    )
    ctx.add_shutdown_callback(voice.aclose)
    session: AgentSession = AgentSession(
        stt=gradium.STT(
            backchannel_filter=ignore_acknowledgement if profile else None,
            speculative_flush=profile,
            extra_json_config={
                "language": language,
                "delay_in_frames": int(os.getenv("DELAY_IN_FRAMES", "6")),
            },
        ),
        vad=detector,
        llm=inference.LLM(os.getenv("LLM_MODEL", "google/gemma-4-31b-it")),
        tts=voice,
        turn_handling=handling,
    )
    focus.attach(session)
    tools: list[llm.Tool | llm.Toolset] = []
    for definition in catalogue.definitions():

        async def handler(raw_arguments: dict[str, object], _name: str = definition["name"]) -> str:
            result = await catalogue.run(
                _name,
                json.dumps(raw_arguments),
                CallContext(ctx.job.id, language, time.time() * 1000),
            )
            if _name == "end_call":
                session.shutdown(drain=True)
            return json.dumps(result, ensure_ascii=False)

        tools.append(
            llm.function_tool(
                handler, raw_schema={k: v for k, v in definition.items() if k != "type"}
            )
        )

    await session.start(agent=Agent(instructions=prompt, tools=tools), room=ctx.room)
    if focus.enabled and session.input.audio is not None:
        session.input.audio = focus.wrap(session.input.audio)
    session.say(persona["greeting"])


if __name__ == "__main__":
    cli.run_app(server)
