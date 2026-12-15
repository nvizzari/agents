"""Gradium voice agent on LiveKit Cloud. See the Gradium plugin README for setup."""

import asyncio
import logging
import os

from dotenv import load_dotenv

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    APIConnectOptions,
    JobContext,
    cli,
    inference,
    llm,
    room_io,
)
from livekit.plugins import gradium, silero

load_dotenv()
server = AgentServer()
logger = logging.getLogger(__name__)


async def warm_prefix(model: llm.LLM, context: llm.ChatContext, tools: list[llm.Tool]) -> None:
    # A provider may require a user message. Keep the synthetic suffix out of history.
    context.add_message(role="user", content="Hello")
    async with model.chat(
        chat_ctx=context,
        tools=tools,
        extra_kwargs={"max_completion_tokens": 1},
        conn_options=APIConnectOptions(max_retry=0, timeout=3),
    ) as stream:
        async for _ in stream:
            pass


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are a friendly voice assistant. Give concise spoken answers."
        )
        self._warm: asyncio.Task[None] | None = None

    async def on_enter(self) -> None:
        model = self.session.llm
        if os.getenv("WARM_PROMPT") == "1" and isinstance(model, llm.LLM):
            context = self.chat_ctx.copy()
            tools = llm.ToolContext(self.tools).flatten()

            async def run() -> None:
                try:
                    await asyncio.wait_for(warm_prefix(model, context, tools), timeout=4)
                except Exception:
                    logger.warning("Prompt warm-up failed", exc_info=True)

            self._warm = asyncio.create_task(run())
        self.session.say("Hello! How can I help you today?")

    async def on_exit(self) -> None:
        if self._warm:
            self._warm.cancel()
            await asyncio.gather(self._warm, return_exceptions=True)


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    caller = await ctx.wait_for_participant()
    focus = gradium.UserFocus(enabled=caller.attributes.get("user_focus") == "true")

    @ctx.room.on("participant_attributes_changed")
    def update_focus(changed: dict[str, str], participant: rtc.Participant) -> None:
        if participant.identity == caller.identity and "user_focus" in changed:
            focus.enabled = changed["user_focus"] == "true"

    voice = gradium.TTS(warm_socket_ttl=10)
    ctx.add_shutdown_callback(voice.aclose)
    session: AgentSession = AgentSession(
        stt=gradium.STT(extra_json_config={"delay_in_frames": 6}),
        vad=silero.VAD.load(),
        llm=inference.LLM("google/gemma-4-31b-it"),
        tts=voice,
        turn_handling={"interruption": {"mode": "adaptive"}},
    )
    focus.attach(session)
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            participant_identity=caller.identity,
            audio_input=room_io.AudioInputOptions(noise_cancellation=focus),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
