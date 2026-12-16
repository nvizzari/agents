# Reecall with LiveKit

This agent uses Gradium for speech recognition and synthesis, LiveKit Cloud
Inference for the language model, and the life-companion persona and tools
from Demo-Apps. It uses Silero for voice activity detection by default.

## Run the agent

Use Python 3.11 or later and install the Gradium and Silero plugins in the
LiveKit checkout's `.venv`. The launcher looks for the Demo-Apps checkout at
`../../Demo-Apps` relative to the LiveKit root. If you keep it elsewhere,
export `DEMO_APPS` with the path to the checkout. The agent needs its
`voice-common` package and `life-companion/agent.json`.

Set `GRADIUM_API_KEY`, `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`
in your environment or in `examples/reecall/.env`. To use another dotenv file,
set `REECALL_ENV` to its path. Web search requires `BRAVE_API_KEY`.

From `examples/reecall`, run `./run console` to talk to the agent locally.
To use a LiveKit room, run `./run dev` and dispatch `reecall-bench` to the room.

## Configure turn handling

Speculative flushing is off by default. To prepare transcripts early, choose
one of the [Gradium plugin's two modes](../../livekit-plugins/livekit-plugins-gradium/README.md).

```bash
REECALL_TURN_PROFILE=padded_gated ./run console
REECALL_TURN_PROFILE=learned ./run console
```

Both modes use LiveKit Cloud turn detection and filter short acknowledgements
while the agent speaks. LiveKit decides when the agent can start playing a reply.

Set `REECALL_VAD=energy` to use Gradium's energy detector. Pass constructor
options for `gradium.VAD` and `gradium.UserFocus` as JSON objects. User focus
is off by default.

```bash
REECALL_VAD=energy REECALL_VAD_CONFIG='{"min_silence_ms": 400}' \
  REECALL_FOCUS_CONFIG='{"enabled": true}' ./run console
```

`REECALL_LANGUAGE` selects the greeting and voice. `REECALL_TIMEZONE` sets the
time zone for the date in the prompt and defaults to UTC. `LLM_MODEL` selects
the LiveKit inference model. `DELAY_IN_FRAMES` sets the STT delay (default 6).
`WARM_SOCKET_TTL` sets how long to keep a TTS connection ready in seconds
(default 10). Set it to zero to disable socket warm-up.
