# Reecall with LiveKit

This example uses the same life-companion prompt, language-specific greeting and voice as reecall.
Gradium handles streaming STT and TTS. LiveKit Agents handles turn-taking with Silero VAD and
adaptive interruptions. LiveKit Cloud Inference runs `google/gemma-4-31b-it`.
The shared tools provide weather, time and end-call. Search requires `BRAVE_API_KEY`.

Run from `examples/reecall` with the LiveKit checkout's development virtualenv in
`.venv`, the Gradium and Silero plugins installed and Git LFS fixtures downloaded.
The launcher reads the shared tools and persona from a Demo-Apps checkout. Set
`DEMO_APPS` to its root if it is not at `../../Demo-Apps` relative to the LiveKit root.
Use Python 3.11 or newer. Set `GRADIUM_API_KEY`,
`LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` in the environment or a dotenv file.
Each replay uses billable cloud services. Only replay audio you can send to those services.

```bash
export REECALL_ENV="$HOME/.bench"
wav="../../tests/test_realtime/hello_world.wav"
RESULTS=warm.jsonl ./run replay "$wav" --repeat 10
./run summary warm.jsonl
./run timeline warm.jsonl > warm.html
WARM_SOCKET_TTL=0 RESULTS=cold.jsonl ./run replay "$wav" --repeat 10
./run summary cold.jsonl
```

Replay accepts a single utterance in mono PCM16 WAV. Each repetition starts a fresh session,
plays the greeting to a simulated speaker and feeds real-time microphone frames followed by
silence. Only the audio devices are simulated. No room or WebRTC network hop is involved.
The 90-second limit includes greeting and reply. Prefer short questions without tools for
a pipeline baseline. Use separate files per input and configuration as results append.

For interactive use, run `./run console` locally or `./run dev` and explicitly dispatch
`reecall-bench` to a LiveKit Cloud room. Set `REECALL_LANGUAGE` (en/fr/de/es/pt),
`REECALL_TIMEZONE` (default UTC), `LLM_MODEL`, `DELAY_IN_FRAMES` (default 6) or
`WARM_SOCKET_TTL` (seconds, default 10) before starting.

Each completed reply writes one JSON line to `RESULTS` (default `turns.jsonl`) without
transcript text. The summary excludes interrupted replies and reports nearest-rank p50/p95
and sample count per metric. `e2e_latency_ms` runs from detected end of user speech to the
start of agent audio at the output, excluding remote playback. Transcription delay, end-of-turn
delay, LLM first token and TTS first audio can overlap. Do not sum them. A warm socket
setting enables speculation but does not guarantee a hit. For useful tail numbers, collect
many turns and alternate configurations to reduce time-of-day effects.

Open `warm.html` locally and select a replay or turn. Zero is the detected end of speech.
STT and turn confirmation are elapsed from zero. The LLM bar ends on the first content
or tool call. TTS runs from the first text entering the node to its first audio frame,
including text buffering, so it can exceed provider TTFB. Tool calls use their actual
execution intervals. Multiple attempts may appear. Older results without spans only show
the known boundaries. Each timeline represents one turn, never a sum of percentiles.

### Choosing when to flush Gradium STT

Choose a profile for a live call or a replay. Both profiles use the same
Silero VAD, LiveKit Cloud v1 endpointing and adaptive interruptions as
`silero480`. They differ in when they ask Gradium to finish the transcript.

```bash
REECALL_TURN_PROFILE=padded_gated ./run console
REECALL_TURN_PROFILE=learned ./run console
```

`padded_gated` starts transcription early and waits for LiveKit before releasing
a draft. It adds time for the caller to resume when Gradium predicts a short
pause. `learned` uses the classifier bundled with the plugin to choose which
pauses justify an early flush. It can start a draft before LiveKit confirms
the turn. Neither profile needs training files or a model path. Use
`REECALL_TURN_PROFILE=silero480` to run the same settings without speculation.
Leave `EARLY_FLUSH`, `REECALL_VAD` and `REECALL_VAD_CONFIG` unset with a profile.

### Latency experiments

The [Reecall replay](REECALL_LATENCY.md) measures how much of a reply can be prepared
before the caller finishes. The [horizon study](horizons/README.md) trains a small
classifier on Gradium’s inactivity estimates and audio levels. The [LiveKit replay](HORIZON_REPLAY.md)
tests whether those early predictions lead to faster replies in an agent session.
The [single-flush experiment](SINGLE_FLUSH.md) measures how much time an agent saves
by reusing the draft transcript when LiveKit confirms the turn.

### Comparing turn handling

Try `REECALL_TURN_PROFILE=silero480` for the [recommended settings](EXPERIMENTS.md).
This uses LiveKit Cloud v1, a 480 ms Silero silence window, adaptive interruptions
and Gradium's opt-in acknowledgement filter.
Leave `REECALL_VAD`, `REECALL_VAD_CONFIG` and `EARLY_FLUSH` unset for these runs.
Each profile uses Gradium STT. The Cloud profiles require LiveKit Inference access.

```bash
for profile in cloud silero480 adaptive bounded both; do
  REECALL_TURN_PROFILE="$profile" RESULTS="$profile.jsonl" ./run replay "$wav"
  ./run summary "$profile.jsonl"
done
```

### Comparing local voice detectors

`REECALL_VAD=silero` preserves the default. `silero-300` uses Silero with 100 ms
speech and 300 ms silence. `energy` uses `gradium.VAD()` with the same timings and
a strict RMS threshold of 300 on 20 ms mono int16 windows. Loud background sounds
can keep it open and quiet speech can be missed.

The automatic detector uses LiveKit Cloud `v1` in hosted and dev sessions and local
`v1-mini` for standalone replay. To pin the detector and compare turn settings,
see the [latency and interruption experiments](EXPERIMENTS.md).
Set `EARLY_FLUSH=1` to
use VAD turn detection with a fixed 300 ms minimum endpointing delay instead.
This allows earlier STT flushing but can split mid-sentence pauses. It does
not reproduce reecall's post-flush semantic classifier.

```bash
for vad in silero silero-300 energy; do
  REECALL_VAD="$vad" EARLY_FLUSH=1 RESULTS="$vad-fast.jsonl" ./run replay "$wav" --repeat 5
  ./run summary "$vad-fast.jsonl"
done
```

Compare `wav_to_final_ms` and `wav_to_audio_ms` for the same recording. Their
reference is the scheduled end of the WAV, including trailing silence, independent
of the detected speech end. Negative values are possible with a long silent tail.
The timeline retains the detector's speech end as zero.

### Tuning the Gradium processors

Pass JSON objects containing [plugin constructor options](../../livekit-plugins/livekit-plugins-gradium/README.md#local-energy-vad).
Voice focus defaults to off. VAD overrides require energy mode. Room and WAV
runs use the same settings, recorded in each results row.

```bash
export REECALL_VAD=energy EARLY_FLUSH=1
export REECALL_VAD_CONFIG='{"window_ms":10,"rms_threshold":350,"min_speech_ms":80,"min_silence_ms":240}'
export REECALL_FOCUS_CONFIG='{"enabled":true,"speech_rms":350,"margin_db":10,"hold_ms":200}'
RESULTS=tuned.jsonl ./run replay ../../tests/test_realtime/hello_world.wav
```

The example keeps LiveKit's 300 ms minimum endpointing delay in early flush mode.
A shorter VAD silence threshold allows an earlier flush while that delay still applies.
