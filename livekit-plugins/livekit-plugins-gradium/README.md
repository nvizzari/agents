# Gradium plugin for LiveKit Agents

Support for [Gradium](https://gradium.ai/)-hosted models in LiveKit Agents.

More information is available in the docs for the
[TTS](https://docs.livekit.io/agents/integrations/tts/gradium/) and [STT](https://docs.livekit.io/agents/integrations/stt/gradium/) integrations.

## Installation

```bash
pip install livekit-plugins-gradium
```

## Pre-requisites

You'll need an API key from Gradium. It can be set as an environment variable: `GRADIUM_API_KEY`.

You also need to deploy a model to Gradium and will need your model endpoint to configure the plugin.

## Preemptive generation

By default the STT ends a turn when the server's VAD detects a pause. It asks the server to flush the words
the model still holds, and emits the final transcript on the server's reply. Before that, as soon
as the VAD trips, it sends a `PREFLIGHT_TRANSCRIPT` with the words heard so far. With preemptive generation (on by default), the
LLM request starts earlier and only restarts if the final transcript differs.

To turn it off and only start generation from final transcripts:

```python
from livekit.plugins import gradium

stt = gradium.STT(preflight_trigger=None)
```

### What to expect

In the best case, every word has already been transcribed when the VAD trips, and the LLM
gets its request as soon as the VAD trips instead of when the turn is finalized. The 350 ms
between the trip and the final transcript is measured against the plugin defaults
(`vad_bucket=2`, `vad_threshold=0.9`):

```text
ms              -480        0       300       700     1050        1500    1850
                |           |       |         |       |           |       |
user speech     ████████████                                                   user stops speaking at 0 ms
silence                     ········T·········                                 T: last words transcribed (300 ms); VAD trips at 700 ms
finalize                                      ════════                         flush, then final transcript at 1050 ms

preflight on                                  ────────────────────●            LLM request at 700 ms, first token at 1500 ms
preflight off                                         ────────────────────●    LLM request at 1050 ms, first token at 1850 ms
gain                                                              ◄───────►    first token 350 ms earlier
```

A lower `vad_bucket` or `vad_threshold` makes the VAD trip earlier, closer to the last words.
That ends turns sooner, but a pause in the middle of a sentence is more likely to end the turn
early, and a word still held by the model at the trip makes the final transcript differ from the
preview, which costs a second LLM call. When tuning the VAD parameters, also check the number of
LLM calls to ensure you still benefit from preemptive generation.

### Pauses inside a sentence

By default the first VAD trip ends the turn once the server answers the flush. If the user pauses
mid-sentence and resumes, the sentence is split into two turns and the first LLM request is
wasted. `vad_confirm_steps` trades latency for fewer of those early endings: after the trip, the
turn ends only when the server has answered the flush **and** that many more steps (80 ms each)
had the VAD above `vad_threshold`.

```python
stt = gradium.STT(vad_confirm_steps=3)
```

Steps below the threshold don't count, but don't restart the count either: after the user stops,
the VAD can hover around the threshold for seconds, and that must not hold the turn open. What
keeps the turn open is new words after the flush reply: the user is talking again, the count
restarts, and the next trip flushes again, so words the model held in the meantime are not lost.
The preview is only sent again if the words changed.

The trade-off:

- `0` (default): lowest latency, mid-sentence pauses end the turn.
- `N > 0`: the turn ends once the flush reply has arrived and `N` steps above the threshold have
  followed the trip, so at least `N × 80 ms` after the trip. A pause the user resumes from costs
  an extra flush request, and a second preview if the words changed.
- A sound the model does not transcribe (a breath, an "mm") while the VAD stays above the
  threshold does not keep the turn open.

### Choosing a speculative flush mode

A speculative flush asks Gradium for the words it still holds before LiveKit
requests the final transcript. Choose one mode per recognizer. The default is
`None`, which keeps the normal Gradium VAD behavior.

```python
from livekit.agents import AgentSession, inference
from livekit.plugins import gradium, silero

session = AgentSession(
    stt=gradium.STT(speculative_flush="padded_gated"),  # or "learned"
    vad=silero.VAD.load(min_silence_duration=0.48),
    turn_handling={
        "turn_detection": inference.TurnDetector(version="v1"),
        "endpointing": {"mode": "fixed", "min_delay": 0.72, "max_delay": 2.5},
    },
)
```

Both modes need a caller that invokes `stream.flush()` at the end of each turn.
LiveKit does this with a local VAD and either VAD endpointing or an external
turn detector. Avoid `turn_detection="stt"` with these modes. They replace
Gradium's automatic turn endings, so `vad_threshold` and `vad_confirm_steps`
no longer decide when a transcript becomes final.

* **`padded_gated`** listens for 100 ms of speech above RMS 300 and then 300 ms
  of quiet. Gradium decodes four extra frames of silence to help complete the last
  word. Use `extra_json_config={"additional_flush_frames": 2}` to reduce that to two.
  LiveKit must request the transcript before a draft can start. If Gradium’s
  three-second inactivity estimate is below 0.70 or unavailable, the plugin
  keeps listening for up to 480 ms after that request. A stronger estimate
  releases the extra wait. Speech during the wait invalidates the early result.
* **`learned`** starts a flush when the bundled classifier scores at least 0.75
  after 100 ms of speech and 100 ms of quiet. It uses a −42 dBFS speech threshold,
  recent audio levels and five steps of Gradium inactivity probabilities.
  It can start a draft before LiveKit requests the transcript. Missing or
  discontinuous steps prevent the classifier from using incomplete history.
  The classifier runs locally with NumPy. Its weights ship with the plugin.

Each mode uses the existing STT connection. The plugin allows at least 80 ms
after the speculative reply for late words before reusing it as a final.
If speech resumes, more words arrive, or the early reply is empty or missing,
the plugin can request a fresh flush. It keeps the original words and applies
the backchannel filter to the combined phrase. Set `preflight_trigger=None`
to suppress draft generation while retaining early transcription.

LiveKit controls playback. A short silence alone cannot establish that the caller
has finished. Check [the paired replay](../../examples/reecall/SINGLE_FLUSH.md)
for the latency and interruption tradeoffs. The [training recipe](../../examples/reecall/horizons/README.md)
uses clips from LiveKit's [EoT Benchmark](https://huggingface.co/datasets/livekit/eot-bench-data)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

### Observing inactivity estimates

Register a synchronous callback with `stt.on("vad_step", callback)` to receive
a `gradium.VADStep` as soon as the server processes audio, even before the first
word. The event skips warmup frames and works with `vad_bucket=None`. It does
not request a flush or change how the stream decides to end a turn.

`step.inactivity` maps each prediction horizon in seconds to its probability of
inactivity. For example, `step.inactivity.get(1.0)` reads the one-second estimate
when the model provides it. `step.audio_duration` is the duration of audio the
server has processed, in seconds. Use the local receipt time to measure latency.
Keep a history for each `step.stream` and reset it when `step.step_index` stops
increasing by one. The [Reecall detector](../../examples/reecall/horizon_detector.py)
shows how to combine that history with recent audio levels.

### Low-latency voice agent

[Gradium agent](../../examples/voice_agents/gradium_agent.py) uses LiveKit Cloud adaptive
interruptions with Silero VAD. Install the Gradium and Silero plugins, set
`LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET` and `GRADIUM_API_KEY`, then run
`python examples/voice_agents/gradium_agent.py dev` and join a room.

- `gradium.STT()` defaults to a delay of 6 frames. Override it with
  `gradium.STT(extra_json_config={"delay_in_frames": 12})`.
- `gradium.TTS(warm_socket_ttl=10)` lets LiveKit's `prewarm()` prepare one single-use
  socket for up to ten seconds. Streaming also prepares the next segment. This may
  consume an extra concurrent connection. The default is off. Call `await tts.aclose()`
  at shutdown to release unused sockets.
- Set the caller's participant attribute with
  `await room.localParticipant.setAttributes({user_focus: "true"})` and use `"false"`
  to disable it. The caller needs permission to update their attributes. Focus learns
  the louder voice and gates audio 12 dB below it. Equally loud speakers cannot be
  separated. To combine with Krisp, leave Krisp in the noise cancellation slot and set
  `session.input.audio = focus.wrap(session.input.audio)` after startup, with focus
  attached to the session and a room audio input present.
- Set `WARM_PROMPT=1` for one additional billable LiveKit Inference request during
  the greeting. It sends the agent context and tools with a one-token output limit.
  Cache eligibility and reuse depend on the provider, routing and prefix length.
  Compare cached input tokens and first-reply latency on representative prompts.

### Local energy VAD

Gradium’s local voice activity detector (VAD) measures the volume of mono 16-bit
PCM audio. A loud background sound can trigger it. The detector runs independently
of the STT service’s inactivity predictions. LiveKit decides when to commit the turn.

| VAD option | Default | What it controls |
| --- | ---: | --- |
| `rms_threshold` | 300 | A window counts as speech if its root mean square (RMS) amplitude exceeds this value. Raise it to ignore more background noise. |
| `window_ms` | 20 | The detector takes one volume measurement per window. Shorter windows give finer timing. Each window must contain a whole number of samples. |
| `min_speech_ms` | 100 | The volume must stay above the threshold for this long before the detector reports the start of speech. A longer interval helps ignore clicks. |
| `min_silence_ms` | 300 | The volume must stay at or below the threshold for this long before the detector reports the end of speech. A longer interval allows more time between words. |

The detector rounds both minimum durations up to whole windows. For example, a
110 ms minimum with 20 ms windows takes effect after six windows, or 120 ms.

### User focus

`UserFocus` replaces quiet sounds with silence before they reach the VAD and STT.
It assumes the caller is the loudest speaker near the microphone. It cannot
separate equally loud voices.

| User focus option | Default | What it controls |
| --- | ---: | --- |
| `enabled` | `False` | Set this to `True` to filter audio. Switching it on or off clears the learned levels and keeps your settings. |
| `margin_db` | 12 | After calibration, the filter mutes sounds more than this many decibels below the caller’s estimated volume. A larger margin lets quieter sounds through. |
| `speech_rms` | 300 | Only audio above this RMS amplitude contributes to the volume estimates. The filter can still pass quieter audio through. |
| `frame_ms` | 10 | The filter divides each incoming frame into slices of at most this many milliseconds and checks each slice separately. |
| `calibration_ms` | 1500 | The filter needs this much speech while the agent is silent before it can estimate the caller’s volume. It also waits for the first update interval to elapse. |
| `hold_ms` | 300 | When the volume drops below the threshold, the filter keeps passing audio for this long to preserve soft word endings. Set it to zero to mute immediately. |
| `window_ms` | 3000 | Each volume estimate uses this much recent speech. A longer history makes the estimate less sensitive to brief changes. |
| `fall_db_per_s` | 0.1 | The caller’s estimated volume can fall by at most this many decibels per second of speech. The limit applies only to decreases. Zero prevents it from falling. |
| `percentile` | 0.9 | The filter uses the 90th percentile of recent volume measurements by default. Choose a value from 0 (quietest) to 1 (loudest) for both estimates. |
| `update_ms` | 500 | The filter collects this much additional speech between updates to the caller’s estimated volume. |
| `others_margin_db` | 6 | During calibration, the filter uses sounds heard while the agent speaks as a reference. It passes sounds at least this many decibels above that level. Without a reference, it passes all audio. |

Both processors take durations in whole milliseconds. Only `hold_ms` and
`calibration_ms` can be zero. Both RMS thresholds use
16-bit PCM amplitude units in the range `0 <= value < 32768`. Decibel margins and
the rate of decrease must be nonnegative.

### Using both processors

The example below shows the default settings. Set `focus.enabled = True` to
start filtering. Create a separate filter for each caller.

```python
detector = gradium.VAD(
    rms_threshold=300, window_ms=20, min_speech_ms=100, min_silence_ms=300,
)
focus = gradium.UserFocus(
    enabled=False, speech_rms=300, margin_db=12, frame_ms=10,
    calibration_ms=1500, hold_ms=300, window_ms=3000, update_ms=500,
    percentile=0.9, fall_db_per_s=0.1, others_margin_db=6,
)
session = AgentSession(vad=detector, stt=gradium.STT(), llm=llm, tts=gradium.TTS())
focus.attach(session)
await session.start(
    agent=agent, room=ctx.room,
    room_options=room_io.RoomOptions(audio_input=room_io.AudioInputOptions(noise_cancellation=focus)),
)
```

See the [reecall benchmark](../../examples/reecall/README.md) to compare the
energy detector with Silero or try different settings on a recorded utterance.

## Ignoring acknowledgements during playback

A short “mm-hmm” can interrupt playback even when the voice detector missed it.
Gradium may still send a final transcript. Supply a per-session callback to
`gradium.STT` to keep these words out of the conversation.

```python
from livekit.agents import AgentSession, inference
from livekit.plugins import gradium, silero


def ignore_acknowledgement(text: str) -> bool:
    words = text.casefold().strip(" .!?")
    return session.agent_state == "speaking" and words in {"mm-hmm", "mhm", "hmm"}


session = AgentSession(
    stt=gradium.STT(backchannel_filter=ignore_acknowledgement),
    vad=silero.VAD.load(min_speech_duration=0.1, min_silence_duration=0.4),
    turn_handling={
        "turn_detection": inference.TurnDetector(version="v1"),
        "endpointing": {"min_delay": 0.65, "max_delay": 2.5},
        "interruption": {"mode": "adaptive", "min_words": 1},
    },
)
```

The callback runs synchronously on the accumulated text, starting with the first
word. While it returns true, the plugin withholds interim and preflight transcripts.
If the caller continues with “mm-hmm, but wait”, the first nonmatching update
releases the entire phrase. Once the plugin releases text, it passes the rest of
that segment through. At the end of a withheld segment, it checks once more.
If playback has ended, the example keeps the answer. Otherwise a matching phrase
produces an empty final transcript so that LiveKit can finish a pending flush.
A callback error keeps the speech. Filtering is off by default.

Choose the word list for the language and the questions your agent asks. A short
“yes” can carry important information. With `min_words=1`, the agent waits for
a recognized word before pausing, which can slow down genuine requests to stop.
Omit that setting for faster interruptions. LiveKit can then pause playback before
the filter has heard a word. See the [Reecall experiments](../../examples/reecall/EXPERIMENTS.md)
for measured trade-offs.
