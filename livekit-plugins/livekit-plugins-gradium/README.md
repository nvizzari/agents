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

## Speech-to-text

Use [`STTv2`](#sttv2-end-of-turn-detection-in-the-stt). `STT` is deprecated and will be
removed in a future release; constructing it emits a `DeprecationWarning`.

| `STT` (deprecated) | `STTv2` |
|---|---|
| `model_endpoint="wss://api.gradium.ai/api/speech/asr"`, `GRADIUM_MODEL_ENDPOINT` | `gradium_api="api.gradium.ai"`, `GRADIUM_API` (host only) |
| `vad_threshold`, `vad_bucket`, `vad_confirm_steps`, `vad_start_threshold` | `eagerness`, and `overrides` for single knobs |
| `preflight_trigger=None` | `overrides={"preflight": False}` |
| `language`, `keywords`, `keyword_boost`, `temperature`, `log_level` | unchanged |
| `sample_rate`, `encoding`, `buffer_size_seconds` | removed: the plugin always sends 24 kHz PCM in 80 ms frames |

## `STT` (deprecated): preemptive generation

> Deprecated: this section describes `gradium.STT`, kept for existing users. For new
> agents, see [`STTv2`](#sttv2-end-of-turn-detection-in-the-stt).

The STT ends a turn when the server's VAD detects a pause: it asks the server to flush the words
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

## `STTv2`: end-of-turn detection in the STT

`STTv2` decides when the user's turn is over from Gradium's own signals, so the
session needs no separate turn detector. Use it with `turn_detection="stt"` when you want
one model for transcription and turn-taking, in a language the server supports.
Read "Known limits" before choosing it over the LiveKit turn detector.

```python
from livekit.agents import AgentSession, TurnHandlingOptions
from livekit.plugins import gradium

session = AgentSession(
    stt=gradium.STTv2(eagerness="balanced", language="en"),
    turn_handling=TurnHandlingOptions(
        turn_detection="stt",
        # the STT has already waited for the silence: do not add the default 0.5 s floor
        endpointing={"min_delay": 0.0},
    ),
    # ... llm, tts, vad, etc.
)
```

After `END_OF_SPEECH` the framework still waits `endpointing.min_delay` (0.5 s by
default), counted from the end of the last word. The STT's own decision usually comes
later than that, so the default delay only slows down the fastest turns; set it to 0
unless you want that floor.

### Presets

`eagerness` picks how much false cut-off risk buys latency: `"responsive"`, `"balanced"`
(the default) or `"prudent"`, calibrated for 10%, 5% and 2% false cut-offs on all 14
eot-bench languages pooled, English included, counting a turn ended while the user is
still talking as one more cut-off. Each scorer has its own presets, calibrated the same
way: thresholds on the recorded streams with preflight off, then, with preflight on, the
knobs that act after the eager flush on live recordings (60 turns per language, the
flushes really sent). On those 840 turns (tuned and measured on the same turns):

| Preset | Without the acoustic model: decision / `END_OF_SPEECH` mean | With it | Cut-offs incl. speech |
|---|---|---|---|
| `responsive` | 787 / 996 ms | 681 / 918 ms | 10.0% / 10.0% |
| `balanced` | 1,434 / 1,510 ms | 1,144 / 1,257 ms | 4.8% / 5.0% |
| `prudent` | 2,025 / 2,155 ms | 2,052 / 2,219 ms | 1.9% / 1.9% |

On eot-bench English (in-sample, all 2,288 turns, production Gradium), `balanced` ends a
turn 1,337 ms after the silence starts without the acoustic model and 1,129 ms with it,
cutting off 2.6% and 2.7% of pauses of 0.2 to 5 s.

How to read it:

- Latencies are counted from the start of the annotated end-of-turn silence. *Decision*
  is when the state machine commits; *`END_OF_SPEECH`* is when the event reaches the
  session, after the flush reply (about 310 ms) unless an eager flush already returned.
  `END_OF_SPEECH` includes the 5 steps the machine waits after a reply for the turn's
  last word ("How it decides") for `responsive` only: the `balanced` and `prudent`
  rows were measured before that wait, which delays them when they commit before their
  eager flush's reply is complete (about 130 ms at most).
- The budgets count turns ended while the user is still talking, which eot-bench cannot
  see: the learned score was trained on silences only and sometimes fires on speech, and
  short replies ("yes", "thank you") are hit hardest. A turn whose score never reaches
  the commit threshold ends at `max_silence`, which `prudent` relies on for about a
  quarter of turns.

Any knob can be changed on top of a preset with `overrides`, for example
`gradium.STTv2(eagerness="balanced", overrides={"max_silence": 2.5})`.

### Preflight

All three presets enter `EAGER` before committing: a `flush` returns the words the model
still holds and the STT emits `PREFLIGHT_TRANSCRIPT`, so the session starts the LLM
before the turn is final (`preemptive_generation` is on by default in `AgentSession`). If
the user goes on talking, the next interim cancels that generation.

Measured against the same knobs with preflight off, on the 840 turns of the presets
table (14 languages; the preflight knobs were tuned on these turns):

| Preset | Scorer | Cut-offs incl. speech | Decision | `END_OF_SPEECH` | LLM head start, p50 | Wasted generations |
|---|---|---|---|---|---|---|
| `balanced` | without | 4.8% vs 5.1% | +125 ms | -119 ms | 240 ms | 0.07 per turn |
| `balanced` | with | 5.0% vs 5.1% | +86 ms | -121 ms | 160 ms | 0.08 per turn |
| `prudent` | without | 1.9% vs 2.0% | -196 ms | -386 ms | 640 ms | 0.05 per turn |
| `prudent` | with | 1.9% vs 1.8% | -82 ms | -235 ms | 720 ms | 0.11 per turn |

`balanced` commits about 100 ms later with preflight, because the scores
read after a flush separate pauses from turn ends less well. For `balanced` and
`prudent` the final transcript arrives sooner anyway, because the commit reuses the
eager flush instead of waiting about 320 ms for its own reply. The cost is LLM work: one
wasted generation every 9 to 100 turns. The framework allows 3 preemptive generations
per turn (`PreemptiveGenerationOptions.max_retries`); no turn in these runs needed more.
To turn preflight off: `overrides={"preflight": False}`.

`responsive` flushes earlier than it commits (eager score 0.75, commit 0.92) so that the
reply and the steps after it are back by the time the score confirms the end: its final
comes at the later of the two instead of the commit plus a round trip. It was tuned for
the time to `END_OF_SPEECH` (`simulate.py tune --objective delivery`). On the 840
turns, against the previous `responsive` (eager 0.85, commit 0.86, 0.16 s
`confirm_timeout`), with the acoustic model: `END_OF_SPEECH` 918 / 760 / 1,490 ms
(mean / p50 / p90) instead of 1,003 / 840 / 1,580 ms, cut-offs incl. speech 10.0%
instead of 9.1%; without it 996 / 880 / 1,528 ms instead of 1,087 / 920 / 1,580 ms. It
sends 1.47 flushes per turn instead of 1.13 (0.38 per turn are followed by the user
resuming, against 0.06), and 0.28 preflights per turn, 0.007 of them wasted. A resumed
flush does not slow the turn's end: those turns ended at the same median as with the
previous preset. The words do change slightly: each flush feeds the model silence, and
in about 12% of turns with more than one flush the transcript differs from that of an
unflushed stream (a word segmented or formatted differently, such as a phone number,
rarely a word swapped). One failure of the earlier flush was seen live: when the score
reaches 0.75 inside the last word (4 of 96 turns, all on one sentence), the flush cuts
that word, the server sends it 7 to 14 steps after the reply, and it opens a second
turn. At real-time pacing on 48 sentences (96 turns each, same audio), the final came
844 / 1,149 ms (p50 / p90) after the last speech sample instead of 943 / 1,371 ms.

### Background noise

There is no noise setting; in noise, choose one eagerness level stricter. Measured on
500 English turns with noise mixed in, preflight off, without the acoustic model:

| Noise | `responsive` cut-offs incl. speech / decision | `balanced` | `prudent` |
|---|---|---|---|
| quiet | 19.9% / 661 ms | 8.7% / 1,147 ms | 3.3% / 1,872 ms |
| pink, 15 dB SNR | 27.1% / 693 ms | 12.9% / 1,208 ms | 5.2% / 1,848 ms |
| pink, 10 dB | 29.7% / 700 ms | 12.4% / 1,252 ms | 4.1% / 1,950 ms |
| pink, 5 dB | 30.8% / 711 ms | 12.7% / 1,276 ms | 4.4% / 1,993 ms |
| babble, 15 dB | 33.6% / 1,307 ms | 9.4% / 3,528 ms | 2.0% / 4,929 ms |
| babble, 10 dB | 34.1% / 1,889 ms | 9.0% / 4,195 ms | 2.8% / 5,358 ms |
| babble, 5 dB | 41.7% / 2,705 ms | 15.5% / 4,576 ms | 6.8% / 5,591 ms |

(English runs above its budget in quiet: the presets are calibrated on 14 languages
pooled, and short English replies are cut off more often.)

Steady noise adds cut-offs, about 4 points for `balanced`, and little latency; a
stricter preset brings them back. Background voices are worse: the model hears them as
the user still talking, so the silence clock never starts and turns end seconds late.
With `balanced` at 10 dB, half of the turns had not ended when the recording stopped,
about 0.9 s after the audio. Do not use `STTv2` where other people talk near the
microphone. A `noisy` variant with stricter thresholds was calibrated and dropped: it
did no better than the next stricter eagerness.

With the acoustic model, steady noise hides the silences from its trigger, so the scores
are those of the table above, read against the acoustic scorer's presets: `balanced` is
faster and cuts off more (13.3 to 16.2% at 1,069 to 1,126 ms in pink noise), `prudent`
slower and safer (3.3 to 3.5% at 2,384 to 2,518 ms). In babble the trigger fires again
and the turns stall as they do without the model.

### Acoustic model (optional)

```bash
pip install "livekit-plugins-gradium[acoustic]"
```

With the `acoustic` extra (`onnxruntime`), `STTv2` also listens to the audio it sends:
once per silence, after 0.2 s, a frozen Whisper-tiny encoder (int8, 8.4 MB, bundled)
scores the last 8 s, and the scorer reads that score until the silence ends. It costs
about 20 ms of one CPU core per call, about 17 calls per minute of English speech
(0.6% of a core on average), and 70 MB of memory, timed on an Apple M5 only. A decision
waits at most two steps (160 ms) for a score still being computed. Without the extra,
`STTv2` scores with Gradium's probabilities alone and uses the presets calibrated for
that. The presets of the acoustic scorer are its own; the thresholds you
override are scores of whichever scorer runs (logged at debug level when a stream
starts).

The bundled weights are trained on all 14 eot-bench languages, English included, so
eot-bench numbers on any of them are in-sample. On English, out-of-fold (5 folds by turn,
the other languages always in training), the score's latency at the 5% false cut-off
budget goes from 888 to 801 ms with the acoustic model, and at 10% from 617 to 519 ms;
cut-offs at a 300 ms latency budget from 33.0% to 27.6%. In-sample, through the
benchmark adapter: 817 to 705 ms at 5%, and at the `balanced` preset 1,337 to 1,129 ms
mean latency at the same 2.7% of holds cut off. The presets of both scorers were
calibrated the same way, on all 14 languages. "Background noise" has the numbers in
noise.

### Scorer weights and the fallback

The learned scorer ships as `stt_v2/weights/default.json`, trained against one
server model (`933b5345@150`). When the server reports another model in its `ready`
message, or the file cannot be read, the stream logs a warning and uses `min(p2, p3)`
(the 2 s and 3 s horizons) with thresholds calibrated for that score, preflight off:

| Preset | Hold cut-offs | Cut-offs incl. speech | Decision, mean / p50 / p90 |
|---|---|---|---|
| `responsive` | 10.0% | 23.4% | 732 / 600 / 1,161 ms |
| `balanced` | 5.4% | 12.2% | 957 / 896 / 1,552 ms |
| `prudent` | 1.9% | 4.5% | 1,736 / 1,728 / 2,320 ms |

(All 2,288 English turns.) `weights=None` forces the fallback. To re-train the weights for a new server
model or a new language, follow the runbook in
[`tools/eot/README.md`](tools/eot/README.md#re-computing-the-scorer-weights-runbook).

A weights file is a complete detector version: the trees, the feature definitions they
read, and the three presets calibrated for their scores. `weights="default"` follows the
plugin: a release may ship re-trained weights and re-calibrated presets under that name.
To keep today's behaviour across releases, copy the file and pass its path as `weights`.
The file states its layout version, so a file written for this release keeps loading
when the layout changes. The bundled file also carries the acoustic model's head, trees
and presets (`"format": 3`); the encoder is a separate file next to it, and a weights
file made for another encoder runs without the acoustic model.

One file can also carry a weight set per language (`"format": 2`): its `languages`
object maps a language code to a weight set laid out as a single-set file, without the
`format` field. The stream scores with the set of its `language` (`fr-CA` uses `fr`); a
language the file has no set for runs the `min(p2, p3)` fallback and its thresholds,
without a warning, since that is how the file says it was not trained for it. `"any"`
uses an `any` entry when there is one. A single-set file scores every language.

```json
{"format": 2, "languages": {"fr": {"name": "...", "model": "...", "presets": {}, "sets": {}}}}
```

`tools/eot/train.py export-per-language` trains such a file and `train.py merge`
assembles one from single-set files; see
[`tools/eot/README.md`](tools/eot/README.md#per-language-weights-files).

### Known limits

- **No answer within 300 ms.** The inactivity probabilities carry almost no information
  in the first 0.3 s of a silence, so the machine's pause starts about 0.3 to 0.5 s after
  the speaker stops (p50 480 ms for the fallback; the learned score has no clean onset).
  Reaching eot-bench's 300 ms budget needs a model-side change.
- **Short replies are the weakest case.** With little audio and no access to the
  conversation, "Yes." and "Yes, but..." look alike; they account for most cut-offs.
- **The weights are tied to the server model.** After a model update the stream logs a
  warning and turn-taking runs on the fallback and its presets, which behave differently
  (see "Scorer weights and the fallback"), until the weights are re-trained.
- **Languages.** Trained and calibrated on ar, de, en, es, fr, hi, id, it, ja, ko, nl, pt,
  tr and zh, the eot-bench languages, so every eot-bench number is in-sample. Any other
  language the server accepts is unmeasured.
- **Background voices** stall the end of turn (see above).
- **Reconnects.** A setup option change (`language`, `keywords`, ...) reconnects. The
  user's turn continues over the new connection, but the scorer starts over: a turn that
  was paused at that moment can take up to `max_silence` to end.

### Reproducing the numbers

Every number above comes from `tools/eot/` (see its README): recorded production streams
of the eot-bench validation split replayed through the plugin's own state machine
(`simulate.py`), live runs with the flushes really sent (`collect.py --mode machine`),
and a real-time end-to-end check (`live_check.py`).

### How it decides

Every 80 ms the server sends a step: the probability that the speaker stays silent for
the next 0.5, 1, 2 and 3 seconds. A scorer turns each step into one end-of-turn score, and
a state machine acts on the score. The machine has two layers:
`stt_v2/predictor.py` (`EndOfTurnPredictor`) decides when a turn pauses, probably ends
and ends, from the steps and words alone; `stt_v2/machine.py` (`TurnMachine`) turns those
decisions into transcripts and the flushes that recover the words held by the model
delay. The only clock is the audio time carried by the steps, so a replay of the same
stream takes the same decisions.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> SPEAKING: first word (or score <= start_threshold)
    SPEAKING --> PAUSED: score >= pause_threshold
    PAUSED --> SPEAKING: score < resume_threshold, or a word spoken after the pause began
    PAUSED --> EAGER: preflight on, silence >= min_silence, score >= eager_threshold
    PAUSED --> COMMITTED: no EAGER allowed, silence >= min_silence and score >= commit_threshold; or silence >= max_silence
    EAGER --> SPEAKING: same as PAUSED --> SPEAKING
    EAGER --> COMMITTED: score >= commit_threshold, confirm_timeout, or silence >= max_silence
    COMMITTED --> IDLE: flush reply complete (or 1.5 s of audio without one)
```

| From | To | When | What the session sees |
|---|---|---|---|
| `IDLE` | `SPEAKING` | a word arrives, or (with `start_threshold`) the score drops to it | `START_OF_SPEECH`, then `INTERIM_TRANSCRIPT` |
| `SPEAKING` | `PAUSED` | score >= `pause_threshold`; the silence clock starts | nothing |
| `PAUSED` | `SPEAKING` | score < `resume_threshold`, or a word that starts after the pause began | `INTERIM_TRANSCRIPT` for new words |
| `PAUSED` | `EAGER` | `preflight` on, fewer than `max_eager_per_turn` entries this turn, silence >= `min_silence`, score >= `eager_threshold` | a `flush` is sent; once its reply is complete (below), `PREFLIGHT_TRANSCRIPT` with every word of the turn |
| `PAUSED` | `COMMITTED` | no `EAGER` entry allowed and score >= `commit_threshold` for `confirm_steps` steps after `min_silence`; or silence >= `max_silence` | a `flush` is sent |
| `EAGER` | `SPEAKING` | as `PAUSED` -> `SPEAKING` | an `INTERIM_TRANSCRIPT` that differs from the preflight: the framework cancels the preemptive generation |
| `EAGER` | `COMMITTED` | score >= `commit_threshold` for `confirm_steps` steps, `confirm_timeout` in `EAGER`, or silence >= `max_silence` | the eager flush is reused |
| `COMMITTED` | `IDLE` | the flush reply is complete (at once if the eager flush's reply already was), or 1.5 s of audio passes without it | `FINAL_TRANSCRIPT`, then `END_OF_SPEECH` with the end time of the last word |
| any open state | `IDLE` | end of input, or the reply to a manual flush (`commit_user_turn`) | `FINAL_TRANSCRIPT` (empty if nothing was heard, for a manual flush), then `END_OF_SPEECH` |
| any open state | `SPEAKING` | a reconnect (`update_options` with a setup option) or a lost connection that is retried | `FINAL_TRANSCRIPT` with the words so far and no `END_OF_SPEECH`: the turn goes on over the new connection, and the framework appends the finals |

Silence is counted from the entry to `PAUSED`, not from the true end of speech. Words
arrive about 1.2 s after they are spoken, so the words before a pause usually arrive during
it; a word only counts as a resume when it starts after the pause began.

A flush reply is complete on the 5th step after the server's `flushed`, not on `flushed`
itself: the server sends a word only once it has processed 0.16 to 0.32 s of audio past
the word's end (more for numbers and dates it formats), so the last word of a turn often
comes 1 to 4 steps after `flushed`. Those steps arrive about 30 ms apart, so the wait
adds about 130 ms when the commit comes before it. A manual flush is answered at
`flushed`.

### Knobs

Pass any of these in `overrides` to change one knob of a preset; the same values apply
whichever scorer runs. All times are seconds of audio.

The stable interface is `eagerness`. The knobs follow the state machine and may change
between releases. The threshold knobs are scores of one scorer, so an override tuned
against one weights file means something else under another, or under the fallback.
Name the weights you tuned against and the stream warns when another scorer runs:

```python
gradium.STTv2(
    overrides={"commit_threshold": 0.9},
    overrides_tuned_for="gradium-eot-xling-v1",  # the `name` in the weights file
)
```

| Knob | Effect |
|---|---|
| `commit_threshold` | Score that ends the turn. Lower: faster, more cut-offs. |
| `min_silence` | Silence, from `PAUSED` entry, before the score may end the turn or start a preflight (and its flush). Not calibrated: 0 in every preset. |
| `max_silence` | Silence, from `PAUSED` entry, after which the turn ends whatever the score. |
| `confirm_steps` | Consecutive steps at or above `commit_threshold` needed to commit. |
| `pause_threshold`, `resume_threshold` | Hysteresis between `SPEAKING` and `PAUSED`. |
| `preflight` | Enter `EAGER` and emit `PREFLIGHT_TRANSCRIPT` before committing. |
| `eager_threshold` | Score that enters `EAGER`. Lower: earlier preflight, more wasted LLM calls. |
| `confirm_timeout` | Longest stay in `EAGER` before committing. |
| `max_eager_per_turn` | Cap on preflights per turn (the framework starts at most 3 preemptive generations per turn). |
| `start_threshold` | Score that opens a turn before any word arrives (faster barge-in, more false starts on noise). `None` waits for the first word. |
| `warmup_steps` | Steps ignored at the start of each connection. |
| `delay_in_frames` | Model delay in 80 ms steps: transcript latency against accuracy. Changing it reconnects. The stream uses the fallback scorer if the reported delay differs from that of the selected weights. The bundled weights were trained at 10. |
| `weights` | Name or path of the scorer weights, one set or one per language; `None` forces the fallback scorer. |

`language` is sent to the server as given; `"any"` transcribes any language. The plugin
keeps no list of languages or model delays: the server rejects a value it does not serve,
and the stream fails with its error. `gradium_api` (or the `GRADIUM_API` environment
variable) names the API host, `api.gradium.ai` by default; the plugin connects to
`wss://<gradium_api>/api/speech/asr`, the
[STT websocket](https://docs.gradium.ai/api-reference/endpoint/stt-websocket).
`keywords`, `keyword_boost` and `temperature` are passed to the server.
