# Why Reecall can answer quickly

Reecall asks Gradium for the rest of the transcript early, starts a cancellable
LLM request, and keeps listening. The most useful feature to reproduce is that
overlap. Keep a separate decision about when the agent may speak. Copying
Reecall's timing rules alone caused many more interruptions on long pauses.

## Matched replay

We ran the Reecall server's actual audio input, STT, pause, draft and response
code on the first 40 public clips from the [paired experiment](EXPERIMENTS.md).
The table uses the same 20 ends and 20 unfinished turns for every row. Each
column is a separate median in milliseconds from the annotated speech end.
A wrong start means playback began before the caller resumed or in the first
400 ms of resumed speech.

| Configuration | First flush | Final text used | Turn committed | First audio | Wrong starts | Last word matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reecall | 112 | 361 | 641 | 795 | 14/20 | 19/20 |
| LiveKit `cloud` | 558 | 815 | 820 | 1112 | 1/20 | 19/20 |
| LiveKit `silero480` | 468 | 691 | 716 | 994 | 1/20 | 19/20 |
| LiveKit `adaptive` | 397 | 627 | 646 | 932 | 1/20 | 19/20 |
| LiveKit `energy` | 113 | 349 | 354 | 650 | 20/20 | 9/20 |

Gradium STT was live, with six frames of model delay. Both harnesses simulated a
200 ms LLM and 90 ms TTS. The Reecall measurement ends at server audio emission
and the LiveKit measurement at simulated playback start. Neither includes a room,
browser, output device or real language model. The two batches ran separately,
so small timing differences can reflect service variation. These are deliberately
difficult pauses, not a production interruption rate. Ten of Reecall's 14 wrong
starts preceded resumption. Four followed it.

## Where the time goes

1. **The energy detector often marks an early speech end.** Reecall processes
   20 ms frames, requires 100 ms of speech above RMS 300 and requests a flush
   at 300 ms of silence. Its estimated speech end was a median 160 ms before
   the annotation. Four clips triggered a flush before the annotated end.
   Reecall's own median speech-end-to-commit metric was 801 ms, versus 641 ms
   from the annotation. The UI's STT row also starts at the flush, leaving the
   initial silence in the listening row.
2. **The flush is a preview.** The server keeps feeding the same socket, waits
   for the flush acknowledgement (191 ms median round trip), and retains the
   transcript until commitment. The closest horizon to one second can authorize
   an immediate end at probability 0.9 or higher with suitable punctuation.
   None of the 20 ends took that shortcut. The first verdict was unsure 15
   times, incomplete three times, a question once and dictation once.
3. **The LLM works during the remaining silence.** The total wait is 650 ms
   for a question, 800 ms when unsure, 2300 ms for incomplete speech and
   2500 ms for dictation. The STT wait counts toward those values.
   Reecall checks for new words at least every 50 ms, cancels the draft on
   resumed speech and checks the full prompt again at commit. Ten ends reused
   their draft, six discarded it after more words, and four skipped drafting.
   Reused drafts had a median 307 ms head start. Audio followed commitment by
   93 ms with reuse and 293 ms otherwise. Starting the simulated LLM only at
   commit would put median first audio at about 931 ms (commit plus 290 ms).
4. **Deployment details affect real calls.** The Reecall image disables opener
   clips and tool holds. It sends a one-token prompt and tools request to warm
   its vLLM prefix cache, and connects to TTS at response start while the LLM
   streams. The LiveKit example already warms Gradium TTS sockets. LiveKit
   Inference's LLM prewarm lists models, which does not submit the prompt.
   A separate one-token call is possible at the agent layer. Cache reuse on
   the hosted route would need measurement, and the request can incur charges.

## Applying this in LiveKit

We [tested a separate speculative flush](HORIZON_REPLAY.md#starting-a-draft-early).
It often produced a usable draft, but waiting for a second flush consumed most
of the head start. The following considerations apply to future experiments.

* **Separate speculative and final flushes in the Gradium STT stream.** Send
  an opt-in early flush on a plausible pause and tag its ID separately. On
  acknowledgement, keep the accumulated text, emit `PREFLIGHT_TRANSCRIPT` and
  continue accepting late words. Preserve the normal LiveKit flush contract,
  including the empty final acknowledgement. Drop obsolete previews on
  resumed speech and handle replies by ID. Reecall buffers partial 80 ms
  audio chunks across a flush. The plugin drains them first. Keep the plugin
  behavior to avoid losing the last few frames from a preview.
* **Keep LiveKit Cloud or a validated detector in charge of playback.** LiveKit
  already starts preemptive generation from a preview and cancels stale drafts.
  In this sample all six rejected drafts had new words 26–55 ms after the
  flush acknowledgement. Compare immediate preview with a 60–80 ms settling
  interval. Track discarded requests, late words, false starts and time to
  first audio. An early preview by itself cannot reduce the time to commit.
* **Measure both clocks.** Compare against annotated speech end as well as the
  detector's own end. Track the first preview, final transcript, commitment
  and first playable answer separately. Reecall's `e2e_models` starts at the
  decision to reply and excludes the preceding silence and any draft head start.

## Sources and reproduction

Inspected Demo-Apps `4f23768` (`reecall/Dockerfile`, `voice-common/voice_common/config.py`,
`turn_taking.py:238`, `server/engine.py:358–428, 1392–1461, 1728–1837, 1864–1884, 2022`
and `metrics.py:82–98`) and GitOps `88f25fd` (`values-demos.yaml`, Reecall 0.1.1).
The LiveKit comparison uses `b110a2b18`. See [Gradium STT](../../livekit-plugins/livekit-plugins-gradium/livekit/plugins/gradium/stt.py),
[session endpointing](../../livekit-agents/livekit/agents/voice/audio_recognition.py),
[draft cancellation](../../livekit-agents/livekit/agents/voice/agent_activity.py)
and [LLM prewarm](../../livekit-agents/livekit/agents/inference/llm.py).

From `examples/reecall`, use the environment from the [paired experiment](EXPERIMENTS.md)
and set `DEMO_APPS` to the Demo-Apps checkout. Install its voice-common server
dependencies in the LiveKit virtual environment. Run the two service commands
sequentially. The demo runner uses up to three Gradium sockets, reads only the
public sample, and caches each trial atomically under `/tmp/reecall-latency/runs`.
Rerun after interruption. Change `--revision` after changing the demo or settings.

```bash
./run bench_hf
./run bench_turns --groups hf --profiles cloud silero480 adaptive energy
PYTHONPATH="$DEMO_APPS/voice-common" ../../.venv/bin/python bench_demo.py
PYTHONPATH="$DEMO_APPS/voice-common" ../../.venv/bin/python bench_demo.py --report
```
