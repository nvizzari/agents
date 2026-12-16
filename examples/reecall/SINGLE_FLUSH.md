# Speculative flush modes in Gradium STT

Select `gradium.STT(speculative_flush="padded_gated")` or
`gradium.STT(speculative_flush="learned")` with a LiveKit turn detector.
The [Reecall example](README.md#choosing-when-to-flush-gradium-stt) exposes both
as turn profiles. Speculation is off by default.

## Built-in modes

These results use the plugin directly. The control was the cached `silero480`
run on the same 35 completed turns, 35 pauses and 25 generated overlaps.
Timings are milliseconds from the annotated speech end. Gradium STT and
LiveKit Cloud turn detection ran live. Reply generation used a simulated 200 ms
LLM and 90 ms TTS. The two plugin modes ran together in a later batch.

| Profile | Median commit | Median first audio | p90 first audio | Median paired audio saving | Wrong starts | Word edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `padded_gated` | 745 | 841 | 1373 | 182 | 2/35 | 49/288 |
| `learned` | 745 | 987 | 1225 | 52 | 2/35 | 50/288 |
| `silero480` | 745 | 1028 | 1297 | — | 2/35 | 48/288 |

The padded mode reused 26 of 35 early flushes. Its median reply was fastest,
but its p90 was slower than the control. The learned mode attempted 22 early
flushes and reused 20. Both modes paused on three of ten acknowledgements and
zero of five noise bursts. Each caught nine of ten deliberate interruptions.
All three profiles matched the final annotated word on 28 of 35 ends.
The small differences in edit counts and error rates need a larger independent
sample before drawing conclusions.

The padded mode gives the caller up to 480 ms after LiveKit's flush request to
resume when the three-second inactivity estimate is weak. It stopped both extra
wrong starts seen in the original prototype below. We chose the guard after
examining those mistakes, so this is a regression check on familiar clips.
The learned mode uses the model only to trigger an early STT flush. LiveKit
still decides when the agent may speak.

Run the fixture setup described [below](#reproduce) and then use the following
commands. The built-in profiles do not require a separate model export.

```bash
args=(--groups holdout test overlap --profiles silero480 padded_gated learned
      --revision single1 --workers 6 --audit)
./run bench_turns "${args[@]}"
./run bench_turns "${args[@]}" --report
```

As a separate smoke test, both profiles played a reply to the repository's
`hello_world.wav` with LiveKit Cloud Gemma and Gradium TTS. Both reached the
2.5 s endpointing cap and took about 2.6 s from detected speech end to first
audio. An earlier transcript cannot shorten an explicit wait for turn completion.

## Original single-turn prototype

The following measurements predate the playback guard in the plugin. The
`single_*` names below refer to benchmark adapters, not selectable agent modes.

### Can one Gradium flush serve both a draft and a final transcript?

Yes, on 27 of 35 completed turns with four extra decoder frames. In the fastest
configuration the agent played its first audio a median **188 ms earlier** than
`silero480` on the same clips. Median time saved to commit was only **2 ms**.
The LLM got to work while LiveKit was still deciding whether the caller had
finished. That also made two more premature replies audible.

Keep `silero480` as the reference for now. Of the alternatives, `single_model`
had the best result at the same observed interruption count. It saved a median
47 ms to first audio and had the same word edit count on every clip. The sample
is too small to establish equal error rates.

### Paired results

We replayed the same 35 completed turns, 35 pauses with more speech to come,
and 25 synthetic overlaps for each profile. The clips came from the
[holdout and test sets](horizons/README.md). Gradium STT and LiveKit Cloud v1
were live. The LLM took a fixed 200 ms and TTS took 90 ms. No room, network
playout or real generation time is included. Times are milliseconds after the
annotated speech end. The first three configurations tested were `silero480`,
`single` and `single_model`. We tested padding and gating in subsequent batches
after observing late words in the first batch. All 35 completed turns reached
playback in every run.

| Profile | Median commit | p90 commit | Median first audio | p90 first audio | Median paired audio saving | Wrong starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_gated` | 737 | 1093 | 840 | 1361 | 188 | 4/35 |
| `single_padded` | 729 | 1076 | 855 | 1348 | 183 | 4/35 |
| `single_model` | 742 | 1030 | 993 | 1218 | 47 | 2/35 |
| `single` | 727 | 1014 | 1002 | 1252 | 28 | 2/35 |
| `silero480` | 745 | 1015 | 1028 | 1297 | — | 2/35 |

Paired savings are the median of the differences for individual clips. A
difference between column medians can give a different answer. For
`single_gated`, 25 ends were over 100 ms faster and three were over 100 ms
slower. Its first flush, LLM request and confirmed transcript arrived at
medians of 122, 540 and 619 ms. With `silero480`, LiveKit requested a flush at
487 ms, the LLM started at 711 ms and the confirmed transcript arrived at 732 ms.
These separate medians should not be added.

All five profiles committed before resumption on the same four unfinished turns.
A wrong start means playback began before resumption or within 400 ms afterwards.
On the two extra mistakes with `single_gated`, playback started 41 ms before
the caller resumed and 78 ms after resumption. With `silero480`, LiveKit had time
to cancel both. Across the synthetic overlaps every profile paused on three of
ten acknowledgements and zero of five noise bursts, and caught nine of ten
deliberate interruptions. See the [scoring rules](EXPERIMENTS.md#what-the-numbers-mean).

### What the early flush changes

The [replay adapter](single_flush.py) keeps Silero, LiveKit Cloud endpointing,
adaptive interruptions and the acknowledgement filter from `silero480`.
It disables Gradium's automatic VAD flush so every server reply corresponds to
a request that the adapter can identify. It makes one speculative attempt per
clip and keeps sending microphone audio on that socket.

* **single** arms after 100 ms above RMS 300 and flushes after 300 ms of quiet.
  The acknowledgement supplies a preview. LiveKit must request a transcript
  before the adapter can publish the final. The adapter allows at least 80 ms
  after the acknowledgement for corrections. Renewed voice, a new word or an
  empty result invalidates the preview. In that case the adapter requests the
  remaining words and combines the two segments. If LiveKit asks first, it
  uses the ordinary manual flush.
* **single_model** uses the [learned horizon score](horizons/README.md) to
  decide when to flush. It requires a score of at least 0.75 and 100 ms of
  quiet after 100 ms of speech at a threshold of −42 dBFS. LiveKit still decides
  when to speak.
* **single_padded** adds `additional_flush_frames=4` to the energy version.
  Gradium processes four extra frames of silence during a flush. This takes
  extra decoding time and can return words that would otherwise arrive after
  acknowledgement. The streaming delay stays at six frames.
* **single_gated** uses the same padding but keeps the transcript private until
  LiveKit asks for it. If the 80 ms correction window has passed, the adapter
  sends the final directly. Otherwise it releases the draft during the remaining
  wait. This reduced LLM requests on unfinished turns from 33 to 13.

| Profile | Early flushes on ends | Early results used as final | Corrective flushes | LLM requests on ends | LLM requests on pauses | Word edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `silero480` | — | — | — | 41 | 14 | 48/288 |
| `single` | 35 | 13 | 22 | 51 | 39 | 49/288 |
| `single_model` | 22 | 19 | 3 | 38 | 16 | 48/288 |
| `single_padded` | 35 | 27 | 8 | 35 | 33 | 48/288 |
| `single_gated` | 35 | 27 | 8 | 35 | 13 | 49/288 |

In `single`, 16 of 22 corrections followed another word and six followed voice
activity. With padding, all eight followed voice activity. The word audit counts
insertions, deletions and substitutions against the annotation after case folding
and splitting into words. With `single_gated` one clip improved and two got worse.
The last word matched on 28/35 ends for every profile except `single` (27/35).
No new words arrived between commitment and 600 ms after playback began.
A missing word can still go unobserved, which is why the annotation check matters.

This is a one-turn benchmark adapter. It assumes 20 ms frames, ordered replies and
a fresh stream per clip. A production stream would need to associate previews
with Gradium flush IDs across retries, reset state after each turn, and preserve
the backchannel filter across a split phrase. A longer real LLM delay could
change both the head start and how often LiveKit cancels playback in time.

## Reproduce

Use the [Reecall setup](README.md) and [horizon study](horizons/README.md#run-the-experiment)
to prepare the public clips, environment and exported model. Run from
`examples/reecall`. The model is needed only for `single_model`. The command
uses at most six Gradium sockets. Run the fixture generator separately.

```bash
./run bench_overlap
args=(--groups holdout test overlap --profiles silero480 single single_model
      single_padded single_gated --horizon-model "$HORIZON_CACHE/expanded.json"
      --revision single1 --workers 6 --audit)
./run bench_turns "${args[@]}"
./run bench_turns "${args[@]}" --report
```

The runner writes each completed trial atomically. Stop with Ctrl-C and repeat
the command to resume. Use a new revision after changing the implementation.
The report reads only cached trials. Audit mode records word counts and edit
distances without saving transcript text.
