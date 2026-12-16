# Using Gradium’s inactivity estimates in LiveKit

Keep `silero480` for the Reecall example. The [learned detector](horizons/README.md)
recognized many completed turns early, but a missed ending often made the caller
wait 1.5 seconds. Lowering its cutoff brought the median close to LiveKit Cloud
and gave up most of the protection against speaking too soon.

## Paired replay

We replayed the same 35 completed turns, 35 pauses followed by more speech and
25 synthetic overlaps with each configuration. The public clips come from the
`holdout` and `test` sets. None were used for training. The 0.75 cutoff came from
training. We tried 0.60 after looking at the results, so treat it as exploratory.

Times are milliseconds from the annotated end of speech. Commit is the first
`on_user_turn_completed` call. First audio includes a simulated 200 ms LLM and
90 ms TTS. Gradium STT and LiveKit Cloud services were live. We ran the batches
separately, so small differences can reflect service variation. Every completed
turn reached playback in all four configurations.

| Detector | Median commit | p90 commit | Median first audio | Wrong starts | Backchannels that paused playback | Late text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cloud v1, `balanced` | 595 | 855 | 886 | 5/35 | 5/10 | 3/35 |
| Gradium horizons, 0.60 | 600 | 1518 | 892 | 4/35 | 5/10 | 3/35 |
| Cloud v1, `silero480` | 730 | 1012 | 1021 | 1/35 | 3/10 | 0/35 |
| Gradium horizons, 0.75 | 744 | 1528 | 1035 | 0/35 | 5/10 | 3/35 |

A wrong start means playback began before the caller resumed or within 400 ms
afterwards. A commit can be cancelled before the first audio. There were 7, 7,
3 and 0 commits before resumption in table order. Zero wrong starts in 35 pauses
still allows considerable uncertainty. The clips contain short utterances and
pauses of roughly 0.6 to 1.3 seconds. Longer pauses could cross the fallback delay.

Late text means a nonempty transcript arrived between commitment and playback.
The last word matched the annotation on 28/35 turns with `silero480` and 26/35
with the other settings. All four configurations ignored five noise bursts
and caught nine of ten deliberate interruptions. Median time to pause for a
deliberate interruption was 307, 313, 268 and 312 ms respectively. See the
[scoring rules](EXPERIMENTS.md#what-the-numbers-mean) for the observation windows.

## Why an early prediction can still lead to a slow reply

The [streaming detector](horizon_detector.py) observes four inactivity probabilities
every 80 ms on the existing Gradium STT connection. It combines the last five
steps with 20 ms RMS measurements. One detector and one STT instance belong to a
single agent session. The detector clears its probability history after a gap in
step indices and cancels pending predictions when speech resumes.

Both `horizon` and `balanced` use Silero with 100 ms of speech and 300 ms of silence,
fixed 300–1500 ms endpointing and LiveKit adaptive interruptions. Silero decides
when to ask for a verdict. The learned detector uses a fresh score at speech end
or waits up to 160 ms for a higher one. This gate explains why four offline false
signals at 0.75 did not result in four audible interruptions. The separate live
replay also changes audio framing and flush timing.

On a negative prediction, LiveKit waits until halfway through the maximum delay
to request a transcript, then allows the rest of the delay before commitment.
At 0.75, 14 of 35 completed turns took at least 1.4 seconds to commit. At 0.60,
eight still did. No prediction timed out. The long tail came from negative
decisions. `silero480` is a reference for the whole configuration. It also changes
the silence window, endpointing delays and acknowledgement filter.

## Starting a draft early

A separate prototype kept `silero480` in charge of playback. It armed after
100 ms above −42 dBFS and requested one extra Gradium flush after 100 ms below
that level and a score of at least 0.75. The acknowledgement supplied a
`PREFLIGHT_TRANSCRIPT` while the stream kept accumulating words. LiveKit still
requested a final flush at its usual time.

On the same 70 public clips the prototype sent 21 early requests on ends and
three on pauses. On 17 ends the LLM started before final text and no second
request was needed. The median time to commit rose from 730 to 814 ms.
Median first audio moved from 1021 to 1010 ms. Comparing each clip to itself,
the median cost was 76 ms to commit and the median saving was 26 ms to audio.
There were two wrong starts instead of one. This small gain does not justify
adding a second flush to the plugin. The prototype was a separate timing probe
and is excluded from the reusable detector below.

We then [tested a single speculative flush](SINGLE_FLUSH.md). The best median
saving was 188 ms to first audio, with two more wrong starts. The model-triggered
variant saved 47 ms at the same observed wrong-start count as the control.

## Reproduce the detector comparison

From `examples/reecall`, follow the [training instructions](horizons/README.md#run-the-experiment)
to populate `EVAL_DIR` and export the model to `HORIZON_CACHE`. Generate the
[overlap fixtures](EXPERIMENTS.md#reproduce-the-comparison) once. Run the commands
in sequence so the different runners do not compete for Gradium sockets.

```bash
./run bench_overlap
for cutoff in 0.75 0.60; do
  args=(--groups holdout test overlap --profiles horizon balanced silero480
        --horizon-model "$HORIZON_CACHE/expanded.json" --horizon-threshold "$cutoff")
  ./run bench_turns "${args[@]}" --workers 8
  ./run bench_turns "${args[@]}" --report
done
```

The runner caches each completed clip, including the model hash and cutoff in
the cache key. Stop with Ctrl-C and repeat the same command to resume. Use
`--revision` to invalidate old trials after changing the implementation.
The classifier runs locally with NumPy. Adaptive interruptions still require
LiveKit Cloud. To try the detector with the same settings in an agent, use the
following code from the example directory with your own LLM and TTS instances.

```python
import os
from pathlib import Path

from horizon_detector import HorizonDetector
from horizons.predict import Predictor
from turn_profiles import Profile

from livekit.agents import AgentSession
from livekit.plugins import gradium

profile = Profile(detector="vad")
recognizer = gradium.STT()
model = Predictor.load(Path(os.environ["HORIZON_CACHE"]) / "expanded.json")
handling = profile.handling()
handling["turn_detection"] = HorizonDetector(recognizer, model)
session = AgentSession(
    stt=recognizer, vad=profile.make_vad(), turn_handling=handling, llm=llm, tts=tts
)
```
