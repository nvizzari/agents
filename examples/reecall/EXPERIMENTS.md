# Reecall turn latency and interruptions

Start with `REECALL_TURN_PROFILE=silero480`. It keeps LiveKit's calibrated Cloud
turn detector and adaptive interruptions, shortens Silero's silence window from
550 to 480 ms and sets a 720 ms minimum endpointing delay. An opt-in Gradium STT
callback checks Reecall's acknowledgement list while the agent speaks. The
agent still pauses immediately if LiveKit detects an interruption from audio.

The faster `adaptive` profile uses 400 ms of silence and a 650 ms minimum.
The `bounded` profile also lowers the maximum delay from 2.5 to 1.5 seconds.
Both can commit a partial transcript, particularly when callers dictate numbers.
Use `both` if uninterrupted playback matters more than responding quickly to
a request to stop. The existing agent and plugin defaults are unchanged.

## Paired results

We replayed the same 30 completed turns, 30 unfinished turns and 25 generated
overlaps for each row. Times are milliseconds. Lower is better except for
deliberate interruptions detected. No noise burst paused playback.

| Profile | Median | p90 | Acknowledgements that paused playback | Wrong starts | Deliberate interruptions detected | Median time to pause |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `quick` | 606 | 2491 | 1/10 | 6/30 | 10/10 | 1144 |
| `both` | 656 | 701 | 0/10 | 3/30 | 9/10 | 1184 |
| `filtered` | 658 | 692 | 1/10 | 5/30 | 10/10 | 1142 |
| `adaptive` | 659 | 709 | 3/10 | 2/30 | 9/10 | 249 |
| `bounded` | 659 | 709 | 3/10 | 2/30 | 9/10 | 264 |
| `responsive` | 704 | 2488 | 3/10 | 1/30 | 9/10 | 250 |
| `silero480` | 726 | 774 | 3/10 | 2/30 | 9/10 | 268 |
| `cloud` baseline | 823 | 909 | 5/10 | 2/30 | 9/10 | 250 |

With `silero480`, the median fell by 97 ms. All 30 completed turns were faster
than the Cloud baseline, with a median paired saving of 92 ms. The median time to
the STT flush fell from 580 to 486 ms and the median final transcript time from
817 to 702 ms. Neither profile received additional text after the first commit
during the observation window. Both started playback during the same two long
English pauses. The faster profile committed before resumption six times, up from
three. The session prevented four of those six replies from reaching playback.
A faster LLM or TTS could change that result.

The `adaptive` and `filtered` settings each received more text after committing two
of the 30 completed turns. On one French clip containing a number, `bounded` and
`responsive` each committed a second fragment as a separate turn. The transcript
check matters even when the audio response starts on time.

All eight profiles matched the annotated last word on 25 of 30 turns. LiveKit
missed the short Portuguese stop command on the six profiles with adaptive
interruptions. One Cloud prediction timed out on `both` and the session used its
endpointing delay. We kept that trial. Differences of a few milliseconds or a
single example are too small to rank reliably.

A separate full-pipeline check used the repository's English `hello_world.wav`,
LiveKit Cloud Gemma and Gradium TTS. The detector waited until the maximum
delay. Time from WAV end to first audio was 2613 ms for `cloud`, 2608 ms for
`silero480`, 2614 ms for
`adaptive`, 2616 ms for `both` and 1610 ms for `bounded`. That is one replay
per setting. The sampled pauses lasted 600–1300 ms, so they cannot tell us how
often the shorter cap would interrupt someone thinking for longer than 1.5 seconds.

## Alternatives

The initial 20 ends and 20 unfinished turns let us screen cheaper or faster
options. Compare the rows within this table. The larger comparison above includes
another ten examples of each kind.

| Profile | Turn detector and silence window | Median | p90 | Wrong starts | Last word matched |
| --- | --- | ---: | ---: | ---: | ---: |
| `energy` | Gradium energy alone, 300 ms | 354 | 478 | 20/20 | 9/20 |
| `hybrid` | Energy at RMS 100, 360 ms and Cloud v1 | 478 | 887 | 3/20 | 16/20 |
| `fast` | Silero alone, 300 ms | 540 | 575 | 15/20 | 18/20 |
| `balanced` | Silero 300 ms and Cloud v1 | 560 | 610 | 4/20 | 18/20 |
| `careful` | Silero 300 ms and Cloud v1 at 0.7 | 582 | 642 | 3/20 | 19/20 |
| `adaptive` | Silero 400 ms and Cloud v1 | 646 | 699 | 1/20 | 19/20 |
| `guard` | Silero alone, 300 ms and an 800 ms minimum delay | 776 | 829 | 15/20 | 18/20 |
| `cloud` | Silero 550 ms and Cloud v1 | 820 | 894 | 1/20 | 19/20 |
| `standalone` | Silero 550 ms and local v1-mini | 875 | 1116 | 2/20 | 19/20 |
| `mini` | Silero 300 ms and local v1-mini | 890 | 1023 | 3/20 | 19/20 |

Energy alone often flushed before the caller finished. The hybrid also logged
late transcripts. A fixed delay with Silero still allowed speculative replies
to start playback when the delay expired. Raising Cloud's threshold to 0.7
looked promising in the initial screen, but on the second sample three of ten
completed turns hit the 2.5-second cap with both `quick` and `responsive`.

The `plain` control used VAD interruptions and stopped for all ten acknowledgements.
The `two_words` control ignored every acknowledgement and missed all five one-word
stop commands. The lexical profiles use the existing Reecall word lists instead.
The `filtered` and `quick` profiles use VAD interruptions and require one recognized
word. The `both` profile combines that word requirement with adaptive interruptions.
The [profile definitions](turn_profiles.py) specify every timing and threshold.

## What the numbers mean

Each clip runs in a fresh LiveKit AgentSession. A paced microphone sends 20 ms frames to
real Gradium STT with six frames of model delay. The default model rejected four and five
frames in setup. The benchmark pins LiveKit Cloud `v1` or local `v1-mini` explicitly.
Cloud trials disable local fallback. LiveKit adaptive interruption detection runs on
Cloud even when EOT runs locally. Trials run in shuffled order within each batch.

* **Latency** runs from the annotated speech end to the first `on_user_turn_completed`
  callback. It includes STT finalization and turn handling. We use the first commit,
  count early or missing commits separately and report linearly interpolated percentiles.
  An end clip runs up to 3.05 seconds past the annotation. All scored end clips committed.
* **Wrong starts** count the first playback event on a turn where the caller continued.
  Replay includes 400 ms after speech resumes to catch the agent talking over the caller.
  A commit before resumption counts separately, even if the session cancels its reply.
  A fixed 200 ms LLM and 90 ms TTS simulate the response, including speculative requests.
  This makes the playback comparison repeatable. A production model can change these counts.
* **Backchannel failures** count any pause or interruption of an ongoing simulated reply.
  Ten synthetic acknowledgements and five 140 ms noise bursts start 1.3 seconds into
  playout. **Deliberate interruptions** count actual speech-handle interruptions on five
  stop commands and five longer corrections. Pause time starts at the overlap clip's first
  sample. The runner observes each overlap through 1.75 seconds after the clip or until
  interruption. The simulated agent plays silence, with echo cancellation warmup disabled.
* **Suffix** checks the last word of the first committed transcript against the annotation,
  ignoring case and punctuation. It catches some truncated transcripts. It is a rough check,
  and cannot distinguish early truncation from transcription or alignment errors.
  **Late** counts turns with another nonempty preflight or final transcript after the
  first commit. This is a lower bound because the replay ends when playback starts.

The public sample comes from [LiveKit's EoT Benchmark](https://huggingface.co/datasets/livekit/eot-bench-data)
(CC BY 4.0, revision `ae834af9e9bddf73d1f550c190aaeb99bf31f523`). The sampler crops
the first substantial pause and the speech around it. Each of English, French, German,
Spanish and Portuguese contributes four completed turns and four pauses followed by
more speech. A second page contributes two more of each per language. The trials favor
short utterances and long pauses. These counts cannot estimate production error rates.
The second page informed later tuning, so treat this as exploratory evidence.

## Reproduce the comparison

Use the [Reecall setup](README.md) with NumPy and SciPy installed. Run from
`examples/reecall` on Linux or macOS. The lexical profiles use the Demo-Apps
`voice_common.turn_taking.is_backchannel` rules. The recorded run used Demo-Apps
`b5d52fc`. No credentials or recordings belong in the repository.

```bash
export REECALL_ENV="$HOME/.bench"
export EVAL_DIR="/tmp/reecall-eval"
./run bench_hf
./run bench_hf --holdout
./run bench_overlap

profiles="cloud adaptive bounded both filtered quick responsive silero480"
./run bench_turns --groups hf holdout overlap --profiles $profiles --workers 8
for criterion in latency backchannel wrong; do
  ./run bench_turns --groups hf holdout overlap --profiles $profiles --report --sort "$criterion"
done
```

The two service runners take an exclusive lock in the same cache directory.
Overlap generation uses at most four concurrent Gradium TTS requests. Each replay worker
uses one Gradium STT socket. The default is eight workers and the maximum is ten.
The limit applies to a single cache directory. Leave capacity for any other clients
using the same key. The public audio and generated overlaps go to real services.

Use `--limit 2` for a smoke test of the first two clips per group. Stop with Ctrl-C
and rerun the same command. Each finished trial is written atomically. Keys include
the profile settings, manifest entry, PCM and `--revision`. Change the revision when
changing code, models or external word lists. Use a fresh cache directory to regenerate
the synthesized clips after changing prompts or voices. Provider errors and microphone
scheduling delays above 80 ms require a retry. Rerun with fewer workers if necessary.
The report only reads cached results and refuses an incomplete comparison.

For the initial screen, use `--groups hf overlap` with the initial profile names above.
Use `--groups overlap --profiles plain two_words` for the two interruption controls.
Repeat the same command with `--report` to score it. To test the full LLM and TTS
pipeline, use `REECALL_TURN_PROFILE=silero480 ./run replay ../../tests/test_realtime/hello_world.wav`.

## Offline check on DavidAI

```bash
./run bench_david
./run bench_local
```

These commands read the local 2025-11-10 snapshot, infer labels from aligned words
and speaker changes, and cache 60 clips and their VAD events locally. The service
runner accepts only the public and generated groups. The private clips cover 32
conversations and 42 speakers. Each category has 15 examples. A pause followed
by more speech from the same person is a likely hold. A short utterance during
continued partner speech is a likely backchannel. These labels can be wrong.

| Local detector | First speech end, median | End before resumption | Acknowledgements passing a 500 ms speech gate | Takeovers passing the gate |
| --- | ---: | ---: | ---: | ---: |
| Silero 550 ms | 752 ms | 1/15 | 8/15 | 15/15 |
| Silero 400 ms | 584 ms | 2/15 | 8/15 | 15/15 |
| Silero 300 ms | 488 ms | 6/15 | 8/15 | 15/15 |
| Energy 360 ms, RMS 100 | 420 ms | 5/15 | 5/15 | 15/15 |
| Energy 300 ms, RMS 300 | 340 ms | 9/15 | 5/15 | 15/15 |

Silero at 550 ms missed one end. The other detectors found all 15. These are local
speech boundaries and duration checks. They do not measure Cloud decisions or agent playback.
