# Predicting turn endings from Gradium VAD steps

Recent changes in the four inactivity probabilities helped identify completed turns
early. Adding energy improved coverage further. The combined model detected 20 of
35 ends within 480 ms, compared with 12 for the best single horizon. It also
misclassified four pauses, twice as many as that simple rule. A high score is a
candidate for starting work early. Silence alone is poor evidence that the caller
has finished speaking.

These are times to the **first detector signal**. They exclude the STT flush,
transcript confirmation, reply generation and playback. See the [paired LiveKit
replay](../HORIZON_REPLAY.md) for what happens inside an agent session.

## Results on 70 held-out clips

Each row uses the same 35 completed turns and 35 pauses followed by more speech.
The first trigger wins, including mistakes before the annotation. The median covers
only correct detections within 900 ms. The two coverage columns show how many ends
the rule missed or detected later. A hold error is a trigger before speech resumes.
These are early decisions, not observed interruptions of agent playback.

| Signal | Cutoff | Ends by 480 ms | Ends by 900 ms | Median among hits | Hold errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Energy alone, RMS 300 and 300 ms of silence | — | 29 | 29 | 160 ms | 35 |
| Gradium 2 s horizon after first word | 0.90 | 3 | 11 | 539 ms | 0 |
| Gradium 3 s horizon after voice onset | 0.70 | 12 | 25 | 489 ms | 2 |
| Same horizon, three consecutive steps | 0.60 | 4 | 23 | 567 ms | 4 |
| Current probabilities and energy | 0.675 | 10 | 18 | 469 ms | 0 |
| Five steps of probabilities | 0.825 | 16 | 17 | 371 ms | 3 |
| Five steps and energy | 0.75 | 20 | 23 | 379 ms | 4 |
| Same inputs, shallow Extra Trees | 0.80 | 10 | 15 | 459 ms | 2 |

Energy alone also fired before the annotated end on six completed turns. No other
row did. On the 21 ends detected within 900 ms by both the combined model and
the single 3 s horizon, the median paired advantage was 81 ms. The 3 s rule
caught more ends by 900 ms and made fewer mistakes. A trained model did not win
on every measure.

The combined model's 0.75 cutoff came from grouped cross-validation on the training
clips. On the original 20 held-out clips it caught 5/10 ends within 900 ms and
fired on 1/10 holds. On 50 fresh clips it caught 18/25 ends and fired on 3/25 holds.
That gives 23 correct detections out of 27 signals on the balanced sample.
The **exploratory** 0.85 cutoff caught 14/35 ends and fired on 0/35 holds.
Even with zero observed errors, a 95% Wilson interval extends to about 10%.
Neither the score nor its precision should be interpreted as a calibrated
probability on real calls.

## Inputs and timing

We streamed public [LiveKit EoT Benchmark](https://huggingface.co/datasets/livekit/eot-bench-data)
clips (CC BY 4.0) over the Gradium STT socket using the default model, six frames
of delay, 24 kHz mono PCM16 and no manual flush. Each 80 ms frame was sent only
after its scheduled end. The service returned inactivity probabilities for
0.5, 1, 2 and 3 seconds. We discarded warmup steps with zero processed duration.
Receipt lag relative to cumulative audio was 50 ms at the median and 61 ms at p90.
The scoring clock starts at the clip's first sample after 400 ms of warmup.
It includes the observed service and network lag. We never backdate a decision
to the time encoded in a step.

The combined linear model reads the current four probabilities, their minimum,
maximum, mean and average change per step over two to five steps, and the gaps
between the shortest and longer horizons. It adds energy statistics over the last
80, 160, 320 and 480 ms and a volume drop relative to the preceding 1.2 seconds.
Only completed 20 ms RMS windows are available. Levels are clipped to between
−54 and −15 dBFS to limit the effect of zero padding. The model never sees
the annotation, language, transcript, file identity or time until resumption.

The sample covers English, French, German, Spanish and Portuguese.
We trained on 96 clips from the `hf` and `extra` groups, then evaluated separately on
`holdout` and `test`. English turns sharing a recording prefix stay together.
Other rows use the recording ID. No recording key crosses groups. Speaker identities
are unavailable, so speaker independence is unverified. Pauses span 600–1300 ms,
and quiet recordings dominate. Results may change in noise or on longer pauses.

Training assigns each clip one unit of weight before the annotated pause and two
during it. We exclude the interval from 50 ms before to 120 ms after the boundary.
Positive examples come from completed turns up to 800 ms after the end. Hold
examples stop at resumption. Five-fold grouped predictions select the cutoff that
detects the most ends by 600 ms while allowing at most one premature end and
five false holds on the training set. Each model gets its own cutoff.
The learned energy-only and single-step probability-only models abstained under
this constraint. The raw horizon rules use 100 ms of voice above RMS 300 to arm.
The default Gradium rule instead waits for its first text message.

## Bundled classifier

The Gradium plugin ships the combined model as
[`_horizons.json`](../../../livekit-plugins/livekit-plugins-gradium/livekit/plugins/gradium/_horizons.json).
The file is the unmodified `expanded.json` export from the recipe below. The
classifier uses the 0.75 cutoff to request an early transcript. It does not
replace LiveKit’s turn detector. Use `gradium.STT(speculative_flush="learned")`
to run it without the training environment.

## Run the experiment

From `examples/reecall`, use the repository environment with NumPy, SciPy,
scikit-learn, aiohttp and python-dotenv. The sample and capture scripts cache
each completed clip. Stop with Ctrl-C and rerun the command to resume. The
capture runner locks its cache directory and permits at most seven concurrent
sockets. Other clients using the key need their own share of the connection budget.

```bash
export REECALL_ENV="$HOME/.bench"
export EVAL_DIR=/tmp/reecall-eval
export HORIZON_CACHE=/tmp/reecall-horizons
./run bench_hf
./run bench_hf --holdout
../../.venv/bin/python horizons/sample.py
../../.venv/bin/python horizons/capture.py --groups hf extra holdout test --workers 7
../../.venv/bin/python horizons/evaluate.py
```

The public dataset revision is pinned in [bench_hf.py](../bench_hf.py). The
additional samples use offsets 160 and 240 in each language. Capture caches
probabilities, energy, arrival times and labels. It omits transcript text and
credentials. Use a new `HORIZON_CACHE` when changing the model or capture logic.
Evaluation runs offline, exports `$HORIZON_CACHE/expanded.json` and checks that
the streaming scorer reproduces the held-out predictions. Inference requires
only NumPy. Keep one history per stream and clear it after a reconnect, a missing
step or a turn reset.
