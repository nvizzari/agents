# Gradium end-of-turn tools: data, scorer, simulator, presets

Scripts that produce the scorer weights in
`livekit/plugins/gradium/stt_v2/weights/`, the test fixture
`tests/gradium_scorer_steps.json`, and the presets stored in each weights file. They
are not part of the wheel.

Everything under `data/` is generated, git-ignored, and can be deleted.

| Script | What it does | Needs the API |
|---|---|---|
| `download.py` | eot-bench validation parquet files at the pinned revision | no (Hugging Face) |
| `collect.py` | replays turns through production Gradium and records every message | yes |
| `train.py` | trains, evaluates and exports the scorer weights | no |
| `simulate.py` | replays recordings through the plugin's `TurnMachine`; calibrates presets | no |
| `live_check.py` | end-to-end check of `STTv2` at real-time pacing | yes |
| `visualize.py` | draws recorded turns as the plugin saw them: audio, state, probabilities, scores | no |
| `noise.py` | pink and babble noise for the noisy replays (a library) | no |
| `export_encoder.py` | exports the acoustic model's Whisper-tiny encoder to int8 ONNX | no (Hugging Face) |

## Environment

Run from the repository root, in the workspace environment plus the research
dependencies, so `livekit.plugins.gradium.stt_v2` is the code in this checkout:

```bash
alias eot='uv run --no-sync --with scikit-learn --with pandas --with pyarrow \
  --with librosa --with soundfile --with huggingface_hub --with onnxruntime python -I'
```

Scoring uses an [eot-bench](https://github.com/livekit/eot-bench) checkout, found at
`$EOT_BENCH` (required), for its span grid, policy sweep and committed
reference predictions. Audio is resampled with the bench's own code, so the turns sent to
Gradium are byte-identical to an eot-bench run.

`collect.py` and `live_check.py` need `GRADIUM_API_KEY` in the environment. The key
is never printed.

## Looking at a turn

`visualize.py` replays recorded turns through the plugin's `TurnMachine` (the same replay
as `simulate.py`, with its limits on exactness) and writes one self-contained HTML page
under `data/viz/`. Each turn is drawn on four time-aligned panels:

- the audio, with the annotated silences, the transcript and the turn's events: flushes,
  preflights, the predicted and the annotated end of turn;
- the predictor's state;
- Gradium's four inactivity probabilities;
- the score the predictor reads, with the preset's thresholds. With `--scorer acoustic`
  the acoustic score and the Gradium-only score are drawn next to it.

```bash
# six random English turns of a machine-mode recording, with the profile it recorded
eot livekit-plugins/livekit-plugins-gradium/tools/eot/visualize.py --tag pf-balanced-en --lang en
# the short turns the balanced preset ends latest
eot livekit-plugins/livekit-plugins-gradium/tools/eot/visualize.py --tag passive --lang en \
  --preset balanced --pick slow --cohort short_turns
# named turns, acoustic trees
eot livekit-plugins/livekit-plugins-gradium/tools/eot/visualize.py --tag passive --lang en \
  --scorer acoustic --id <turn id> <turn id>
```

`--pick` is `random`, `slow` (latest decisions), `cut` (a false cut-off) or `wasted` (a
preflight followed by a resume); the last three replay every candidate turn first, about
a minute for English. The page embeds the turns' audio, which comes from the benchmark
dataset: pass `--no-audio` before sharing one.

## Re-computing the scorer weights (runbook)

Follow this when Gradium ships a new server model, when the server starts accepting a
language the weights were not trained with, or when the model delay changes. It needs no
knowledge of the code. Every command runs from the repository root with the `eot` alias.

### 1. Is it needed?

The weights are tied to one server model and one model delay. Re-compute when any of
these holds:

- **The server model changed.** Each session starts with a `ready` message whose
  `model_ext` names the model. The weights record the model they were trained against:

  ```bash
  eot -c "from livekit.plugins.gradium.stt_v2.scorer import load_weights; \
  w = load_weights('default'); print(w.model, w.meta['delay_in_frames'])"
  # 933b5345@150 10   (current weights)
  ```

  When the two differ, the plugin keeps running on the `min(p2, p3)` fallback with the
  fallback's own preset thresholds, and logs once per stream, at warning level:

  ```text
  Gradium scorer weights 'gradium-eot-xling-v1' were trained for model '933b5345@150' but the server runs '<new model>', using the min(p2, p3) fallback
  ```

  Nothing breaks, but turn-taking is slower: on English, 1,060 ms instead of 874 ms mean
  latency at a 5% false cut-off budget on the harness grid.
- **A new language.** The server accepts a hint for a benchmark language that was
  collected as `any` (`ANY_HINT_LANGUAGES` in `collect.py`). Its recordings change, so its training data must
  be collected again.
- **The model delay changed.** The presets send `delay_in_frames=10`, and the word-timing
  features were learned at that delay. Changing the preset's delay, or a change of what
  the server does with it, needs new data at the new delay.

### 2. Prerequisites

- **API key**: production `GRADIUM_API_KEY`. One key allows 12 concurrent sessions; a
  13th is refused with close code 1008. `collect.py` retries refused sessions with a
  back-off. Leave room if anything else uses the key: `--concurrency 6` is the default.
- **Dataset**: `livekit/eot-bench-data`, validation split, pinned at revision
  `ae834af9e9bddf73d1f550c190aaeb99bf31f523` (`common.REVISION`). The `full` revision is
  not public; the validation split is the only training data. About 2 GB.
- **Volume**: 7,342 turns in 14 languages, 19.75 hours of audio, sent twice (passive and
  flush mode). At 12 sessions, English (2,288 turns) took 10 min
  passive and 12.6 min in flush mode, so a full pass takes about 35 min passive and
  45 min flush at 12 sessions, twice that at 6.
- **Disk**: about 2.3 GB under `data/` (parquet, recordings, cached feature tables).

### 3. Steps

1. **Download** (once per dataset revision):

   ```bash
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/download.py
   ```

2. **Collect passive streams.** Audio is sent as fast as the socket takes it; the
   probabilities do not depend on pacing. Move the old recordings away first:
   `collect.py` appends and skips turns already recorded.

   ```bash
   mv livekit-plugins/livekit-plugins-gradium/tools/eot/data/raw \
      livekit-plugins/livekit-plugins-gradium/tools/eot/data/raw-<old model>
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/collect.py --mode passive \
     --concurrency 12 --delay-in-frames 10
   ```

3. **Train the passive policy weights** that decide where flush mode flushes:

   ```bash
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py --rebuild policy
   # writes data/policy.json (passive set only, trained on the 13 non-English languages)
   ```

4. **Collect flush-mode streams.** Audio is sent in lockstep, 160 ms ahead of the last
   step received (`--lead`). The passive score from step 3 opens a pause at 0.2
   (`--pause-threshold`); the first step at least 0.3 s into it (`--min-silence`) that
   scores 0.5 or more (`--eager-threshold`) sends a `flush`, and audio stops until
   `flushed`. One flush per pause, none before the first word. These are the training
   data for the `post_flush` weights. They depend on the passive score that chose the
   flush points, so **flush mode must be collected again whenever the passive weights
   change**, including after a server model change.

   ```bash
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/collect.py --mode flush \
     --weights livekit-plugins/livekit-plugins-gradium/tools/eot/data/policy.json \
     --concurrency 12 --delay-in-frames 10
   ```

5. **Evaluate** before exporting (prints the scorer comparison tables and
   writes `data/results_passive.json`, `data/results_flush.json`):

   ```bash
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py --rebuild report
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py report-flush
   ```

6. **Export the bundled weights and the test fixture:**

   ```bash
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py export
   ```

   This writes:
   - `stt_v2/weights/default.json` (`gradium-eot-all-v3`): trained on all 14 languages,
     English included, with the acoustic model. The plugin loads it under the name
     `default`. Every benchmark number it gives is in-sample; `train.py report` prints
     the honest estimate for English: out-of-fold by turn (5 folds, the other languages
     always in training). Evaluate it on a separate evalset.
   - `stt_v2/weights/all-languages.json` (`gradium-eot-all-v1.1`): the same training, the
     format 1 trees it shipped with, the same acoustic part.
   - `tests/gradium_scorer_steps.json`: the parity fixture (step 7).

   A weights file is a complete detector version: trees, the feature definitions they
   read (`feature_set`), and the presets calibrated for them (`presets`). An export
   carries over the presets of the file it replaces; they are stale until step 5.3. See
   "Weights file versions" below before changing the layout or a feature. The
   recorded `model` and `delay_in_frames` are copied from the `ready` messages of the
   recordings; `train.py` refuses to export when the recordings span more than one model
   or delay (a collection that straddled a server update). No value is typed by hand.

7. **Export the leave-one-language-out weights for eot-bench.** The bench adapter scores
   each language with weights that never saw it: `default.json` for English, and
   `<lang>.json` trained on the 13 other languages for every other one.

   ```bash
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py export-held-out \
     --out "$EOT_BENCH"/eot_harness/gradium_experimental_weights
   ```

   Training is seeded: re-running it on the same recordings gives byte-identical files.
   These files never ship in the plugin.

### 4. Adding a language

1. The plugin needs no change: it sends the user's `language` as given. If the language
   was collected as `any`, remove it from `ANY_HINT_LANGUAGES` in `collect.py` and from
   `GRADIUM_ANY_HINT_LANGUAGES` in eot-bench's `eot_harness/gradium_adapter.py`.
2. If it is a benchmark language (in `LANGUAGES` in `common.py`): its stream changes with
   the hint, so move its two recordings away (`data/raw/passive/<lang>.jsonl`,
   `data/raw/flush/<lang>.jsonl`), collect it again in both modes (`--lang <lang>`), and
   run steps 5 to 7. The other languages' recordings stay valid.
3. If the benchmark has no data for it: there is nothing to train or validate on. The weights still run on it, untested. Before claiming support,
   find conversational audio labelled with the same span procedure (end-of-turn and hold
   silences) and check the fallback and the learned score on it with `train.py report`
   after adding it to `LANGUAGES`. Until then, say in the docs that the language is
   transcribed but its turn-taking numbers are unmeasured.
4. To ship weights for some languages only, or a different set per language, write a
   per-language file (see "Per-language weights files" below). Every language the file
   leaves out runs the fallback.

### 5. Validation before shipping

1. **Parity test.** The pure-Python tree evaluator must reproduce scikit-learn. Step 6
   regenerates the fixture (`tests/gradium_scorer_steps.json`: a few held-out English
   turns with the scikit-learn score at every step); then:

   ```bash
   uv run python -m pytest tests/test_plugin_gradium_scorer.py -q
   ```

2. **Operating points.** Compare `train.py report` with the previous weights. Baseline
   (`933b5345@150`, English, held out, harness grid):

   | Score | Latency @ 2% | Latency @ 5% | Latency @ 10% | Cut-offs @ 300 ms | Cut-offs @ 600 ms |
   |---|---|---|---|---|---|
   | Fallback `min(p2, p3)` | 2129 ms | 1060 ms | 658 ms | 63.9% | 12.2% |
   | Learned, `default` | 1963 ms | 874 ms | 667 ms | 35.7% | 11.7% |

3. **Re-calibrate the presets.** Thresholds are tied to the weights and to the server
   model: a threshold tuned on one score scale is wrong on another. Re-run the
   calibration and the reports of "Simulator and presets" below, then write the tuned
   learned presets into the weights file:

   ```bash
   eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py set-presets \
     --weights default \
     --tuned livekit-plugins/livekit-plugins-gradium/tools/eot/data/sim/tune_learned_quiet_passive.json
   ```

   Pass several `--tuned` files to combine the passive calibration with the post-flush
   ones (`tune --from-recording`); later files win per eagerness level. The command
   validates the result and refuses presets tuned at another model delay. The fallback's
   presets have no file: copy them into `FALLBACK_PRESETS` in `stt_v2/profiles.py`.
4. **Re-run eot-bench** with its `GradiumExperimentalAdapter` and the new held-out weights; the
   English row must match `train.py report` within 20 ms at the 5% budget.
5. **Acceptance.** Ship new weights only when, on English held out: latency at the 5%
   budget is no worse than the fallback's on the same recordings and no worse than the
   previous weights by more than 30 ms (the noise level between feature sets); each
   recalibrated preset meets its false cut-off budget in the simulator report; the parity
   test and the Gradium test files pass; and the live check (below) passes on the new
   model.

### 6. Never

- Publish a benchmark number of the bundled weights without saying it is in-sample:
  they are trained on every benchmark language. Quote the out-of-fold estimate of
  `train.py report` next to it, or a separate evalset.
- Reuse preset thresholds across weight sets or server models. Re-calibrate.
- Change what an existing feature computes once weights trained on it are released.
  Files already deployed depend on it; see below.

## Acoustic model

`STTv2` with the `acoustic` extra also scores the audio it sends (`stt_v2/acoustic.py`):
an energy trigger fires once per silence, after 0.2 s at a step boundary; the
Whisper-tiny encoder (int8 ONNX, 8 s window) embeds the audio up to there, and a logistic
head turns the embedding into a probability, read by the scorer as `ac` / `ac_age` from
the next step until the silence ends. While a score is in effect, the weight set's
acoustic trees (`acoustic.sets.fused`, or its `post_flush` after a flush) score the step;
otherwise its format 1 trees do, so a stream on which the trigger never fires (steady
noise) is scored exactly as without the model. The acoustic trees have their own presets
(`acoustic.presets`).

The tools run the plugin's own trigger and encoder on each turn's audio and cache the
result under `data/derived/acoustic/<trigger>-<encoder sha>/` (`common.acoustic_events`):
about 10 minutes for the 14 languages on 8 cores. `train.py export` trains the head
out-of-fold on the training languages and writes format 3 files. Calibrate the acoustic
presets like the others, with `--scorer acoustic`, and write them with `set-presets
--acoustic`:

```bash
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --scorer acoustic tune --joint
eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py set-presets --weights default \
  --acoustic --tuned livekit-plugins/livekit-plugins-gradium/tools/eot/data/sim/tune_acoustic_passive.json
```

`collect.py --mode machine --scorer acoustic` records the acoustic machine live (the
scores are computed from the turn's audio and reach the machine before the step they
precede, as in the plugin); `simulate.py --scorer acoustic replay` replays it.

Re-exporting the encoder (`export_encoder.py`, needs PyTorch and transformers) changes
every embedding: weights files record the encoder's SHA-256 and the trigger version, and
the plugin runs without the acoustic model when either differs.

## Weights file versions

Users pin weights files, and a pinned file must keep the behaviour it shipped with.
Each kind of change has its own version in `stt_v2/scorer.py`:

| What changes | What to do |
|---|---|
| New trees or presets, same layout and features | Export under a new `name`. To keep the old behaviour available, ship the new file under a new file name and leave the old one in place. |
| A new feature | Add it to `FeatureWindow` under a new name. Files list the features they read, so older files are unaffected. |
| An existing feature must compute differently | Add a feature set: a new `FeatureWindow` class registered under a new number in `_FEATURE_SETS`, and set `FEATURE_SET` to it. The old class stays, frozen, for the files trained on it. |
| The file layout | Add a parser under a new number in `_PARSERS` and set `FORMAT_VERSION` (single set) or `PER_LANGUAGE_FORMAT_VERSION` to it. Existing parsers stay. |

Today there are three layouts, one feature set (1):

- format 1: one weight set, used for every language;
- format 2: one weight set per language under `languages`, each a format 1 file without
  its `format` field. Every set must share one server model and model delay;
- format 3: a format 1 file plus `acoustic` (encoder SHA-256, trigger version, head,
  presets and the `fused` and `post_flush` acoustic trees): `default.json`. Without the
  acoustic model it behaves as its format 1 part.

## Per-language weights files

A per-language file maps language codes to weight sets. The stream scores with the set
of its `language` (a regional code such as `fr-CA` uses `fr`) and runs the fallback for
a language with no set, without a warning. Train one, one set per `--entry`:

```bash
# fr trained on French turns only, de on German and Dutch
eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py export-per-language \
  --out path/to/weights.json --entry fr --entry de=de,nl
```

The command writes exactly the entries listed, replacing the file. Each entry carries
the presets of the file's previous entry for its code, or the bundled default's, and its
description names the benchmark languages it was trained on: its eot-bench numbers on
those are in-sample, so never publish them. Or assemble a file from single-set files,
such as the leave-one-language-out exports:

```bash
eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py merge \
  --out path/to/weights.json fr=held_out/fr.json de=held_out/de.json
```

Calibrate each entry on turns of its own languages (`simulate.py --lang ... tune`), then
write the result into that entry only:

```bash
eot livekit-plugins/livekit-plugins-gradium/tools/eot/train.py set-presets \
  --weights path/to/weights.json --language fr --tuned data/sim/tune_x.json
```

Every command validates the file as the plugin reads it before writing it, and refuses
sets recorded against different server models or delays.

## Simulator and presets

`simulate.py` drives the plugin's own `signals -> scorer -> TurnMachine` over recorded
turns and reports, per profile, decision and delivery latency (mean, p50, p90), false
cut-offs (in holds, and in annotated speech), turns that never commit, and the preflight
costs. Its module docstring says what is exact and what is modelled.

```bash
# the score cache changes nothing (1,800 replays compared)
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py check
# calibrate all presets with preflight off; the bundled presets were calibrated on all 14
# languages (the bundled weights are trained on them); `--tag` ends the language list
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --scorer learned \
  --lang ar de en es fr hi id it ja ko nl pt tr zh --tag passive tune --joint
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --scorer acoustic \
  --lang ar de en es fr hi id it ja ko nl pt tr zh --tag passive tune --joint
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --scorer fallback tune --joint
# then, preflight on: one `collect.py --mode machine --subset 60` recording per eager
# threshold candidate and eagerness, `tune --from-recording` on each, keep the fastest
# within budget (that is how the bundled presets were set; `responsive` with
# `--objective delivery`, which counts the flush round trip and the steps the machine
# waits after the reply, so a flush earlier than the commit pays off)
# report the presets of the bundled weights on English and the other languages
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --scorer learned report --cohorts
# PAUSED entry against the annotated silence onset
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --scorer learned lag --preset balanced
```

Preflight on needs live recordings, because the steps after a flush differ from the
passive stream. `collect.py --mode machine` runs the plugin's machine on the live stream
and sends its flushes for real (lockstep pacing, 160 ms lead), and `simulate.py` replays
those recordings exactly:

```bash
eot livekit-plugins/livekit-plugins-gradium/tools/eot/collect.py --mode machine \
  --preset responsive --scorer learned --tag pf-responsive --lang en --subset 500 \
  --set preflight=true
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --tag pf-responsive replay
# tune the knobs that act after the eager flush on such a recording
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --tag pf-responsive \
  tune --from-recording --eagerness responsive
```

Noisy presets are measured on 500 English turns and 20 turns per other language, with
pink or babble noise mixed in at 5, 10 and 15 dB SNR:

```bash
eot livekit-plugins/livekit-plugins-gradium/tools/eot/collect.py --mode passive \
  --noise babble --snr 10 --subset 500 --lang en
eot livekit-plugins/livekit-plugins-gradium/tools/eot/simulate.py --scorer learned noise
```

## Live check

```bash
eot livekit-plugins/livekit-plugins-gradium/tools/eot/live_check.py --per-cohort 10 \
  --other fr ja de --concurrency 4
```

Pushes 33 turns through `STTv2(...).stream()` at real-time pacing and checks
the event order, preflight and final agreement, timestamps on the caller's timeline, a
reconnect mid-stream, a manual flush and end of input. It also measures the flush round
trip that `simulate.py --flush-rtt` models.

## Language hints

The server rejects a setup without `json_config.language` (error 1011). The plugin and
the collector send the row's language, or `any` for the benchmark languages in
`ANY_HINT_LANGUAGES` (`collect.py`), which the server has no hint for.
