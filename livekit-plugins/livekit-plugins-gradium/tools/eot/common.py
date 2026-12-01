"""Paths, dataset access and the replay loop shared by the end-of-turn tools.

Run every tool from the repository root with the overlay environment described in
README.md, so that `livekit.plugins.gradium.stt_v2` resolves to the code in this
checkout. Downloaded parquet files are untrusted data: they live under `data/hf/` and are
only ever opened by path.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from livekit.plugins.gradium.stt_v2 import acoustic
from livekit.plugins.gradium.stt_v2.scorer import ACOUSTIC_TIME_TOLERANCE
from livekit.plugins.gradium.stt_v2.signals import Step, Word, parse

TOOLS_DIR = Path(__file__).resolve().parent
DATA_DIR = TOOLS_DIR / "data"
HF_DIR = DATA_DIR / "hf"
RAW_DIR = DATA_DIR / "raw"
WEIGHTS_DIR = TOOLS_DIR.parents[1] / "livekit" / "plugins" / "gradium" / "stt_v2" / "weights"
FIXTURE_PATH = TOOLS_DIR.parents[3] / "tests" / "gradium_scorer_steps.json"

DATASET = "livekit/eot-bench-data"
REVISION = "ae834af9e9bddf73d1f550c190aaeb99bf31f523"
LANGUAGES = ("ar", "de", "en", "es", "fr", "hi", "id", "it", "ja", "ko", "nl", "pt", "tr", "zh")
# Client-side message recorded in the stream at the point a flush was sent.
FLUSH_SENT = "flush_sent"


def default_bench_path() -> Path:
    """The eot-bench checkout to score with, named by `EOT_BENCH`."""
    path = os.environ.get("EOT_BENCH")
    if not path:
        raise SystemExit("set EOT_BENCH to the path of an eot-bench checkout")
    return Path(path)


def import_harness(bench: Path | None = None) -> None:
    """Put an eot-bench checkout on the path so `eot_harness` is the one being measured."""
    path = str(bench or default_bench_path())
    if path not in sys.path:
        sys.path.insert(0, path)


def load_api_key() -> str:
    """Return GRADIUM_API_KEY from the environment. Never printed."""
    key = os.environ.get("GRADIUM_API_KEY")
    if not key:
        raise RuntimeError("GRADIUM_API_KEY is not set")
    return key


def parquet_files(lang: str) -> list[Path]:
    files = sorted((HF_DIR / "data" / lang).glob("validation-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet for {lang!r} under {HF_DIR}; run download.py")
    return files


def iter_rows(lang: str, columns: list[str]) -> Iterator[dict[str, Any]]:
    """Dataset rows of one language, reading only `columns` (audio is large)."""
    import pyarrow.parquet as pq

    for path in parquet_files(lang):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


def raw_path(tag: str, lang: str) -> Path:
    """Recording of one language; `tag` is the collection mode or the `--tag` given."""
    return RAW_DIR / tag / f"{lang}.jsonl"


def read_records(tag: str, langs: Iterable[str]) -> Iterator[dict[str, Any]]:
    """Recorded streams, one dict per turn (see collect.py for the format)."""
    for lang in langs:
        path = raw_path(tag, lang)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run collect.py (tag {tag!r}, {lang})")
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def parse_overrides(items: Iterable[str]) -> dict[str, Any]:
    """`["commit_threshold=0.7", "preflight=false"]` to turn knob overrides."""
    out: dict[str, Any] = {}
    for item in items:
        name, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"expected KNOB=VALUE, got {item!r}")
        low = raw.strip().lower()
        value: Any
        if low in ("none", "null"):
            value = None
        elif low in ("true", "false"):
            value = low == "true"
        else:
            try:
                value = int(raw)
            except ValueError:
                try:
                    value = float(raw)
                except ValueError:
                    value = raw
        out[name.strip()] = value
    return out


class AcousticFeed:
    """A turn's acoustic events, (audio time, score or None) in time order, handed out
    before the step they precede.

    The plugin sends audio ahead of the steps it receives (one round trip, 160 ms in
    lockstep replays) and one inference takes a fraction of a step, so every event at or
    before a step's audio time has reached the scorer when that step arrives.
    """

    def __init__(self, events: Sequence[tuple[float, float | None]]) -> None:
        self._events = list(events)
        self._next = 0

    def due(self, audio_time: float) -> list[tuple[float, float | None]]:
        """The events not yet handed out at or before `audio_time`."""
        start = self._next
        while (
            self._next < len(self._events)
            and self._events[self._next][0] <= audio_time + ACOUSTIC_TIME_TOLERANCE
        ):
            self._next += 1
        return self._events[start : self._next]


def turn_acoustic(
    pcm: np.ndarray, model: acoustic.AcousticModel
) -> list[tuple[float, float | None]]:
    """The acoustic events of a whole turn, scored by `model`, as the plugin produces them
    while it sends `pcm` in 80 ms frames."""
    tail = acoustic.AudioTail()
    out: list[tuple[float, float | None]] = []
    for i in range(0, len(pcm), 1920):
        for ev in tail.push(pcm[i : i + 1920]):
            score = model.score(ev.audio) if isinstance(ev, acoustic.Silence) else None
            out.append((ev.time, score))
    return out


def turn_profile(kind: str, eagerness: str, overrides: dict[str, Any] | None = None) -> Any:
    """The profile of a preset for `kind`: `learned` and `fallback` as `profiles.preset`,
    `acoustic` from the acoustic presets of the bundled weights."""
    from livekit.plugins.gradium.stt_v2.profiles import preset
    from livekit.plugins.gradium.stt_v2.scorer import load_weights

    if kind != "acoustic":
        return preset(eagerness, overrides, scorer=kind)  # type: ignore[arg-type]
    weights = load_weights("default")
    if weights.acoustic is None:
        raise SystemExit("the default weights have no acoustic trees")
    return weights.acoustic.presets.profile(eagerness, overrides, weights="default")  # type: ignore[arg-type]


class Driver:
    """Feeds one recorded or live message stream into a scorer, in stream order.

    This is the only translation from Gradium messages to scorer calls in the tools, used
    by the collector (to decide when to flush), by training (to extract features) and by
    evaluation (to score), so all three see what the plugin sees.

    `acoustic` holds the turn's acoustic events, (audio time, score or None) in time
    order (see `AcousticEvents.scored`). Each is passed to the scorer before the first
    step at or after its time, which is what the plugin does when inference finishes
    within a step: the plugin sends audio ahead of the steps it receives.
    """

    def __init__(
        self,
        scorer: Any,
        on_step: Callable[[Step], None] | None = None,
        acoustic: Sequence[tuple[float, float | None]] = (),
    ) -> None:
        self.scorer = scorer
        self._on_step = on_step
        self._acoustic = AcousticFeed(acoustic)
        self.audio_time = 0.0
        self.score = 0.0

    def feed(self, msg: dict[str, Any]) -> Step | None:
        """Apply one message; return the step if it was one (its score is `self.score`)."""
        if msg.get("type") == FLUSH_SENT:
            self.scorer.on_flush()
            return None
        sig = parse(msg)
        if isinstance(sig, Step):
            self.audio_time = sig.audio_time
            for when, score in self._acoustic.due(sig.audio_time):
                self.scorer.on_acoustic(score, when)
            self.score = self.scorer.on_step(sig)
            if self._on_step is not None:
                self._on_step(sig)
            return sig
        if isinstance(sig, Word):
            self.scorer.on_word(sig, self.audio_time)
        return None


# --- audio and acoustic events ------------------------------------------------------


def turn_pcm(
    row: dict[str, Any], noise_spec: dict[str, Any] | None = None, babble: Any = None
) -> np.ndarray:
    """The turn's 24 kHz int16 PCM as sent to Gradium: byte-identical to an eot-bench run,
    with noise mixed in when `noise_spec` (a recording's `settings.noise`) says so.

    Args:
        babble: The `noise.BabbleBed` of the turn's language, for babble noise.
    """
    import_harness()
    from eot_harness.streaming_stt import pcm16le_bytes, prepare_pcm16_audio

    pcm, _ = prepare_pcm16_audio(row, sample_rate=acoustic.SAMPLE_RATE)
    if noise_spec is None:
        return np.frombuffer(pcm, dtype=np.int16)
    import noise

    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32767.0
    bed = noise.noise_for(noise_spec["kind"], str(row["id"]), len(audio), babble=babble)
    mixed = noise.mix(
        audio,
        row["silence_spans"],
        noise=bed,
        snr_db=float(noise_spec["snr_db"]),
        sample_rate=acoustic.SAMPLE_RATE,
    )
    return np.frombuffer(pcm16le_bytes(mixed), dtype=np.int16)


@dataclass
class AcousticEvents:
    """The trigger's events on recorded turns, with the encoder embedding of every fire.

    `events[id]` lists (audio time, fire) per turn, in time order: `fire` is the row of
    the fire's embedding in `embeddings`, or -1 for the end of a silence.
    """

    events: dict[str, list[tuple[float, int]]]
    embeddings: np.ndarray
    fire_ids: list[str]
    fire_languages: list[str]
    fire_times: np.ndarray

    def scored(self, turn_id: str, scores: np.ndarray) -> list[tuple[float, float | None]]:
        """The turn's events as `Driver` takes them: a fire carries its score."""
        return [
            (t, float(scores[row]) if row >= 0 else None) for t, row in self.events.get(turn_id, [])
        ]


def _audio_key(noise_spec: dict[str, Any] | None) -> str:
    return "clean" if noise_spec is None else f"{noise_spec['kind']}{float(noise_spec['snr_db']):g}"


def _cache_dir() -> Path:
    sha = acoustic.file_sha256(acoustic.ENCODER_FILE)[:12]
    return DATA_DIR / "derived" / "acoustic" / f"{acoustic.TRIGGER}-{sha}"


def _embed_turns(
    args: tuple[str, list[str], dict[str, Any] | None, list[str]],
) -> list[tuple[str, float, np.ndarray | None]]:
    lang, ids, noise_spec, babble_exclude = args
    encoder = acoustic.load_encoder()
    babble = None
    if noise_spec is not None and noise_spec["kind"] == "babble":
        from collect import babble_bed

        babble = babble_bed(lang, set(babble_exclude))
    wanted = set(ids)
    out: list[tuple[str, float, np.ndarray | None]] = []
    for row in iter_rows(lang, ["id", "audio", "silence_spans"]):
        if row["id"] not in wanted:
            continue
        pcm = turn_pcm(row, noise_spec, babble)
        tail = acoustic.AudioTail()
        for i in range(0, len(pcm), 1920):
            for ev in tail.push(pcm[i : i + 1920]):
                if isinstance(ev, acoustic.Silence):
                    out.append((row["id"], ev.time, encoder.embed(ev.audio).astype(np.float32)))
                else:
                    out.append((row["id"], ev.time, None))
    return out


def acoustic_events(tag: str, langs: Iterable[str], workers: int = 8) -> AcousticEvents:
    """The acoustic events of every recording of `tag` in `langs`, on the turn's audio as
    recorded (clean, or with the recording's noise).

    Computed with the plugin's `AudioTail` and encoder, then cached under
    `data/derived/acoustic/<trigger>-<encoder sha>/<audio>/<lang>.npz`: a new trigger
    version or encoder file starts a new cache.
    """
    events: dict[str, list[tuple[float, int]]] = {}
    embeddings: list[np.ndarray] = []
    fire_ids: list[str] = []
    fire_languages: list[str] = []
    fire_times: list[float] = []
    for lang in langs:
        records = {r["id"]: r["settings"].get("noise") for r in read_records(tag, [lang])}
        specs = {json.dumps(n, sort_keys=True) for n in records.values()}
        if len(specs) > 1:
            raise SystemExit(f"{tag}/{lang}: recordings mix several audio settings")
        noise_spec = next(iter(records.values()), None)
        cache = _load_events(lang, sorted(records), noise_spec, workers)
        fire = cache["fire"]
        rows = np.cumsum(fire) - 1  # embedding row of each fire
        for turn, t, is_fire, row in zip(
            cache["ids"].tolist(),
            cache["times"].tolist(),
            fire.tolist(),
            rows.tolist(),
            strict=True,
        ):
            if turn not in records:
                continue
            if is_fire:
                events.setdefault(turn, []).append((t, len(fire_ids)))
                fire_ids.append(turn)
                fire_languages.append(lang)
                fire_times.append(t)
                embeddings.append(cache["embeddings"][row])
            else:
                events.setdefault(turn, []).append((t, -1))
    return AcousticEvents(
        events=events,
        embeddings=np.asarray(embeddings, dtype=np.float32).reshape(-1, 768),
        fire_ids=fire_ids,
        fire_languages=fire_languages,
        fire_times=np.asarray(fire_times),
    )


def _load_events(
    lang: str, ids: list[str], noise_spec: dict[str, Any] | None, workers: int
) -> dict[str, np.ndarray]:
    path = _cache_dir() / _audio_key(noise_spec) / f"{lang}.npz"
    if path.exists():
        cached = _read_npz(path)
        if set(ids) <= set(cached["turns"].tolist()):
            return cached
    # babble is built from the turns not replayed, as when the recording was collected
    chunks = [list(c) for c in np.array_split(np.array(ids), max(1, len(ids) // 100)) if len(c)]
    jobs = [(lang, c, noise_spec, ids) for c in chunks]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        found = [e for part in pool.map(_embed_turns, jobs) for e in part]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        turns=np.array(ids),
        ids=np.array([e[0] for e in found]),
        times=np.array([e[1] for e in found], dtype=np.float64),
        fire=np.array([e[2] is not None for e in found]),
        embeddings=np.asarray([e[2] for e in found if e[2] is not None], np.float32).reshape(
            -1, 768
        ),
    )
    print(f"acoustic events {_audio_key(noise_spec)}/{lang}: {len(found)} events, cached in {path}")
    return _read_npz(path)


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    # each lookup on an NpzFile reads and decompresses its array again: read each once
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


# --- audio level, for the anticipator ------------------------------------------------


def _energy_turns(args: tuple[str, list[str]]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    from livekit.plugins.gradium.stt_v2.anticipation import EnergyTrack

    lang, ids = args
    wanted = set(ids)
    out = []
    for row in iter_rows(lang, ["id", "audio"]):
        if row["id"] not in wanted:
            continue
        pcm = turn_pcm(row)
        track = EnergyTrack()
        steps = [e for i in range(0, len(pcm), 1920) for e in track.push(pcm[i : i + 1920])]
        out.append(
            (
                row["id"],
                np.array([e.time for e in steps]),
                np.array([e.values for e in steps], dtype=np.float32).reshape(len(steps), -1),
            )
        )
    return out


def energy_steps(
    langs: Iterable[str], workers: int = 8
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The anticipator's level features (`anticipation.EnergyTrack`) at every step
    boundary of each turn's clean audio: id -> (times, values).

    Computed with the plugin's own code and cached under
    `data/derived/energy/<lang>.npz`. Delete the cache when `EnergyTrack` changes.
    """
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for lang in langs:
        path = DATA_DIR / "derived" / "energy" / f"{lang}.npz"
        if not path.exists():
            ids = sorted({str(r["id"]) for r in iter_rows(lang, ["id"])})
            chunks = [list(c) for c in np.array_split(np.array(ids), max(1, len(ids) // 100))]
            with multiprocessing.get_context("spawn").Pool(workers) as pool:
                found = [
                    e for part in pool.map(_energy_turns, [(lang, c) for c in chunks]) for e in part
                ]
            path.parent.mkdir(parents=True, exist_ok=True)
            lengths = np.array([len(e[1]) for e in found])
            np.savez(
                path,
                ids=np.array([e[0] for e in found]),
                lengths=lengths,
                times=np.concatenate([e[1] for e in found]),
                values=np.concatenate([e[2] for e in found]),
            )
        data = _read_npz(path)
        bounds = np.concatenate(([0], np.cumsum(data["lengths"])))
        for k, turn in enumerate(data["ids"].tolist()):
            a, b = bounds[k], bounds[k + 1]
            out[turn] = (data["times"][a:b], data["values"][a:b])
    return out


class EnergyFeed:
    """A turn's level features, handed out before the step they describe (the plugin
    computes them when it sends the audio, ahead of the steps it receives)."""

    def __init__(self, energy: tuple[np.ndarray, np.ndarray] | None) -> None:
        from livekit.plugins.gradium.stt_v2.anticipation import EnergyStep

        self._steps = (
            [
                EnergyStep(float(t), tuple(float(v) for v in row))
                for t, row in zip(*energy, strict=True)
            ]
            if energy is not None
            else []
        )
        self._next = 0

    def due(self, audio_time: float) -> list[Any]:
        start = self._next
        while (
            self._next < len(self._steps)
            and self._steps[self._next].time <= audio_time + ACOUSTIC_TIME_TOLERANCE
        ):
            self._next += 1
        return self._steps[start : self._next]
