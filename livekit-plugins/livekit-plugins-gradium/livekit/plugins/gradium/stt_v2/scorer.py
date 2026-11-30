"""End-of-turn score: one number in [0, 1] per step, higher when the turn has ended.

The scorer only sees what the stream carries (steps, words, the fact that a flush was
sent), so the same object runs live, in the offline simulator, in the benchmark adapter
and in the training tools (`tools/eot/`), which extract their features by driving
`FeatureWindow` over recorded streams. Live and training features therefore cannot drift.
This module has no network I/O.
"""

from __future__ import annotations

import bisect
import dataclasses
import json
import math
import re
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from ..log import logger
from .profiles import PresetTable
from .signals import HORIZONS, STEP_DURATION, Step, Word


class Scorer(Protocol):
    """Contract between the scorer and the state machine.

    Calls arrive in stream order. `on_step` is the only call that returns a score.
    """

    @property
    def name(self) -> str:
        """Identifies the scorer and its weights in logs and benchmark manifests."""
        ...

    def reset(self) -> None:
        """Forget everything: a new connection restarts the audio clock at zero."""
        ...

    def on_step(self, step: Step) -> float:
        """Consume one step and return the end-of-turn score after it."""
        ...

    def on_word(self, word: Word, audio_time: float) -> None:
        """Record a word. `audio_time` is that of the last step received before it."""
        ...

    def on_flush(self) -> None:
        """A flush was sent: later steps read higher until the speaker resumes."""
        ...

    def on_turn_end(self) -> None:
        """The turn was committed: per-turn context (words, pauses) starts over."""
        ...

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        """An acoustic end-of-turn score of the audio up to `audio_time`, or None when the
        last one no longer holds from `audio_time` on (the speaker made a sound).

        A score counts from the first step after `audio_time`; None from the first step
        at or after it. The scorer does not care what produced the score; one whose
        weights have no acoustic forests ignores it.
        """
        ...


class FallbackScorer:
    """`min(p2, p3)`: the 2 s and 3 s horizons must both agree.

    Used when no weights are available. It is the best hand-written fusion measured on
    eot-bench (978 ms mean latency at a 5% false cut-off budget, English).
    """

    name = "fallback-min-p2-p3"

    def reset(self) -> None:
        pass

    def on_step(self, step: Step) -> float:
        return min(step.probs[2], step.probs[3])

    def on_word(self, word: Word, audio_time: float) -> None:
        pass

    def on_flush(self) -> None:
        pass

    def on_turn_end(self) -> None:
        pass

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        pass


FORMAT_VERSION = 1
"""Version of the single weight set layout the tools write.

Files are parsed by layout version, one parser per version (`_PARSERS`). A new layout
adds a parser and keeps the existing ones, so files already deployed keep loading with
the behaviour they shipped with:

- 1: one weight set, used for every language.
- 2: one weight set per language, under `languages`, each laid out as a format 1 file
  without its `format` field. A language with no entry runs the fallback scorer.
- 3: a format 1 file plus an `acoustic` object (`AcousticWeights`): the trees, head,
  trigger and presets used when the acoustic model runs. Without it, the file behaves as
  its format 1 part.
"""

ACOUSTIC_FORMAT_VERSION = 3
"""Version of the single weight set layout with acoustic forests."""

PER_LANGUAGE_FORMAT_VERSION = 2
"""Version of the per-language layout the tools write."""

DEFAULT_WEIGHTS = "default"
"""Bundled weight set used when the caller does not choose one."""

WEIGHTS_DIR = Path(__file__).parent / "weights"

_LAGS = (1, 2, 3, 5)
_WINDOW = 5
# Values used when there is no word yet; also the cap on the word timing features, so a
# long-lived stream never produces values outside the range seen in training.
_NO_WORD_AGE = 10.0


def _feature_names() -> tuple[str, ...]:
    names = [f"p{h}" for h in range(len(HORIZONS))]
    names += [f"p{h}_l{lag}" for lag in _LAGS for h in range(len(HORIZONS))]
    names += [f"p{h}_{agg}{_WINDOW}" for agg in ("min", "mean") for h in range(len(HORIZONS))]
    names += ["since_word", "word_start_age", "n_words"]
    names += ["steps_since_flush"]
    names += ["ac", "ac_age"]
    return tuple(names)


FEATURES: tuple[str, ...] = _feature_names()
"""Every feature `FeatureWindow` computes, in vector order. A weight set uses a subset."""

_ZERO = (0.0,) * len(HORIZONS)
ACOUSTIC_TIME_TOLERANCE = 0.004
"""Tolerance when comparing a step's audio time with an acoustic event's. Steps fall on
the 80 ms grid and acoustic events on the 10 ms grid, but the server computes
`total_duration_s` in float32, which drifts by up to a millisecond over hours."""


class FeatureWindow:
    """Causal feature vector over the stream, recomputed at every step.

    Features, for horizon `h` (0.5, 1, 2, 3 s):

    - `p{h}`: the step's inactivity probability; `p{h}_l{k}` the same `k` steps earlier
      (0 before the stream has that many steps); `p{h}_min5` / `p{h}_mean5` over the
      last 5 steps.
    - `since_word`: audio time since the last word arrived; `word_start_age`: since that
      word started; both capped at 10 s, and 10 s when the turn has no word yet.
    - `n_words`: words in the turn.
    - `steps_since_flush`: steps since the last flush, 0 when none is in effect. A flush
      stops being in effect when a word starting after it arrives (the speaker resumed)
      or the turn ends.
    - `ac`: the acoustic score in effect (`on_acoustic`), 0 when none; `ac_age`: steps
      between the audio it scored and this step, 0 when none. Only the `acoustic` trees
      read them.

    This is feature set 1 (`_FEATURE_SETS`). Weights files in use were trained on these
    definitions, so they are frozen: a feature that must compute differently goes in a new
    feature set, with a new number, next to this one. Adding a feature under a new name is
    safe, since a weights file names the features it reads.

    A count of pauses in the turn (gaps between word starts) and the turn's age were
    tried and dropped: trained on other languages, they cost 50 ms on English at the 5%
    budget.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._probs: deque[tuple[float, ...]] = deque(maxlen=max(_LAGS) + 1)
        self._audio_time = 0.0
        self._flush_time: float | None = None
        self._steps_since_flush = 0
        self._n_words = 0
        self._last_arrival = 0.0
        self._last_start = 0.0
        # acoustic events not yet in effect, by audio time: (audio time, score or None)
        self._acoustic: list[tuple[float, float | None]] = []
        self._ac: float | None = None
        self._ac_time = 0.0
        self._acoustic_applied = -math.inf
        self.vector: list[float] = [0.0] * len(FEATURES)

    @property
    def flushed(self) -> bool:
        """A flush was sent in the current pause and the speaker has not resumed."""
        return self._flush_time is not None

    @property
    def acoustic(self) -> bool:
        """An acoustic score was in effect at the last step: from the step after the
        audio it scored until the step that contains the end of that silence (a `None`
        event), or a reset."""
        return self._ac is not None

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        # a result can arrive after a later event (inference is slower than the energy
        # trigger): keep them in audio-time order
        bisect.insort(self._acoustic, (audio_time, score), key=lambda e: e[0])

    def on_turn_end(self) -> None:
        self._flush_time = None
        self._steps_since_flush = 0
        self._n_words = 0

    def on_flush(self) -> None:
        self._flush_time = self._audio_time
        self._steps_since_flush = 0

    def on_word(self, word: Word, audio_time: float) -> None:
        if self._flush_time is not None and word.start_time > self._flush_time:
            self._flush_time = None
            self._steps_since_flush = 0
        self._n_words += 1
        self._last_arrival = audio_time
        self._last_start = word.start_time

    def on_step(self, step: Step) -> list[float]:
        """Consume a step and return the feature vector after it (in `FEATURES` order)."""
        self._audio_time = t = step.audio_time
        probs = self._probs
        probs.append(step.probs)
        if self._flush_time is not None:
            self._steps_since_flush += 1

        v = list(step.probs)
        n = len(probs)
        for lag in _LAGS:
            v.extend(probs[n - 1 - lag] if n > lag else _ZERO)
        recent = list(probs)[-_WINDOW:]
        cols = list(zip(*recent, strict=True))
        v.extend(min(c) for c in cols)
        v.extend(sum(c) / len(c) for c in cols)
        if self._n_words:
            v.append(min(t - self._last_arrival, _NO_WORD_AGE))
            v.append(min(t - self._last_start, _NO_WORD_AGE))
            v.append(float(self._n_words))
        else:
            v.extend((_NO_WORD_AGE, _NO_WORD_AGE, 0.0))
        v.append(float(self._steps_since_flush))
        acoustic = self._acoustic
        while acoustic:
            when, score = acoustic[0]
            # a score describes audio up to `when`: it counts from the next step; the end
            # of one counts from the step that contains it
            tol = ACOUSTIC_TIME_TOLERANCE
            if (t <= when + tol) if score is not None else (t < when - tol):
                break
            del acoustic[0]
            if when < self._acoustic_applied:
                continue  # older than an event already in effect
            self._acoustic_applied = when
            self._ac, self._ac_time = score, when
        if self._ac is None:
            v.extend((0.0, 0.0))
        else:
            v.extend((self._ac, float(round((t - self._ac_time) / STEP_DURATION))))
        self.vector = v
        return v


@dataclass(frozen=True)
class _Tree:
    feature: tuple[int, ...]
    threshold: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    value: tuple[float, ...]


class _Forest:
    """Gradient-boosted trees: sigmoid(baseline + sum of leaf values).

    A sample goes left when its feature is <= the node threshold, which is how
    scikit-learn's `HistGradientBoostingClassifier` predicts on raw (unbinned) values.
    """

    def __init__(self, spec: dict[str, Any], available: tuple[str, ...]) -> None:
        names = spec["features"]
        if not isinstance(names, list) or not names:
            raise ValueError("a weight set needs a non-empty feature list")
        unknown = [n for n in names if n not in available]
        if unknown:
            raise ValueError(f"unknown features {unknown}")
        self.features: tuple[str, ...] = tuple(names)
        self.columns: tuple[int, ...] = tuple(available.index(n) for n in names)
        self.baseline = _finite(spec["baseline"])
        self.trees = tuple(_parse_tree(t, len(names)) for t in spec["trees"])
        if not self.trees:
            raise ValueError("a weight set needs at least one tree")

    def predict(self, vector: list[float]) -> float:
        x = [vector[i] for i in self.columns]
        z = self.baseline
        for tree in self.trees:
            left, feature, threshold = tree.left, tree.feature, tree.threshold
            node = 0
            while left[node] >= 0:
                node = left[node] if x[feature[node]] <= threshold[node] else tree.right[node]
            z += tree.value[node]
        # clamp so exp() cannot overflow on a pathological sum
        z = max(-50.0, min(50.0, z))
        return 1.0 / (1.0 + math.exp(-z))


def _finite(v: Any) -> float:
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"non-finite value {v!r}")
    return f


def _parse_tree(spec: dict[str, Any], n_features: int) -> _Tree:
    tree = _Tree(
        feature=tuple(int(i) for i in spec["feature"]),
        threshold=tuple(float(v) for v in spec["threshold"]),
        left=tuple(int(i) for i in spec["left"]),
        right=tuple(int(i) for i in spec["right"]),
        value=tuple(_finite(v) for v in spec["value"]),
    )
    n = len(tree.feature)
    if n == 0 or any(len(a) != n for a in (tree.threshold, tree.left, tree.right, tree.value)):
        raise ValueError("tree arrays are empty or of unequal length")
    for i in range(n):
        if tree.left[i] < 0:
            if tree.right[i] >= 0:
                raise ValueError(f"node {i} has a right child but no left child")
            continue
        # children after their parent: every walk terminates
        if not (i < tree.left[i] < n and i < tree.right[i] < n):
            raise ValueError(f"node {i} has children out of range")
        if not 0 <= tree.feature[i] < n_features:
            raise ValueError(f"node {i} splits on feature {tree.feature[i]} out of range")
        if math.isnan(tree.threshold[i]):
            raise ValueError(f"node {i} has a NaN threshold")
    return tree


@dataclass(frozen=True)
class _FeatureSet:
    """One frozen definition of the features: their names and the code computing them."""

    names: tuple[str, ...]
    window: Callable[[], FeatureWindow]


_FEATURE_SETS: dict[int, _FeatureSet] = {1: _FeatureSet(FEATURES, FeatureWindow)}

FEATURE_SET = 1
"""The feature set the training tools extract and stamp on the files they write."""


@dataclass(frozen=True)
class AcousticWeights:
    """What a weight set needs to fuse an acoustic score (format 3, `acoustic`).

    The acoustic model (`acoustic.py`) runs only when it loads; otherwise the weight set
    scores with its format 1 trees and presets, unchanged.
    """

    encoder_sha256: str
    """SHA-256 of the encoder file the head was trained on."""
    trigger: str
    """Version of the trigger (`acoustic.TRIGGER`) that chose the audio the head was
    trained on."""
    head_coef: tuple[float, ...]
    """Logistic head over the encoder's embedding: coefficients, then intercept."""
    head_intercept: float
    presets: PresetTable
    """The thresholds of each eagerness level, calibrated for the acoustic trees."""
    fused: _Forest
    """Steps with an acoustic score in effect and no flush."""
    post_flush: _Forest
    """Steps with an acoustic score in effect after a flush, until the speaker resumes."""

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, names: tuple[str, ...], delay: int
    ) -> AcousticWeights:
        coef = tuple(_finite(v) for v in data["head"]["coef"])
        if not coef:
            raise ValueError("acoustic head has no coefficients")
        return cls(
            encoder_sha256=str(data["encoder_sha256"]),
            trigger=str(data["trigger"]),
            head_coef=coef,
            head_intercept=_finite(data["head"]["intercept"]),
            presets=PresetTable.from_dict(data["presets"], delay_in_frames=delay),
            fused=_Forest(data["sets"]["fused"], names),
            post_flush=_Forest(data["sets"]["post_flush"], names),
        )


@dataclass(frozen=True)
class Weights:
    """A validated weights file. Immutable, shared between scorers.

    A file is a complete detector version: the trees, the feature definitions they read,
    and the presets calibrated for their scores.
    """

    name: str
    model: str
    """Server model version (`model_ext`) the probabilities were recorded with."""
    delay_in_frames: int
    """Model delay the training streams were recorded at. The word-timing features
    depend on it, so the weights only apply to a server running the same delay."""
    format: int
    """Layout version the file was written in."""
    feature_set: int
    """Key of `_FEATURE_SETS`: the feature definitions the trees were trained on."""
    presets: PresetTable
    """The thresholds of each eagerness level, calibrated for these trees."""
    passive: _Forest
    """Steps with no flush in effect."""
    post_flush: _Forest
    """Steps after a flush, until the speaker resumes."""
    meta: dict[str, Any]
    """The file without its trees: training data description, hyper-parameters."""
    acoustic: AcousticWeights | None = None
    """The acoustic forests, head and presets of a format 3 file."""


@dataclass(frozen=True)
class WeightsFile:
    """A validated weights file: one weight set for every language, or one per language."""

    shared: Weights | None
    """The weight set of a format 1 file, used whatever the language."""
    languages: Mapping[str, Weights]
    """Language code (lower case) -> weight set, for a format 2 file."""

    def for_language(self, language: str | None) -> Weights | None:
        """The weight set that scores `language`; None when the file has none for it.

        A format 2 entry is matched on the full code (`en-us`), then on its primary
        subtag (`en`), case-insensitively. `"any"` matches only an `any` entry.
        """
        if self.shared is not None:
            return self.shared
        if language is None:
            return None
        code = language.strip().lower().replace("_", "-")
        return self.languages.get(code) or self.languages.get(code.split("-")[0])

    @property
    def names(self) -> list[str]:
        """The `name` of every weight set in the file."""
        sets = [self.shared] if self.shared is not None else self.languages.values()
        return sorted({w.name for w in sets})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeightsFile:
        """Validate a decoded weights file of any supported format.

        Raises:
            ValueError: An unsupported format or feature set, or malformed content.
            KeyError, TypeError, AttributeError: Malformed content; `load_weights_file`
                turns these into ValueError.
        """
        if not isinstance(data, dict):
            raise ValueError("weights file must hold a JSON object")
        version = data.get("format")
        parser = _PARSERS.get(version) if isinstance(version, int) else None
        if parser is None:
            raise ValueError(
                f"unsupported weights format {version!r} (supported: {sorted(_PARSERS)})"
            )
        return parser(data)


def _delay(data: dict[str, Any]) -> int:
    delay = data["delay_in_frames"]
    if not isinstance(delay, int) or isinstance(delay, bool) or delay < 0:
        raise ValueError(f"delay_in_frames must be a non-negative integer, got {delay!r}")
    return delay


def _build(data: dict[str, Any], *, feature_set: int, presets: PresetTable) -> Weights:
    """The part every format shares: identity and trees."""
    if feature_set not in _FEATURE_SETS:
        raise ValueError(
            f"unsupported feature set {feature_set!r} (supported: {sorted(_FEATURE_SETS)})"
        )
    names = _FEATURE_SETS[feature_set].names
    sets = data["sets"]
    return Weights(
        name=str(data["name"]),
        model=str(data["model"]),
        delay_in_frames=presets.delay_in_frames,
        format=int(data["format"]),
        feature_set=feature_set,
        presets=presets,
        passive=_Forest(sets["passive"], names),
        post_flush=_Forest(sets["post_flush"], names),
        meta={k: v for k, v in data.items() if k != "sets"},
    )


def _weight_set(data: dict[str, Any]) -> Weights:
    """One weight set in the format 1 layout: identity, presets and trees."""
    feature_set = data["feature_set"]
    if not isinstance(feature_set, int) or isinstance(feature_set, bool):
        raise ValueError(f"feature_set must be an integer, got {feature_set!r}")
    presets = PresetTable.from_dict(data["presets"], delay_in_frames=_delay(data))
    return _build(data, feature_set=feature_set, presets=presets)


def _parse_v1(data: dict[str, Any]) -> WeightsFile:
    return WeightsFile(shared=_weight_set(data), languages={})


def _parse_v3(data: dict[str, Any]) -> WeightsFile:
    base = _weight_set(data)
    acoustic = AcousticWeights.from_dict(
        data["acoustic"],
        names=_FEATURE_SETS[base.feature_set].names,
        delay=base.delay_in_frames,
    )
    meta = {k: v for k, v in base.meta.items() if k != "acoustic"}
    return WeightsFile(shared=dataclasses.replace(base, acoustic=acoustic, meta=meta), languages={})


def _parse_v2(data: dict[str, Any]) -> WeightsFile:
    entries = data["languages"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("`languages` must map at least one language code to a weight set")
    languages: dict[str, Weights] = {}
    for code, entry in entries.items():
        if not isinstance(entry, dict):
            raise ValueError(f"language {code!r}: a weight set must be an object")
        key = str(code).strip().lower().replace("_", "-")
        if not key or key in languages:
            raise ValueError(f"language code {code!r} is empty or listed twice")
        try:
            languages[key] = _weight_set({**entry, "format": data["format"]})
        except (KeyError, TypeError, AttributeError, ValueError) as e:
            raise ValueError(f"language {code!r}: {e!r}") from e
    return WeightsFile(shared=None, languages=languages)


# One parser per file layout. A new layout adds an entry; existing ones stay, so files
# already deployed keep loading and keep their behaviour.
_PARSERS: dict[int, Callable[[dict[str, Any]], WeightsFile]] = {
    1: _parse_v1,
    2: _parse_v2,
    3: _parse_v3,
}


class LearnedScorer:
    """Gradient-boosted trees over `FeatureWindow`, one forest per flush state.

    With `acoustic`, the weight set's acoustic forests (`fused`, or their `post_flush`
    after a flush) score the steps at which an acoustic score is in effect, and the
    format 1 forests every other step: a stream on which the trigger never fires is
    scored exactly as without the acoustic model. The caller passes `acoustic` only when
    it runs the acoustic model the weights were trained with, and must then use
    `presets`.
    """

    def __init__(self, weights: Weights, *, acoustic: bool = False) -> None:
        if acoustic and weights.acoustic is None:
            raise ValueError(f"weights {weights.name!r} have no acoustic forests")
        self._weights = weights
        self._acoustic = weights.acoustic if acoustic else None
        self._window = _FEATURE_SETS[weights.feature_set].window()

    @property
    def name(self) -> str:
        """The weights' name, suffixed `+acoustic` when the acoustic forests score:
        thresholds tuned for one do not hold for the other."""
        return self._weights.name + ("+acoustic" if self._acoustic is not None else "")

    @property
    def acoustic(self) -> AcousticWeights | None:
        """The acoustic part of the weights, when it scores."""
        return self._acoustic

    @property
    def presets(self) -> PresetTable:
        """The presets calibrated for the trees that score."""
        return (self._acoustic or self._weights).presets

    @property
    def weights(self) -> Weights:
        return self._weights

    @property
    def flushed(self) -> bool:
        """The `post_flush` weights are in effect: a flush was sent and no word followed."""
        return self._window.flushed

    def reset(self) -> None:
        self._window.reset()

    def on_step(self, step: Step) -> float:
        window = self._window
        vector = window.on_step(step)
        ac, w = self._acoustic, self._weights
        if ac is None or not window.acoustic:
            # without an acoustic score in effect (the trigger has not fired in this
            # silence, or never fires, e.g. in steady noise): the format 1 trees
            return (w.post_flush if window.flushed else w.passive).predict(vector)
        return (ac.post_flush if window.flushed else ac.fused).predict(vector)

    def on_word(self, word: Word, audio_time: float) -> None:
        self._window.on_word(word, audio_time)

    def on_flush(self) -> None:
        self._window.on_flush()

    def on_turn_end(self) -> None:
        self._window.on_turn_end()

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        if self._acoustic is not None:
            self._window.on_acoustic(score, audio_time)


_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")


def weights_path(weights: str | Path) -> Path:
    """Resolve a bundled weight set name (`"default"`) or a path to a weights file."""
    if isinstance(weights, str) and _NAME_RE.fullmatch(weights):
        return WEIGHTS_DIR / f"{weights}.json"
    return Path(weights)


@lru_cache(maxsize=8)
def _read_weights(path: Path, mtime_ns: int) -> WeightsFile:
    # keyed on mtime so a rewritten file is read again; failures are not cached
    with path.open("rb") as f:
        return WeightsFile.from_dict(json.load(f))


def load_weights_file(weights: str | Path) -> WeightsFile:
    """Read and validate a weights file, with every weight set it holds.

    Raises:
        OSError: The file cannot be read.
        ValueError: The file is not valid JSON, has an unsupported format or feature
            set, lacks the training delay, or holds malformed presets or trees.
    """
    path = weights_path(weights).resolve()
    try:
        return _read_weights(path, path.stat().st_mtime_ns)
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"malformed weights file: {e!r}") from e


def load_weights(weights: str | Path, language: str | None = None) -> Weights:
    """Read a weights file and return the weight set that scores `language`.

    A format 1 file scores every language, so `language` may be left out.

    Raises:
        OSError: The file cannot be read.
        ValueError: The file is unusable (see `load_weights_file`), or holds no weight
            set for `language`.
    """
    found = load_weights_file(weights).for_language(language)
    if found is None:
        raise ValueError(f"weights {str(weights)!r} hold no weight set for language {language!r}")
    return found


def load_scorer(
    weights: str | Path | None,
    *,
    language: str | None = None,
    model: str | None = None,
    delay_in_frames: int | None = None,
    acoustic: bool = False,
) -> Scorer:
    """Return the learned scorer for `weights`, or the fallback when it cannot be used.

    Args:
        weights: Name of a bundled weight set, a path to a weights file, or None to
            force the fallback.
        language: Language hint of the connection. A file with one weight set per
            language and none for this one runs the fallback: that is how such a file
            says which languages it was trained for, so it is not reported as an error.
        model: Server model version from the `ready` message. Weights trained for
            another version are rejected, since the probabilities they read may have
            shifted.
        delay_in_frames: Model delay reported by the server. The weights must have
            been trained at this delay for their word-timing features to match.
        acoustic: The caller runs the acoustic model: score with the weight set's
            acoustic forests when it has them.
    """
    if weights is None:
        return FallbackScorer()
    try:
        found = load_weights_file(weights).for_language(language)
    except (OSError, ValueError) as e:
        logger.warning(
            "Gradium scorer weights %r are unusable (%s), using the min(p2, p3) fallback",
            str(weights),
            e,
        )
        return FallbackScorer()
    if found is None:
        logger.debug(
            "Gradium scorer weights %r hold no weight set for language %r, using the "
            "min(p2, p3) fallback",
            str(weights),
            language,
        )
        return FallbackScorer()
    loaded = found
    if model is not None and loaded.model != model:
        logger.warning(
            "Gradium scorer weights %r were trained for model %r but the server runs %r, "
            "using the min(p2, p3) fallback",
            loaded.name,
            loaded.model,
            model,
        )
        return FallbackScorer()
    if delay_in_frames is not None and loaded.delay_in_frames != delay_in_frames:
        logger.warning(
            "Gradium scorer weights %r were trained with delay_in_frames=%d but the server "
            "reports %d, using the min(p2, p3) fallback",
            loaded.name,
            loaded.delay_in_frames,
            delay_in_frames,
        )
        return FallbackScorer()
    return LearnedScorer(loaded, acoustic=acoustic and loaded.acoustic is not None)
