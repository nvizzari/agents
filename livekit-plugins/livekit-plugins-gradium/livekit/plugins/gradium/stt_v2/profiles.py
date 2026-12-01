"""Turn-taking knobs and the named presets built from them.

A preset is addressed by eagerness: how much false cut-off risk buys latency. Its
thresholds are scores, so they belong to one scorer: a learned weights file carries the
presets calibrated for it (`PresetTable`, read by `scorer.load_weights`), and the
`min(p2, p3)` fallback has its own table here. Any knob can then be overridden:

    profile = preset("balanced", {"max_silence": 2.5})

`min_silence` is the exception: it is not calibrated, every preset leaves it at
`DEFAULT_MIN_SILENCE` (no wait), and only an override sets it.

There is no noise setting. A `noisy` variant was calibrated on noise-mixed replays and
did no better than the next stricter eagerness, so in noise, step down one eagerness
level.

Nothing here is a stable API: the knobs follow the state machine and change with it.
The stable contract is the eagerness level.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict, get_args

Eagerness = Literal["responsive", "balanced", "prudent", "anticipate"]
PRESET_LEVELS: tuple[str, ...] = ("responsive", "balanced", "prudent")
"""The levels a preset table calibrates. `anticipate` is `responsive` plus the end-of-turn
anticipator (`anticipation.py`), whose knobs live in its own weights file."""
ScorerKind = Literal["learned", "fallback"]

DEFAULT_MIN_SILENCE = 0.0
"""`min_silence` of every preset: a flush or commit may follow the pause at once, when the
score allows. A wait lowers cut-offs only by delaying every turn end by the same amount,
which a stricter threshold does at a lower latency cost."""
"""Which scorer a profile's thresholds were calibrated for. The two scores live on
different scales (the learned score rises earlier and higher in a pause), so a threshold
that suits one is wrong for the other."""


@dataclass(frozen=True)
class TurnProfile:
    """Every knob of the turn state machine, validated at construction.

    Scores are end-of-turn scores from the scorer, in [0, 1], higher when the turn has
    ended. Times are seconds of audio. The thresholds must keep this order, or some
    transitions could never fire, or fire in a loop:
    `start_threshold <= resume_threshold < pause_threshold <= eager_threshold <=
    commit_threshold`.
    """

    eager_threshold: float
    """Score needed to enter `EAGER` (flush, then preflight). Lower: earlier preflight,
    more wasted LLM calls."""
    commit_threshold: float
    """Score needed to end the turn: post-flush in `EAGER`, passive in `PAUSED` when no
    eager entry is allowed. Lower: faster, more cut-offs."""
    min_silence: float
    """Silence, counted from entry to `PAUSED`, required before `EAGER` (and its flush) or
    a commit. Not part of any preset: `DEFAULT_MIN_SILENCE` unless overridden."""
    max_silence: float
    """Silence, counted from entry to `PAUSED`, after which the turn ends regardless of
    score."""
    confirm_steps: int
    """Consecutive steps at or above `commit_threshold` needed to commit."""
    confirm_timeout: float
    """Longest stay in `EAGER` before committing."""
    max_eager_per_turn: int
    """Cap on `EAGER` entries (flushes and preflights) per turn. 0 disables `EAGER`."""
    pause_threshold: float
    """Score at which `SPEAKING` becomes `PAUSED`."""
    resume_threshold: float
    """Score below which `PAUSED` or `EAGER` goes back to `SPEAKING`."""
    start_threshold: float | None
    """Score at or below which `IDLE` opens a turn before any word arrives (faster
    barge-in, more false starts on noise). None waits for the first word."""
    warmup_steps: int
    """Steps ignored at the start of each connection."""
    delay_in_frames: int
    """Model delay, in 80 ms steps: transcript latency against transcript accuracy. Sent
    in the setup message."""
    preflight: bool
    """Emit `PREFLIGHT_TRANSCRIPT` at `EAGER`. False goes from `PAUSED` straight to
    `COMMITTED`."""
    weights: str | Path | None
    """Name or path of the scorer weight set. None forces the `min(p2, p3)` fallback."""

    def __post_init__(self) -> None:
        for name in (
            "eager_threshold",
            "commit_threshold",
            "pause_threshold",
            "resume_threshold",
            "start_threshold",
        ):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")
        for name in ("min_silence", "max_silence", "confirm_timeout"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be a non-negative number, got {value!r}")

        if not self.resume_threshold < self.pause_threshold:
            raise ValueError(
                "resume_threshold must be below pause_threshold, or a single step could "
                f"both pause and resume (got {self.resume_threshold} >= {self.pause_threshold})"
            )
        if not self.pause_threshold <= self.eager_threshold <= self.commit_threshold:
            raise ValueError(
                "thresholds must satisfy pause_threshold <= eager_threshold <= "
                f"commit_threshold (got {self.pause_threshold}, {self.eager_threshold}, "
                f"{self.commit_threshold})"
            )
        if self.start_threshold is not None and self.start_threshold > self.resume_threshold:
            raise ValueError(
                "start_threshold must not exceed resume_threshold, or a turn could open on "
                f"a score that already reads as a pause (got {self.start_threshold} > "
                f"{self.resume_threshold})"
            )
        if not self.max_silence > self.min_silence:
            raise ValueError(
                f"max_silence ({self.max_silence}) must exceed min_silence ({self.min_silence})"
            )
        if self.confirm_timeout <= 0:
            raise ValueError("confirm_timeout must be positive")
        if self.confirm_steps < 1:
            raise ValueError(f"confirm_steps must be at least 1, got {self.confirm_steps}")
        if self.max_eager_per_turn < 0:
            raise ValueError(f"max_eager_per_turn must be >= 0, got {self.max_eager_per_turn}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        # the server decides which delays it serves and rejects the others at setup
        if self.delay_in_frames < 0:
            raise ValueError(f"delay_in_frames must be >= 0, got {self.delay_in_frames}")


class TurnOverrides(TypedDict, total=False):
    """Knobs to set on top of a preset. Same names and meaning as `TurnProfile`."""

    eager_threshold: float
    commit_threshold: float
    min_silence: float
    max_silence: float
    confirm_steps: int
    confirm_timeout: float
    max_eager_per_turn: int
    pause_threshold: float
    resume_threshold: float
    start_threshold: float | None
    warmup_steps: int
    delay_in_frames: int
    preflight: bool
    weights: str | Path | None


# Knobs a preset table sets. `weights` names the file the table comes from and
# `delay_in_frames` is the delay that file was trained at, so neither is a free choice;
# `min_silence` is the user's, `DEFAULT_MIN_SILENCE` unless overridden.
_PRESET_KNOBS = frozenset(f.name for f in dataclasses.fields(TurnProfile)) - {
    "weights",
    "delay_in_frames",
    "min_silence",
}


@dataclass(frozen=True)
class PresetTable:
    """The calibrated knobs of every eagerness level, for one scorer.

    Thresholds are scores of that scorer and are meaningless for another one: a table
    travels with the weights it was calibrated for.
    """

    knobs: Mapping[str, Mapping[str, Any]]
    """Level of `PRESET_LEVELS` -> every knob of `TurnProfile` but `weights`, `delay_in_frames`
    and `min_silence`."""
    delay_in_frames: int
    """Model delay the table was calibrated at."""

    def __post_init__(self) -> None:
        levels = set(PRESET_LEVELS)
        if set(self.knobs) != levels:
            raise ValueError(
                f"presets must define exactly {sorted(levels)}, got {sorted(self.knobs)}"
            )
        for level, knobs in self.knobs.items():
            if set(knobs) != _PRESET_KNOBS:
                missing = sorted(_PRESET_KNOBS - set(knobs))
                unknown = sorted(set(knobs) - _PRESET_KNOBS)
                raise ValueError(f"preset {level!r}: missing knobs {missing}, unknown {unknown}")
            self.profile(level, weights=None)  # type: ignore[arg-type]  # range and order checks

    def profile(
        self,
        eagerness: Eagerness,
        overrides: TurnOverrides | None = None,
        *,
        weights: str | Path | None,
    ) -> TurnProfile:
        """Build the profile of `eagerness`, with `overrides` applied on top.

        Args:
            eagerness: The level to build.
            overrides: Knobs set on top of the preset.
            weights: Name or path of the weights this table belongs to; None for the
                fallback's table.

        Raises:
            ValueError: An unknown level or knob, or a combination of knobs that breaks
                the ordering or ranges documented on `TurnProfile`.
        """
        if eagerness not in get_args(Eagerness):
            raise ValueError(
                f"unknown eagerness {eagerness!r}, expected one of {list(get_args(Eagerness))}"
            )
        level = "responsive" if eagerness == "anticipate" else eagerness
        knobs: dict[str, Any] = {
            **self.knobs[level],
            "min_silence": DEFAULT_MIN_SILENCE,
            "delay_in_frames": self.delay_in_frames,
            "weights": weights,
        }
        if overrides:
            unknown = set(overrides) - set(knobs)
            if unknown:
                raise ValueError(f"unknown turn knobs: {sorted(unknown)}")
            knobs.update(overrides)
        try:
            return TurnProfile(**knobs)
        except TypeError as e:  # a knob of the wrong type, from a hand-written file
            raise ValueError(f"malformed turn knobs: {e}") from e

    @classmethod
    def from_dict(cls, data: Any, *, delay_in_frames: int) -> PresetTable:
        """Read the `presets` object of a weights file.

        Raises:
            ValueError: Not an object of objects, a missing or unknown level or knob, or
                knob values `TurnProfile` rejects.
        """
        if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
            raise ValueError("presets must map each eagerness level to its knobs")
        return cls(knobs={k: dict(v) for k, v in data.items()}, delay_in_frames=delay_in_frames)

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """The `presets` object of a weights file."""
        return {level: dict(knobs) for level, knobs in self.knobs.items()}


def _table(
    shared: dict[str, Any], levels: dict[str, dict[str, Any]], *, delay_in_frames: int
) -> PresetTable:
    return PresetTable(
        knobs={level: {**shared, **knobs} for level, knobs in levels.items()},
        delay_in_frames=delay_in_frames,
    )


# The `min(p2, p3)` fallback, calibrated like the learned presets (which live in their
# weights file, written by `tools/eot/train.py set-presets`) with preflight off and no
# `min_silence`, on 1,556 passive turns in de, es, fr and ja (`simulate.py tune --joint`).
# It runs when the weights are missing, hold no set for the language, or were trained
# for another server model or delay.
# Preflight stays off: there is no post-flush model for this score, and a flush raises
# every later step.
FALLBACK_PRESETS = _table(
    {
        "confirm_steps": 1,
        "start_threshold": None,
        # The model needs about a second of audio before its probabilities mean anything:
        # at the start of a connection they read as "silent" whatever the audio holds, and
        # `min(p2, p3)` would pause or commit on them. The first 12 steps (0.96 s) of each
        # connection are therefore not scored. The learned scorer needs none (its presets
        # use 0): it was trained on these first steps too.
        "warmup_steps": 12,
        # With preflight off the machine never enters EAGER, so `eager_threshold` below
        # changes nothing. It is still set, equal to `commit_threshold`, because a profile
        # needs a value that keeps the order `pause <= eager <= commit`, and so that a
        # user who overrides `preflight=True` gets a preflight at the commit score, not
        # at an untested lower one.
        "preflight": False,
        "confirm_timeout": 1.0,
        "max_eager_per_turn": 0,
    },
    {
        "responsive": {
            "pause_threshold": 0.15,
            "resume_threshold": 0.08,
            "max_silence": 0.64,
            "commit_threshold": 0.4,
            "eager_threshold": 0.4,
        },
        "balanced": {
            "pause_threshold": 0.3,
            "resume_threshold": 0.08,
            "max_silence": 1.12,
            "commit_threshold": 0.6,
            "eager_threshold": 0.6,
        },
        "prudent": {
            "pause_threshold": 0.3,
            "resume_threshold": 0.1,
            "max_silence": 1.28,
            "commit_threshold": 0.88,
            "eager_threshold": 0.88,
        },
    },
    delay_in_frames=10,
)


def preset(
    eagerness: Eagerness = "balanced",
    overrides: TurnOverrides | None = None,
    *,
    scorer: ScorerKind = "learned",
    language: str | None = None,
) -> TurnProfile:
    """Build the profile for a named preset, with `overrides` applied on top.

    For the learned scorer the thresholds come from the weights file (`overrides
    ["weights"]`, or the bundled default), which this reads.

    Args:
        eagerness: False cut-off budget: "responsive" (10%), "balanced" (5%) or
            "prudent" (2%). "anticipate" gives the knobs of "responsive": the stream
            adds the anticipator.
        overrides: Knobs set on top of the preset.
        scorer: The scorer the thresholds are for.
        language: Picks the weight set of a file with one per language.

    Raises:
        OSError: The weights file cannot be read.
        ValueError: An unknown preset name or scorer kind, an unusable weights file or
            one with no weight set for `language`, or a combination of knobs that breaks
            the ordering or ranges documented on `TurnProfile`.
    """
    if scorer == "fallback":
        return FALLBACK_PRESETS.profile(eagerness, overrides, weights=None)
    if scorer != "learned":
        raise ValueError(f"unknown scorer kind {scorer!r}, expected 'learned' or 'fallback'")
    # imported here: `scorer` reads this module's tables
    from .scorer import DEFAULT_WEIGHTS, load_weights

    weights = (overrides or {}).get("weights", DEFAULT_WEIGHTS)
    if weights is None:
        raise ValueError("the learned presets belong to a weights file: `weights` is None")
    return load_weights(weights, language).presets.profile(eagerness, overrides, weights=weights)
