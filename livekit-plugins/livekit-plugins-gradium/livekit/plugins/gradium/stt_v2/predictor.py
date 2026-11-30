"""End-of-turn prediction: Gradium steps and words in, turn decisions out.

`EndOfTurnPredictor` decides when a turn starts, pauses, probably ends (eager) and ends
(commit). It knows nothing of transcripts or of the flush protocol: `machine.TurnMachine`
drives it inside the plugin, buffers the words and talks to the server; the eot-bench
adapter can drive it directly. Its only clock is the audio time carried by `Step`
messages; it has no asyncio, no sockets and no wall clock.

Inputs:
    `on_step(step)`, `on_word(word)`: parsed server messages, in arrival order.
    `on_flush_sent()`: the caller sent a flush. Steps after a flush read higher, and the
        learned scorer switches to its post-flush weights. The predictor never sends one:
        on `Eager`, and on `EndOfTurn` when no flush was sent in the pause, the plugin
        sends one and reports it here. A caller that replays a live server must do the
        same, or the scores it reads are not those the plugin reads.
    `on_turn_closed(next_turn_started)`: the caller closed the turn (after `EndOfTurn`,
        or early, e.g. on a manual flush).
    `reset(keep_turn)`: the connection is over; the next one restarts the audio clock.
    `on_acoustic_request(time)`, `on_acoustic(score, time)`: the caller started an
        acoustic score of the audio up to `time`, then reports it (or None: the last one
        no longer holds from `time`). See "Acoustic scores" below.

Outputs: at most one `Decision` per input (`TurnStarted`, `Paused`, `Resumed`, `Eager`,
`EndOfTurn`), stamped with connection audio time.

States:
    IDLE: No turn open.
    SPEAKING: The user is talking.
    PAUSED: A silence inside the turn is being scored. The silence clock starts on entry.
    EAGER: The turn has probably ended.
    COMMITTED: The turn has ended. The predictor waits for `on_turn_closed`; it ignores
        steps and words until then.

Transitions:
    IDLE -> SPEAKING       a word, or a score at or below `start_threshold`.
    SPEAKING -> PAUSED     score >= `pause_threshold`.
    PAUSED -> SPEAKING     score < `resume_threshold`, or a word that starts after the
                           pause began.
    PAUSED -> EAGER        eager entry allowed, silence >= `min_silence` and
                           score >= `eager_threshold`.
    PAUSED -> COMMITTED    no eager entry allowed (`preflight=False` or
                           `max_eager_per_turn` reached), silence >= `min_silence` and
                           score >= `commit_threshold` for `confirm_steps` steps; or
                           silence >= `max_silence`.
    EAGER -> SPEAKING      score < `resume_threshold`, or a word that starts after the
                           pause began.
    EAGER -> COMMITTED     score >= `commit_threshold` for `confirm_steps` steps,
                           `confirm_timeout` in EAGER, or silence >= `max_silence`.
    any -> IDLE            `on_turn_closed()`, or `reset()`.
    any -> SPEAKING        `on_turn_closed(next_turn_started=True)`: speech heard while
                           COMMITTED opens the next turn.
    open -> SPEAKING       `reset(keep_turn=True)`: the turn continues on the next
                           connection. A turn that was PAUSED or EAGER continues as
                           PAUSED, its silence counted from the new connection's first
                           audio; COMMITTED goes to IDLE.

Acoustic scores. A scorer with acoustic forests reads an acoustic score from the step
after the audio it describes, as in training. While a requested score is overdue (a step
past its time has arrived without it), the predictor neither enters EAGER nor commits
(except on `max_silence`), for at most `ACOUSTIC_WAIT_STEPS` steps; then it gives up on that request,
drops its late result, and decides on the score it has. A replay that delivers every
result before the next step therefore decides exactly as training scored, and a slow
inference delays a decision by two steps at most.

Late words. Words arrive about 1.2 s after they start, so the words spoken just before
a pause arrive while PAUSED or EAGER. A word is a resume only when it starts at or after
the pause began; earlier words are the delayed tail of the speech before the pause.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TypeAlias

from .profiles import TurnProfile
from .scorer import ACOUSTIC_TIME_TOLERANCE, Scorer
from .signals import STEP_DURATION, Step, Word

# Works around floating-point rounding. Audio times are multiples of the 80 ms step
# stored as floats, and so are most time limits, but the difference of two such times is
# not exact: 0.72 - 0.56 gives 0.15999999999999992, which is below a limit of 0.16.
# Without a margin, a limit would be reached one step (80 ms) late on some steps and on
# time on others. A duration within this margin of a limit counts as reaching it; the
# margin is far below one step, so it never makes a limit fire early.
TIME_EPSILON = 1e-6
# Steps a decision waits for an overdue acoustic score.
ACOUSTIC_WAIT_STEPS = 2


class TurnState(enum.Enum):
    IDLE = "idle"
    SPEAKING = "speaking"
    PAUSED = "paused"
    EAGER = "eager"
    COMMITTED = "committed"


@dataclass(frozen=True, slots=True)
class TurnStarted:
    """IDLE -> SPEAKING. `time` is when the speech started."""

    time: float


@dataclass(frozen=True, slots=True)
class Paused:
    """SPEAKING -> PAUSED. `time` starts the silence clock."""

    time: float


@dataclass(frozen=True, slots=True)
class Resumed:
    """PAUSED or EAGER -> SPEAKING: the speaker went on."""

    time: float


@dataclass(frozen=True, slots=True)
class Eager:
    """PAUSED -> EAGER: the turn has probably ended. The plugin sends a flush."""

    time: float


@dataclass(frozen=True, slots=True)
class EndOfTurn:
    """PAUSED or EAGER -> COMMITTED: the turn has ended. `time` is the decision time,
    the audio time of the step that ended it."""

    time: float


Decision: TypeAlias = TurnStarted | Paused | Resumed | Eager | EndOfTurn


class EndOfTurnPredictor:
    """End-of-turn decisions for one Gradium stream. See the module docstring."""

    def __init__(self, profile: TurnProfile, scorer: Scorer) -> None:
        self._profile = profile
        self._scorer = scorer
        self._state = TurnState.IDLE

        # connection scope
        self._audio_time = 0.0
        self._steps_seen = 0
        self._last_score: float | None = None

        # turn scope
        self._eager_count = 0

        # audio times of the acoustic scores requested and not yet reported
        self._acoustic_pending: list[float] = []

        # pause scope
        self._pause_start = 0.0
        self._eager_start = 0.0
        self._confirm_count = 0
        self._commit_time = 0.0

    @property
    def state(self) -> TurnState:
        return self._state

    @property
    def last_score(self) -> float | None:
        """Score of the last scored step; None during warm-up."""
        return self._last_score

    @property
    def audio_time(self) -> float:
        """Audio time of the last step on this connection."""
        return self._audio_time

    @property
    def pause_start(self) -> float:
        """Audio time at which the current (or last) pause began."""
        return self._pause_start

    @property
    def commit_time(self) -> float:
        """Audio time of the last `EndOfTurn`."""
        return self._commit_time

    @property
    def scorer(self) -> Scorer:
        return self._scorer

    @property
    def profile(self) -> TurnProfile:
        return self._profile

    @profile.setter
    def profile(self, profile: TurnProfile) -> None:
        """Takes effect on the next step; the current state is kept."""
        self._profile = profile

    def set_scorer(self, scorer: Scorer) -> None:
        """Replace the scorer, for new weights or a new server model."""
        scorer.reset()
        self._scorer = scorer

    # inputs

    def on_step(self, step: Step) -> Decision | None:
        self._audio_time = t = step.audio_time
        self._steps_seen += 1
        p = self._profile
        if self._steps_seen <= p.warmup_steps:
            # warm-up: the head has no context yet, its score is not used
            return None
        self._last_score = score = self._scorer.on_step(step)
        waiting = self._acoustic_overdue(t)
        state = self._state

        if state is TurnState.IDLE:
            if p.start_threshold is not None and score <= p.start_threshold:
                # IDLE -> SPEAKING: onset score, before any word
                return self._open_turn(t - STEP_DURATION)
            return None

        if state is TurnState.SPEAKING:
            if score >= p.pause_threshold:
                # SPEAKING -> PAUSED: the silence clock starts now
                self._state = TurnState.PAUSED
                self._pause_start = t
                self._confirm_count = 0
                return Paused(t)
            return None

        if state is TurnState.COMMITTED:
            return None

        # PAUSED or EAGER
        if score < p.resume_threshold:
            # PAUSED/EAGER -> SPEAKING: the speaker resumed
            return self._resume()
        silence = t - self._pause_start + TIME_EPSILON
        if silence >= p.max_silence:
            # PAUSED/EAGER -> COMMITTED: `max_silence` ends the turn whatever the score
            return self._commit()

        if waiting:
            if score < p.commit_threshold:
                # a step not decided on still breaks the run of confirming steps
                self._confirm_count = 0
            return None
        if state is TurnState.PAUSED:
            if self._eager_allowed():
                if silence >= p.min_silence and score >= p.eager_threshold:
                    # PAUSED -> EAGER
                    self._state = TurnState.EAGER
                    self._eager_start = t
                    self._eager_count += 1
                    self._confirm_count = 0
                    return Eager(t)
            elif self._confirmed(score, silence >= p.min_silence):
                # PAUSED -> COMMITTED: no eager entry allowed, the passive score confirms
                return self._commit()
            return None

        # EAGER
        if t - self._eager_start + TIME_EPSILON >= p.confirm_timeout:
            # EAGER -> COMMITTED: `confirm_timeout`
            return self._commit()
        if self._confirmed(score, True):
            # EAGER -> COMMITTED: the post-flush score confirms
            return self._commit()
        return None

    def on_word(self, word: Word) -> Decision | None:
        self._scorer.on_word(word, self._audio_time)
        if not word.text.strip():
            return None
        state = self._state
        if state is TurnState.IDLE:
            # IDLE -> SPEAKING: first word of a turn
            return self._open_turn(word.start_time)
        if state in (TurnState.PAUSED, TurnState.EAGER) and word.start_time >= self._pause_start:
            # PAUSED/EAGER -> SPEAKING: a word spoken after the pause began
            return self._resume()
        return None

    def on_flush_sent(self) -> None:
        self._scorer.on_flush()

    def on_acoustic_request(self, audio_time: float) -> None:
        """An acoustic score of the audio up to `audio_time` is being computed."""
        self._acoustic_pending.append(audio_time)

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        """Report a requested score, or None: the last score no longer holds from
        `audio_time` on. A score whose request was given up on is dropped."""
        if score is not None:
            if audio_time not in self._acoustic_pending:
                return  # given up on: deciding without it already
            self._acoustic_pending.remove(audio_time)
        self._scorer.on_acoustic(score, audio_time)

    def on_turn_closed(self, *, next_turn_started: bool = False) -> None:
        """The caller closed the turn: per-turn context starts over.

        Args:
            next_turn_started: Speech of the next turn was heard while COMMITTED; the
                predictor goes straight to SPEAKING.
        """
        self._scorer.on_turn_end()
        self._state = TurnState.SPEAKING if next_turn_started else TurnState.IDLE
        self._eager_count = 0
        self._confirm_count = 0

    def reset(self, *, keep_turn: bool = False) -> None:
        """The connection is over; the next one restarts the audio clock at zero.

        Args:
            keep_turn: An open turn continues on the next connection: SPEAKING stays
                SPEAKING, PAUSED and EAGER continue as PAUSED from the new connection's
                time 0. A speaker who was silent stays silent; restarting in SPEAKING
                would wait for the new connection's score to find the pause again,
                seconds later. Without it, or from COMMITTED, the predictor returns to
                IDLE.
        """
        if keep_turn and self._state in (TurnState.PAUSED, TurnState.EAGER):
            self._state = TurnState.PAUSED
            self._pause_start = 0.0
        elif not (keep_turn and self._state is TurnState.SPEAKING):
            self._state = TurnState.IDLE
            self._eager_count = 0
        self._confirm_count = 0
        self._audio_time = 0.0
        self._steps_seen = 0
        self._last_score = None
        self._acoustic_pending.clear()
        self._scorer.reset()

    # transitions

    def _open_turn(self, start: float) -> TurnStarted:
        self._state = TurnState.SPEAKING
        return TurnStarted(start)

    def _resume(self) -> Resumed:
        self._state = TurnState.SPEAKING
        self._confirm_count = 0
        return Resumed(self._audio_time)

    def _commit(self) -> EndOfTurn:
        self._state = TurnState.COMMITTED
        self._commit_time = self._audio_time
        return EndOfTurn(self._audio_time)

    def _confirmed(self, score: float, eligible: bool) -> bool:
        if eligible and score >= self._profile.commit_threshold:
            self._confirm_count += 1
        else:
            self._confirm_count = 0
        return self._confirm_count >= self._profile.confirm_steps

    def _acoustic_overdue(self, t: float) -> bool:
        """A requested score is late at the step at `t`; requests late by more than
        `ACOUSTIC_WAIT_STEPS` steps are given up."""
        tol = ACOUSTIC_TIME_TOLERANCE
        limit = ACOUSTIC_WAIT_STEPS * STEP_DURATION + tol
        pending = self._acoustic_pending
        pending[:] = [r for r in pending if t - r <= limit]
        return any(t > r + tol for r in pending)

    def _eager_allowed(self) -> bool:
        return self._profile.preflight and self._eager_count < self._profile.max_eager_per_turn
