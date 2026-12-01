"""The turn state machine: Gradium signals in, turn-taking actions out.

When a turn starts, pauses and ends is decided by `predictor.EndOfTurnPredictor`; this
machine turns those decisions into transcripts and flushes. It buffers the words of the
turn, sends the flushes that recover the words held by the model delay, answers manual
flushes and carries a turn across reconnects. Like the predictor, it has no asyncio, no
sockets and no wall clock: its only clock is the audio time carried by `Step` messages
(`Step.audio_time`, seconds of audio the server has processed on this connection). The
stream and the offline simulator drive this same class.

Inputs:
    `on_signal(sig)`: one parsed server message (see `signals`).
    `request_flush()`: the framework asked for a manual flush (`manual_flush=True`).
    `finalize(keep_turn)`: the connection is over (end of input, socket lost, reconnect).
    `on_acoustic_request(time)`, `on_acoustic(score, time)`: an acoustic score of the
        connection's audio, passed to the predictor (see `predictor`). Decisions only
        happen on steps, so these return no action.
    `on_energy(energy)`: level features of the audio sent, for the anticipator of the
        `anticipate` preset (see `predictor`, "Anticipation"). No action either.

Outputs: a sequence of actions (`StartOfSpeech`, `Interim`, `Preflight`, `Final`,
`EndOfSpeech`, `SendFlush`). The caller executes them in order.

The machine's state is the predictor's (see `predictor` for the transitions). What the
machine does on each decision:
    `TurnStarted`   `StartOfSpeech`, then an `Interim` when a word opened the turn.
    `Eager`         send a flush; once its reply is complete (see "Flush replies"),
                    emit `Preflight` with every pending word of the turn.
    `Resumed`       forget the pause's flush. The interim that follows the new words
                    makes the framework cancel the preemptive generation.
    `EndOfTurn`     COMMITTED: wait for the flush that returns the words still held by
                    the model delay, reusing the eager flush when there is one. Once its
                    reply is complete, emit `Final` then `EndOfSpeech` and return to
                    IDLE, as does `FLUSH_REPLY_TIMEOUT` of audio without a reply.
Other transitions, owned by the machine:
    any -> IDLE            `finalize()`, server `end_of_stream`, server `error`, a new
                           `ready` after steps on the old connection: buffered words are
                           emitted as `Final`, then `EndOfSpeech`.
    open -> SPEAKING       `finalize(keep_turn=True)` (a reconnect, or a lost socket the
    or PAUSED              stream retries): buffered words are emitted as `Final` without
                           `EndOfSpeech`. The framework appends that final to the user's
                           turn, which continues on the next connection; ending the turn
                           there would cut the user off mid-sentence. A COMMITTED turn is
                           completed instead: it had already ended.
    any open -> IDLE       the reply to a manual flush: `Final` (possibly empty), then
                           `EndOfSpeech`.

Choices for the edge cases:
    Flush replies. `flushed` comes before the turn's last word. The server answers once
    it has run the model delay out, but it sends a word only after processing some audio
    past that word's end, flush or not: 0.16 to 0.32 s past it for a plain word, 0.4 to
    0.6 s for a short number, about 1 s for a date or a phone number it formats. When the
    flush closely follows the speech end, the last word arrives 1 to 4 steps after the
    reply (live, `responsive` preset: 18 of 48 turns). So a reply to a pause flush (eager
    or commit) counts as complete only on the `FLUSH_SETTLE_STEPS`-th step after it;
    the preflight and the final both wait for that. A preflight without the last word
    would start a generation the word then cancels. A manual flush is answered at its
    reply: the framework may stop sending audio once it has asked (push-to-talk), and
    no step would come.
    Late words. In COMMITTED, words that start before the commit point belong to the
    committed turn; later ones are held and open the next turn once the committed one is
    emitted. A word that arrives after the turn was emitted opens the next turn, even
    when it started before the commit point: the server sends each word once, so it is
    speech the committed turn does not contain. This happens when the speaker resumes
    between an eager flush and the commit (the commit reuses that flush, which predates
    the word), and for a word the server formats longer than `FLUSH_SETTLE_STEPS` (a
    date, a phone number). Opening a turn lets the user barge in on a reply to a turn that was cut
    short; dropping the word would lose it.
    Flush replies after a resume. A reply to an eager flush only emits a preflight
    while still in EAGER for that same flush; after a resume it is ignored (the words it
    returned were already emitted as interims).
    Flushes in flight. Every flush gets a fresh id. The server answers in order, so a
    reply answers every older flush still pending. A manual flush and an eager flush can
    be in flight together; each gets its own answer. A manual flush is answered by the
    first `Final` emitted after it was sent: when the turn ends on its own before the
    reply (the commit reused an eager flush), the reply adds no second, empty `Final`.
    No words. A turn opened by `start_threshold` may end with no word: it emits
    `EndOfSpeech` without `Final` (the framework ignores empty finals anyway), except in
    answer to a manual flush, which always gets a `Final`.
    Duplicate preflight. A second EAGER entry whose words did not change emits no new
    preflight: the generation started for the first one is still valid, and another
    preflight would cancel and restart it, spending one of the framework's preemptive
    generation slots.
    Speech end time. The end time of the last word (`WordEnd.stop_time`) when known,
    else its start time; with no word, the audio time at which the pause began, else the
    last step's audio time.
"""

from __future__ import annotations

import enum
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

from .anticipation import Anticipator, EnergyStep
from .predictor import (
    TIME_EPSILON,
    Eager,
    EndOfTurn,
    EndOfTurnPredictor,
    Paused,
    Resumed,
    TurnStarted,
    TurnState,
)
from .profiles import TurnProfile
from .scorer import Scorer
from .signals import (
    STEP_DURATION,
    EndOfStream,
    Flushed,
    Ready,
    ServerError,
    Signal,
    Step,
    Word,
    WordEnd,
)

__all__ = [
    "ANTICIPATED_SETTLE_STEPS",
    "FLUSH_REPLY_TIMEOUT",
    "FLUSH_SETTLE_STEPS",
    "Action",
    "EndOfSpeech",
    "Final",
    "Interim",
    "Preflight",
    "SendFlush",
    "StartOfSpeech",
    "TurnMachine",
    "TurnState",
]

# Audio, in seconds, COMMITTED waits for its flush reply before emitting what it has.
# Measured replies take about 0.32 s; steps stall during a flush and then catch up, so
# this only fires when the server never answers.
FLUSH_REPLY_TIMEOUT = 1.5
# Steps after the reply to a pause flush before its words are all in (module docstring,
# "Flush replies"). The earlier the flush after the speech end, the later the last word
# comes after `flushed`. Live, 48 sentences at real-time pacing, with the flush at an
# eager score of 0.75 (the `responsive` preset): k = 0 in 28 turns, 1 in 3, 2 in 7, 3 in
# 3, 4 in 4, and 5, 7 for two flushes sent before the speech end, 10 for a date. With the
# flush at 0.85, k <= 3 for plain words. Counting on the 5th step covers k <= 4; steps
# catch up 28 ms apart after a reply, so each step of wait costs about 30 ms.
FLUSH_SETTLE_STEPS = 5
# Steps after the reply to an anticipated flush before it can count as complete; the
# audio level decides the rest (module docstring, "Flush replies").
ANTICIPATED_SETTLE_STEPS = 1
# Flushes awaiting a reply. Only a server that never answers fills this; the oldest is
# then forgotten.
_MAX_PENDING_FLUSHES = 16
# Words of the next turn heard while COMMITTED waits for its flush reply.
_MAX_HELD_WORDS = 64


@dataclass(frozen=True, slots=True)
class StartOfSpeech:
    """A turn opened. `start_time` is in connection audio time."""

    start_time: float


@dataclass(frozen=True, slots=True)
class Interim:
    """Every pending word of the turn, after a new word arrived."""

    text: str
    start_time: float
    end_time: float


@dataclass(frozen=True, slots=True)
class Preflight:
    """Every pending word of the turn, which has probably ended."""

    text: str
    start_time: float
    end_time: float


@dataclass(frozen=True, slots=True)
class Final:
    """Every pending word of the turn, now final. Empty only in answer to a manual flush."""

    text: str
    start_time: float
    end_time: float


@dataclass(frozen=True, slots=True)
class EndOfSpeech:
    """The turn ended. `end_time` is the speech end time, in connection audio time."""

    text: str
    start_time: float
    end_time: float


@dataclass(frozen=True, slots=True)
class SendFlush:
    """Send `{"type": "flush", "flush_id": flush_id}` to the server."""

    flush_id: int


Action: TypeAlias = StartOfSpeech | Interim | Preflight | Final | EndOfSpeech | SendFlush

_NO_ACTIONS: tuple[Action, ...] = ()


class _Purpose(enum.Enum):
    EAGER = "eager"
    COMMIT = "commit"
    MANUAL = "manual"


class _Word:
    __slots__ = ("text", "start", "stop")

    def __init__(self, text: str, start: float) -> None:
        self.text = text
        self.start = start
        self.stop: float | None = None

    @property
    def end(self) -> float:
        return self.stop if self.stop is not None else self.start


class TurnMachine:
    """Turn-taking actions for one Gradium stream. See the module docstring."""

    def __init__(
        self, profile: TurnProfile, scorer: Scorer, anticipator: Anticipator | None = None
    ) -> None:
        self._predictor = EndOfTurnPredictor(profile, scorer, anticipator)
        self._out: list[Action] = []

        # connection scope
        self._next_flush_id = 1
        # (flush id, purpose, audio time when sent), oldest first
        self._pending_flushes: deque[tuple[int, _Purpose, float]] = deque(
            maxlen=_MAX_PENDING_FLUSHES
        )
        # manual flushes already answered by a `Final` emitted after they were sent
        self._answered_manual: set[int] = set()
        self._last_word: _Word | None = None

        # turn scope
        self._words: list[_Word] = []
        self._held_words: list[_Word] = []
        self._turn_start = 0.0
        self._preflight_text: str | None = None

        # pause scope: the flush sent in this pause, eager or commit
        self._pause_flush: int | None = None
        self._pause_flush_answered = False
        # audio time of the step on which the pause flush's reply is complete
        self._pause_flush_due: float | None = None
        # the pause flush was sent on anticipation (module docstring, "Flush replies")
        self._pause_flush_anticipated = False

    @property
    def predictor(self) -> EndOfTurnPredictor:
        return self._predictor

    @property
    def state(self) -> TurnState:
        return self._predictor.state

    @property
    def last_score(self) -> float | None:
        """Score of the last scored step; None during warm-up."""
        return self._predictor.last_score

    @property
    def audio_time(self) -> float:
        """Audio time of the last step on this connection."""
        return self._predictor.audio_time

    @property
    def scorer(self) -> Scorer:
        return self._predictor.scorer

    @property
    def profile(self) -> TurnProfile:
        return self._predictor.profile

    @profile.setter
    def profile(self, profile: TurnProfile) -> None:
        """Takes effect on the next step; the current state is kept."""
        self._predictor.profile = profile

    def set_scorer(self, scorer: Scorer) -> None:
        """Replace the scorer, for new weights or a new server model."""
        self._predictor.set_scorer(scorer)

    def set_anticipator(self, anticipator: Anticipator | None) -> None:
        """Replace the anticipator; None stops anticipating."""
        self._predictor.set_anticipator(anticipator)

    # inputs

    def on_signal(self, sig: Signal) -> Sequence[Action]:
        if isinstance(sig, Step):
            self._on_step(sig)
        elif isinstance(sig, Word):
            self._on_word(sig)
        elif isinstance(sig, WordEnd):
            if self._last_word is not None:
                self._last_word.stop = sig.stop_time
        elif isinstance(sig, Flushed):
            self._on_flushed(sig.flush_id)
        elif isinstance(sig, (EndOfStream, ServerError)):
            # the server has sent every word it will send on this connection
            self._finalize()
        elif isinstance(sig, Ready):
            if self.audio_time > 0 or self._last_word is not None:
                # a new connection, and the old one was never finalized: its audio clock
                # restarts at zero, so nothing open on it can continue
                self._finalize()
            else:
                # already finalized (possibly keeping the turn open): the predictor's
                # state is already that of a new connection; only its scorer's window
                # restarts with the clock
                self._predictor.reset(keep_turn=True)
        return self._take()

    def on_acoustic_request(self, audio_time: float) -> None:
        self._predictor.on_acoustic_request(audio_time)

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        self._predictor.on_acoustic(score, audio_time)

    def on_energy(self, energy: EnergyStep) -> None:
        self._predictor.on_energy(energy)

    def request_flush(self) -> Sequence[Action]:
        """The framework asked to finalise what was heard (`manual_flush=True`).

        Answered when the flush reply arrives: a `Final` with the pending words, empty
        when nothing was heard, then `EndOfSpeech` if a turn was open.
        """
        self._send_flush(_Purpose.MANUAL)
        return self._take()

    def finalize(self, *, keep_turn: bool = False) -> Sequence[Action]:
        """The connection is over: emit every buffered word.

        Called on end of input, a lost socket and a reconnect. Words the model delay
        still holds on the server are lost with the socket; every word received is
        emitted. A pending manual flush is answered here.

        Args:
            keep_turn: Another connection takes over (a reconnect or a retry). An open
                turn is not ended: its words are emitted as `Final` and the turn stays
                open, so it ends on the next connection. Without it, the machine returns
                to IDLE with `EndOfSpeech`.
        """
        self._finalize(keep_turn=keep_turn)
        return self._take()

    # signal handling

    def _on_step(self, step: Step) -> None:
        due = self._pause_flush_due
        if (
            due is not None
            and step.audio_time + TIME_EPSILON >= due
            and (not self._pause_flush_anticipated or self.state is TurnState.COMMITTED)
        ):
            # the words the reply promised are in: preflight, or end the committed turn
            self._pause_flush_complete()
        if self.state is TurnState.COMMITTED:
            self._predictor.on_step(step)  # ignored while COMMITTED, but keeps the clock
            if step.audio_time - self._predictor.commit_time + TIME_EPSILON >= (
                FLUSH_REPLY_TIMEOUT
            ):
                # COMMITTED -> IDLE: the flush reply never came; emit what we have
                self._complete_turn()
            return
        self._decide(step)
        due = self._pause_flush_due
        if (
            self._pause_flush_anticipated
            and due is not None
            and step.audio_time + TIME_EPSILON >= due
            and self._anticipated_reply_settled()
        ):
            # read after the step's decision: it needs this step's audio level
            self._pause_flush_complete()

    def _anticipated_reply_settled(self) -> bool:
        if self.state is TurnState.COMMITTED:
            return True
        anticipator = self._predictor.anticipator
        settle = anticipator.knobs.settle if anticipator is not None else 0.0
        return self._predictor.silence() + TIME_EPSILON >= settle

    def _decide(self, step: Step) -> None:
        decision = self._predictor.on_step(step)
        if isinstance(decision, TurnStarted):
            self._open_turn(decision.time)
        elif isinstance(decision, (Paused, Resumed)):
            # a flush from an earlier pause no longer covers the words to come
            self._forget_pause_flush()
        elif isinstance(decision, Eager):
            if decision.opened is not None:
                # IDLE -> EAGER on anticipation: the turn opens before any of its words
                self._open_turn(decision.opened)
            self._forget_pause_flush()
            self._pause_flush = self._send_flush(_Purpose.EAGER)
            self._pause_flush_anticipated = self._predictor.anticipated
        elif isinstance(decision, EndOfTurn):
            self._commit()

    def _on_word(self, sig: Word) -> None:
        was_committed = self.state is TurnState.COMMITTED
        decision = self._predictor.on_word(sig)
        text = sig.text.strip()
        if not text:
            return
        word = _Word(text, sig.start_time)
        self._last_word = word

        if was_committed:
            if word.start < self._predictor.commit_time:
                # a delayed word of the committed turn, returned by its flush
                self._words.append(word)
                self._emit_interim()
            elif len(self._held_words) < _MAX_HELD_WORDS:
                # the next turn started while the flush reply is pending
                self._held_words.append(word)
            return

        self._words.append(word)
        if isinstance(decision, TurnStarted):
            # IDLE -> SPEAKING: first word of a turn
            self._open_turn(decision.time)
        elif isinstance(decision, Resumed):
            # a word spoken after the pause began; earlier words are the delayed tail of
            # the speech before the pause
            self._forget_pause_flush()
        self._emit_interim()

    # flush handling

    def _send_flush(self, purpose: _Purpose) -> int:
        flush_id = self._next_flush_id
        self._next_flush_id += 1
        self._pending_flushes.append((flush_id, purpose, self.audio_time))
        self._predictor.on_flush_sent()
        self._out.append(SendFlush(flush_id))
        return flush_id

    def _on_flushed(self, flush_id: int) -> None:
        # replies come in order: this one also answers every older pending flush
        while self._pending_flushes and self._pending_flushes[0][0] <= flush_id:
            pending_id, purpose, sent_at = self._pending_flushes.popleft()
            if purpose is _Purpose.MANUAL:
                if pending_id in self._answered_manual:
                    self._answered_manual.discard(pending_id)
                else:
                    self._answer_manual_flush(sent_at)
            elif pending_id == self._pause_flush:
                # the turn's last word may still be on its way (module docstring)
                steps = (
                    ANTICIPATED_SETTLE_STEPS
                    if self._pause_flush_anticipated
                    else (FLUSH_SETTLE_STEPS)
                )
                self._pause_flush_due = self.audio_time + steps * STEP_DURATION
                if steps == 0:
                    self._pause_flush_complete()
            # else: a flush from a pause the speaker already resumed from; its words
            # were emitted as interims when they arrived

    def _pause_flush_complete(self) -> None:
        self._pause_flush_due = None
        self._pause_flush_answered = True
        if self.state is TurnState.EAGER:
            self._emit_preflight()
        elif self.state is TurnState.COMMITTED:
            # COMMITTED -> IDLE: every held word of the turn is in
            self._complete_turn()

    def _forget_pause_flush(self) -> None:
        self._pause_flush = None
        self._pause_flush_answered = False
        self._pause_flush_due = None
        self._pause_flush_anticipated = False

    def _answer_manual_flush(self, sent_at: float) -> None:
        if self.state is TurnState.IDLE:
            self._out.append(Final("", sent_at, sent_at))
            return
        # any open state -> IDLE: the caller ends the turn
        self._emit_turn_end(final_always=True)
        self._end_turn()

    # transitions

    def _open_turn(self, start: float) -> None:
        self._turn_start = start
        self._out.append(StartOfSpeech(start))

    def _commit(self) -> None:
        if self._pause_flush is None:
            self._pause_flush = self._send_flush(_Purpose.COMMIT)
        elif self._pause_flush_answered:
            # COMMITTED -> IDLE at once: the eager flush already returned the words
            self._complete_turn()

    def _complete_turn(self) -> None:
        self._emit_turn_end(final_always=False)
        self._end_turn()

    def _end_turn(self) -> None:
        held, self._held_words = self._held_words, []
        self._predictor.on_turn_closed(next_turn_started=bool(held))
        self._words = held
        self._preflight_text = None
        self._forget_pause_flush()
        if held:
            # IDLE -> SPEAKING: the next turn began while the last one was committing
            self._open_turn(held[0].start)
            self._emit_interim()

    def _finalize(self, *, keep_turn: bool = False) -> None:
        manual_pending = any(
            p is _Purpose.MANUAL and i not in self._answered_manual
            for i, p, _ in self._pending_flushes
        )
        while self.state is not TurnState.IDLE:
            if keep_turn and self.state is not TurnState.COMMITTED:
                # open -> SPEAKING or PAUSED: hand the turn to the next connection
                text = self._text()
                if text or manual_pending:
                    self._out.append(Final(text, self._start_time(), self._speech_end()))
                manual_pending = False
                self._words = []
                self._preflight_text = None
                self._forget_pause_flush()
                self._turn_start = 0.0
                break
            # any -> IDLE; held words open one more turn, closed by the next iteration
            self._emit_turn_end(final_always=manual_pending)
            manual_pending = False
            self._end_turn()
        if manual_pending:
            self._out.append(Final("", self.audio_time, self.audio_time))
        self._pending_flushes.clear()
        self._answered_manual.clear()
        self._last_word = None
        self._predictor.reset(keep_turn=keep_turn)

    # output

    def _text(self) -> str:
        return " ".join(w.text for w in self._words)

    def _start_time(self) -> float:
        return self._words[0].start if self._words else self._turn_start

    def _speech_end(self) -> float:
        if self._words:
            return self._words[-1].end
        if self.state in (TurnState.PAUSED, TurnState.EAGER, TurnState.COMMITTED):
            return self._predictor.pause_start
        return self.audio_time

    def _emit_interim(self) -> None:
        self._out.append(Interim(self._text(), self._start_time(), self._words[-1].end))

    def _emit_preflight(self) -> None:
        text = self._text()
        if not text or text == self._preflight_text:
            return
        self._preflight_text = text
        self._out.append(Preflight(text, self._start_time(), self._speech_end()))

    def _emit_turn_end(self, *, final_always: bool) -> None:
        text = self._text()
        start, end = self._start_time(), self._speech_end()
        if text or final_always:
            self._out.append(Final(text, start, end))
            # this final answers every manual flush sent before it
            self._answered_manual.update(
                i for i, p, _ in self._pending_flushes if p is _Purpose.MANUAL
            )
        self._out.append(EndOfSpeech(text, start, end))

    def _take(self) -> Sequence[Action]:
        if not self._out:
            return _NO_ACTIONS
        out, self._out = self._out, []
        return out
