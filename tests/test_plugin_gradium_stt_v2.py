"""Tests for `STTv2`: its turn state machine, presets and websocket stream.

Machine and predictor tests drive `TurnMachine` and `EndOfTurnPredictor` directly with
scripted scores (the fake scorer returns the first horizon probability as the score). Stream tests run the real stream against a
scripted fake Gradium server.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, APIStatusError
from livekit.agents.stt import SpeechEvent, SpeechEventType
from livekit.plugins.gradium.stt_v2 import machine as m, predictor as p, signals
from livekit.plugins.gradium.stt_v2.profiles import TurnProfile, preset

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time]

# ---------------------------------------------------------------------------
# machine helpers

# A profile pinned for the tests, independent of the provisional preset values.
PROFILE = TurnProfile(
    eager_threshold=0.5,
    commit_threshold=0.8,
    min_silence=0.16,
    max_silence=2.0,
    confirm_steps=1,
    confirm_timeout=1.0,
    max_eager_per_turn=2,
    pause_threshold=0.3,
    resume_threshold=0.1,
    start_threshold=None,
    warmup_steps=0,
    delay_in_frames=10,
    preflight=True,
    weights=None,
)
# Scores named by what they do under PROFILE.
SPEECH = 0.0  # below resume_threshold: talking
HOLD = 0.4  # paused, below eager_threshold
LIKELY = 0.6  # enters EAGER, below commit_threshold
END = 0.9  # commits

A = TypeVar("A", bound=m.Action)


class FakeScorer:
    """Returns the first horizon probability as the score and counts the calls."""

    name = "fake"

    def __init__(self) -> None:
        self.steps = 0
        self.flushes = 0
        self.turn_ends = 0
        self.acoustic: list[tuple[float | None, float]] = []

    def reset(self) -> None:
        pass

    def on_step(self, step: signals.Step) -> float:
        self.steps += 1
        return step.probs[0]

    def on_word(self, word: signals.Word, audio_time: float) -> None:
        pass

    def on_flush(self) -> None:
        self.flushes += 1

    def on_turn_end(self) -> None:
        self.turn_ends += 1

    def on_acoustic(self, score: float | None, audio_time: float) -> None:
        self.acoustic.append((score, audio_time))


class Driver:
    """Feeds a machine one 80 ms step at a time and records every action it returns."""

    def __init__(self, **knobs: Any) -> None:
        self.scorer = FakeScorer()
        self.machine = m.TurnMachine(dataclasses.replace(PROFILE, **knobs), self.scorer)
        self.t = 0.0
        self.score = SPEECH
        self.actions: list[m.Action] = []

    def _record(self, actions: Sequence[m.Action]) -> None:
        self.actions.extend(actions)

    def steps(self, score: float, n: int = 1) -> Driver:
        self.score = score
        for _ in range(n):
            self.t = round(self.t + signals.STEP_DURATION, 6)
            self._record(self.machine.on_signal(signals.Step(self.t, (score,) * 4)))
        return self

    def seconds(self, score: float, duration: float) -> Driver:
        return self.steps(score, round(duration / signals.STEP_DURATION))

    def word(self, text: str, start: float | None = None, stop: float | None = None) -> Driver:
        """A word starting at `start` (default: now), as it arrives from the server."""
        start = self.t if start is None else start
        self._record(self.machine.on_signal(signals.Word(text, start)))
        if stop is not None:
            self._record(self.machine.on_signal(signals.WordEnd(stop)))
        return self

    def speak(self, *words: str) -> Driver:
        """Speech scores, then the words as if just transcribed."""
        self.steps(SPEECH, 2)
        for w in words:
            self.word(w)
        return self

    def flushed(self, flush_id: int | None = None, *, settle: bool = True) -> Driver:
        """Answer `flush_id`, by default the last flush sent. With `settle`, the server
        goes on as it does after a reply: `FLUSH_SETTLE_STEPS` steps at the last score,
        after which a reply to a pause flush is complete."""
        if flush_id is None:
            flush_id = self.of(m.SendFlush)[-1].flush_id
        self._record(self.machine.on_signal(signals.Flushed(flush_id)))
        if settle:
            self.steps(self.score, m.FLUSH_SETTLE_STEPS)
        return self

    def request_flush(self) -> Driver:
        self._record(self.machine.request_flush())
        return self

    def finalize(self) -> Driver:
        self._record(self.machine.finalize())
        return self

    def finalize_keeping_turn(self) -> Driver:
        self._record(self.machine.finalize(keep_turn=True))
        return self

    def on(self, sig: signals.Signal) -> Driver:
        self._record(self.machine.on_signal(sig))
        return self

    def of(self, cls: type[A]) -> list[A]:
        return [a for a in self.actions if isinstance(a, cls)]

    def texts(self, cls: type[m.Interim | m.Preflight | m.Final]) -> list[str]:
        return [a.text for a in self.of(cls)]

    def clear(self) -> Driver:
        self.actions.clear()
        return self

    @property
    def state(self) -> m.TurnState:
        return self.machine.state


def _until_eager(d: Driver) -> Driver:
    """Pause long enough at an eager score to enter EAGER under PROFILE."""
    return d.steps(HOLD).seconds(LIKELY, PROFILE.min_silence)


# ---------------------------------------------------------------------------
# predictor, driven on its own as the eot-bench adapter can


def test_predictor_ends_the_turn_at_the_deciding_step() -> None:
    # eot-bench reports the decision time: the predictor must stamp the end of turn with
    # the step that decides it, without waiting for the flush reply the machine needs to
    # emit the transcript, and must not take it back once made. Flushes reach the scorer
    # only through the caller, who sends them; the predictor never assumes one was sent.
    scorer = FakeScorer()
    predictor = p.EndOfTurnPredictor(PROFILE, scorer)
    decisions: list[p.Decision | None] = []
    t = 0.0

    def step(score: float) -> None:
        nonlocal t
        t = round(t + signals.STEP_DURATION, 6)
        decisions.append(predictor.on_step(signals.Step(t, (score,) * 4)))

    step(SPEECH)
    step(SPEECH)
    decisions.append(predictor.on_word(signals.Word("hi", 0.1)))
    step(HOLD)
    step(LIKELY)
    step(LIKELY)
    assert scorer.flushes == 0
    predictor.on_flush_sent()
    step(END)
    step(SPEECH)

    assert [d for d in decisions if d is not None] == [
        p.TurnStarted(0.1),
        p.Paused(0.24),
        p.Eager(0.4),
        p.EndOfTurn(0.48),
    ]
    assert predictor.state is p.TurnState.COMMITTED
    assert scorer.flushes == 1
    predictor.on_turn_closed()
    assert predictor.state is p.TurnState.IDLE


class _Predictor:
    """An `EndOfTurnPredictor` over `FakeScorer`, fed one 80 ms step at a time."""

    def __init__(self) -> None:
        self.scorer = FakeScorer()
        self.predictor = p.EndOfTurnPredictor(PROFILE, self.scorer)
        self.t = 0.0

    def step(self, score: float) -> p.Decision | None:
        self.t = round(self.t + signals.STEP_DURATION, 6)
        return self.predictor.on_step(signals.Step(self.t, (score, score, score, score)))

    def paused_long_enough(self) -> _Predictor:
        """A turn, then a pause past `min_silence`, still below the eager score."""
        self.step(SPEECH)
        self.predictor.on_word(signals.Word("hi", self.t))
        for _ in range(4):
            self.step(HOLD)
        assert self.predictor.state is p.TurnState.PAUSED
        return self


def test_overdue_acoustic_score_holds_decisions_for_two_steps_at_most() -> None:
    # The simulator and the training tables read an acoustic score from the step after
    # its audio. Live, a slower inference must not let the predictor flush or commit on
    # a score that lacks it, nor stall the turn: it waits `ACOUSTIC_WAIT_STEPS` steps,
    # then decides without it and drops the late result.
    d = _Predictor().paused_long_enough()
    requested = d.t
    d.predictor.on_acoustic_request(requested)
    held = [d.step(LIKELY) for _ in range(p.ACOUSTIC_WAIT_STEPS)]
    assert held == [None] * p.ACOUSTIC_WAIT_STEPS
    assert isinstance(d.step(LIKELY), p.Eager)
    d.predictor.on_acoustic(0.9, requested)
    assert d.scorer.acoustic == []


def test_steps_held_for_an_acoustic_score_still_break_a_confirmation_run() -> None:
    # `confirm_steps` asks for that many consecutive steps at the commit threshold. A
    # low step on which the predictor waited for an acoustic score is still a step: it
    # must end the run, or two high steps around a dip would commit the turn.
    d = _Predictor().paused_long_enough()
    d.predictor.profile = dataclasses.replace(PROFILE, confirm_steps=2)
    assert isinstance(d.step(LIKELY), p.Eager)
    assert d.step(END) is None  # one confirming step
    d.predictor.on_acoustic_request(d.t)
    assert [d.step(HOLD) for _ in range(p.ACOUSTIC_WAIT_STEPS)] == [None, None]
    assert d.step(END) is None  # a new run starts here
    assert isinstance(d.step(END), p.EndOfTurn)


def test_acoustic_score_in_before_the_next_step_delays_nothing() -> None:
    # A replay delivers every result before the next step: the predictor must then decide
    # at exactly the steps it would without the wait, so replays match training.
    d = _Predictor().paused_long_enough()
    t = d.t
    d.predictor.on_acoustic_request(t)
    d.predictor.on_acoustic(0.9, t)
    assert isinstance(d.step(LIKELY), p.Eager)
    assert d.scorer.acoustic == [(0.9, t)]


def test_acoustic_result_from_the_previous_connection_is_dropped() -> None:
    # The audio clock restarts with each connection: a score computed on the old one
    # describes other audio and must not reach the scorer of the new one, even when the
    # turn carries over.
    d = _Predictor().paused_long_enough()
    d.predictor.on_acoustic_request(d.t)
    d.predictor.reset(keep_turn=True)
    d.predictor.on_acoustic(0.9, d.t)
    assert d.scorer.acoustic == []


# ---------------------------------------------------------------------------
# machine


def test_hold_then_resume_ends_no_turn() -> None:
    # A mid-sentence hold that never looks like an end must not end the turn or flush.
    d = Driver().speak("so", "I", "think").seconds(HOLD, 1.0)
    assert d.state is m.TurnState.PAUSED
    d.steps(SPEECH).word("that")
    assert d.state is m.TurnState.SPEAKING
    assert not d.of(m.Final) and not d.of(m.EndOfSpeech) and not d.of(m.SendFlush)
    assert d.texts(m.Interim)[-1] == "so I think that"


def test_eager_then_resume_emits_a_differing_interim_and_no_final() -> None:
    # After a preflight, resumed speech must produce an interim that differs from the
    # preflight (so the framework cancels the preemptive generation) and no final.
    d = _until_eager(Driver().speak("book", "a", "table"))
    assert d.state is m.TurnState.EAGER
    d.flushed()
    assert d.texts(m.Preflight) == ["book a table"]
    d.steps(SPEECH).word("for", start=d.t)
    assert d.state is m.TurnState.SPEAKING
    assert d.texts(m.Interim)[-1] == "book a table for"
    assert not d.of(m.Final) and not d.of(m.EndOfSpeech)


def test_committed_turn_final_equals_preflight_and_carries_word_end() -> None:
    # The preemptive generation is adopted only when the final equals the preflight, and
    # the framework measures its endpointing delay from END_OF_SPEECH's end time.
    d = Driver().steps(SPEECH, 2).word("hello", 0.1, 0.4).word("there", 0.5, 0.83)
    _until_eager(d).flushed().steps(END)
    assert d.texts(m.Preflight) == d.texts(m.Final) == ["hello there"]
    (eos,) = d.of(m.EndOfSpeech)
    assert eos.end_time == pytest.approx(0.83)
    assert len(d.of(m.SendFlush)) == 1
    assert d.state is m.TurnState.IDLE
    assert d.scorer.turn_ends == 1


@pytest.mark.parametrize("server_answers", [True, False])
def test_max_silence_always_ends_the_turn(server_answers: bool) -> None:
    # A score stuck below every threshold, or a server that never answers the flush,
    # must not hold the turn open: max_silence commits and the turn is emitted.
    d = Driver().speak("hmm").seconds(HOLD, PROFILE.max_silence + signals.STEP_DURATION)
    assert d.state is m.TurnState.COMMITTED
    assert len(d.of(m.SendFlush)) == 1
    if server_answers:
        d.flushed()
    else:
        d.seconds(HOLD, m.FLUSH_REPLY_TIMEOUT)
    assert d.texts(m.Final) == ["hmm"]
    assert len(d.of(m.EndOfSpeech)) == 1
    assert d.state is m.TurnState.IDLE


@pytest.mark.parametrize("committed_first", [False, True])
def test_last_word_sent_after_the_flush_reply_joins_the_preflight_and_final(
    committed_first: bool,
) -> None:
    # Gradium answers a flush before sending the turn's last word when the flush closely
    # follows the speech end: live, the word came 1 to 3 steps after `flushed`. A final
    # without it gives the word to a second turn (two LLM requests, the first cancelled);
    # a preflight without it starts a generation the word then cancels. Both wait.
    d = _until_eager(Driver().speak("swap", "it", "for", "a"))
    if committed_first:
        d.steps(END)
        assert d.state is m.TurnState.COMMITTED
    d.flushed(settle=False).steps(d.score, m.FLUSH_SETTLE_STEPS - 1)
    assert not d.of(m.Preflight) and not d.of(m.Final)
    d.word("medium", start=0.1, stop=0.4).steps(d.score)
    if not committed_first:
        assert d.texts(m.Preflight) == ["swap it for a medium"]
        d.steps(END)
    assert d.texts(m.Final) == ["swap it for a medium"]
    assert len(d.of(m.StartOfSpeech)) == 1
    assert d.state is m.TurnState.IDLE


# ---------------------------------------------------------------------------
# anticipation (the `anticipate` preset)


def _anticipation_weights(**knobs: Any) -> Any:
    """Anticipation weights whose score is 0.9 once the audio has been silent for 40 ms
    and 0.05 otherwise: the machine's reaction to the score is what is under test."""
    from livekit.plugins.gradium.stt_v2 import anticipation as an

    column = an.ANTICIPATION_FEATURES.index("e_silrun")
    tree = {
        "feature": [0, -1, -1],
        "threshold": [3.5, 0, 0],
        "left": [1, -1, -1],
        "right": [2, -1, -1],
        "value": [0.0, -2.944, 2.197],
    }
    return an.AnticipationWeights.from_dict(
        {
            "format": an.FORMAT_VERSION,
            "name": "test",
            "model": "m",
            "delay_in_frames": 10,
            "horizon": 0.24,
            "knobs": {
                "flush_threshold": 0.5,
                "arm_window": 0.32,
                "flush_min_silence": 0.08,
                "commit_threshold": 0.5,
                "settle": 0.4,
                "resume_steps": 2,
                "max_flushes_per_turn": 2,
                **knobs,
            },
            "forest": {
                "features": [an.ANTICIPATION_FEATURES[column]],
                "baseline": 0.0,
                "trees": [tree],
            },
        }
    )


class AnticipatingDriver(Driver):
    """`Driver` with an anticipator, fed the level of the audio before each step: `quiet`
    steps are digital silence, others sound. Gradium's score stays at `SPEECH`, as it does
    for the first 0.3 s of a real silence."""

    def __init__(self, **knobs: Any) -> None:
        super().__init__()
        from livekit.plugins.gradium.stt_v2.anticipation import Anticipator

        self.machine.set_anticipator(Anticipator(_anticipation_weights(**knobs)))
        self.silent_frames = 0

    def audio(self, *, quiet: bool, n: int = 1) -> AnticipatingDriver:
        from livekit.plugins.gradium.stt_v2.anticipation import EnergyStep

        for _ in range(n):
            self.silent_frames = self.silent_frames + 8 if quiet else 0
            t = round(self.t + signals.STEP_DURATION, 6)
            level = -60.0 if quiet else -10.0
            values = (
                min(self.silent_frames, 100),
                level,
                level,
                level,
                0.0,
                0.0 if quiet else 1.0,
                level,
                0.0,
                level,
            )
            self.machine.on_energy(EnergyStep(t, tuple(float(v) for v in values)))
            self.steps(SPEECH)
        return self


def test_anticipated_flush_waits_for_the_silence_that_brings_the_last_word() -> None:
    # The anticipator flushes on the first silent steps, so Gradium sends the turn's last
    # word after `flushed`, once it has processed 0.16 to 0.32 s of audio past it. A
    # preflight or final emitted at the reply would give that word to a second turn:
    # both wait until the audio has been silent for `settle`.
    d = AnticipatingDriver().speak("swap", "it", "for", "a")
    d.audio(quiet=False, n=3)
    assert not d.of(m.SendFlush)
    d.audio(quiet=True)  # 80 ms of silence (`flush_min_silence`): flush
    assert d.state is m.TurnState.EAGER and len(d.of(m.SendFlush)) == 1
    d.flushed(settle=False).audio(quiet=True, n=2)
    assert not d.of(m.Preflight) and not d.of(m.Final)
    d.word("medium", start=d.t - 0.4, stop=d.t - 0.24).audio(quiet=True, n=2)
    assert d.texts(m.Final) == ["swap it for a medium"]
    assert all(t == "swap it for a medium" for t in d.texts(m.Preflight))
    assert len(d.of(m.StartOfSpeech)) == 1
    assert d.state is m.TurnState.IDLE


def test_anticipated_turn_ends_about_settle_after_the_silence_starts() -> None:
    # The point of the preset: once the reply is in, the turn ends on the step at which
    # the audio has been silent for `settle`, not 0.3 s later when Gradium's own score
    # rises (it stays at SPEECH here).
    d = AnticipatingDriver().speak("yes")
    d.audio(quiet=False)
    silence_start = d.t
    d.audio(quiet=True).flushed(settle=False)
    while not d.of(m.EndOfSpeech):
        d.audio(quiet=True)
    assert d.t - silence_start == pytest.approx(0.4, abs=1e-6)
    assert d.texts(m.Final) == ["yes"]


def test_sound_after_an_anticipated_flush_resumes_the_turn() -> None:
    # The anticipator is wrong often: speech after its flush must resume the turn (and
    # cancel the preflight through the next interim), not end it.
    d = AnticipatingDriver().speak("I", "want").audio(quiet=True, n=2)
    assert d.state is m.TurnState.EAGER
    d.flushed(settle=False).audio(quiet=False, n=2)
    assert d.state is m.TurnState.SPEAKING
    d.word("two").audio(quiet=False)
    assert not d.of(m.Final) and not d.of(m.EndOfSpeech)
    assert d.texts(m.Interim)[-1] == "I want two"


def test_anticipated_flushes_per_turn_are_capped() -> None:
    # Each anticipated flush stalls the server's steps for a round trip: a speaker who
    # keeps pausing must not trigger more than `max_flushes_per_turn`.
    d = AnticipatingDriver(max_flushes_per_turn=2).speak("one")
    for _ in range(4):
        d.audio(quiet=True, n=2)
        if d.of(m.SendFlush) and d.state is m.TurnState.EAGER:
            d.flushed(settle=False)
        d.audio(quiet=False, n=2)
    assert len(d.of(m.SendFlush)) == 2
    assert not d.of(m.Final)


def test_anticipate_preset_is_responsive_plus_the_anticipator() -> None:
    # `anticipate` must not change the knobs of the turn machine: without its anticipator
    # (other weights, another server model) a stream runs exactly as `responsive`.
    for kind in ("learned", "fallback"):
        assert preset("anticipate", scorer=kind) == preset("responsive", scorer=kind)  # type: ignore[arg-type]


def test_anticipation_overrides_are_validated_at_construction() -> None:
    # A bad anticipation knob must fail when the provider is built, not leave a stream
    # that quietly runs as `responsive`.
    from livekit.plugins.gradium import STTv2

    STTv2(api_key="k", eagerness="anticipate", anticipation_overrides={"flush_min_silence": 0.32})
    with pytest.raises(ValueError):
        STTv2(api_key="k", eagerness="anticipate", anticipation_overrides={"no_such": 1})
    with pytest.raises(ValueError):
        STTv2(api_key="k", eagerness="anticipate", anticipation_overrides={"settle": -1.0})


def test_bundled_anticipation_weights_match_the_bundled_scorer() -> None:
    # The anticipator reads Gradium's probabilities: the stream only runs it with a
    # scorer trained on the same server model and delay. A mismatched bundle would
    # silently turn the preset into `responsive`.
    from livekit.plugins.gradium.stt_v2.anticipation import load_anticipation_weights
    from livekit.plugins.gradium.stt_v2.scorer import load_weights

    a, w = load_anticipation_weights(), load_weights("default")
    assert (a.model, a.delay_in_frames) == (w.model, w.delay_in_frames)


def test_finalize_mid_pause_emits_every_received_word() -> None:
    # A reconnect, server end or end of input must not lose words already received,
    # including the delayed tail that arrives during the pause.
    d = Driver().speak("one", "two").seconds(HOLD, 0.4)
    d.word("three", start=d.t - 0.6)
    d.finalize()
    assert d.texts(m.Final) == ["one two three"]
    assert len(d.of(m.EndOfSpeech)) == 1
    assert d.state is m.TurnState.IDLE


def test_max_eager_per_turn_bounds_flushes_and_preflights() -> None:
    # Every wasted preflight spends one of the framework's preemptive generation slots;
    # the cap bounds them, and the turn can still end once the cap is reached.
    d = Driver().speak("a")
    for i in range(4):
        _until_eager(d)
        if d.state is m.TurnState.EAGER:
            d.flushed()
        d.steps(SPEECH).word(f"w{i}", start=d.t)
    assert len(d.of(m.SendFlush)) == len(d.of(m.Preflight)) == PROFILE.max_eager_per_turn
    d.steps(HOLD).seconds(END, PROFILE.min_silence + signals.STEP_DURATION).flushed()
    assert d.texts(m.Final) == ["a w0 w1 w2 w3"]


def test_preflight_disabled_commits_from_pause_with_a_single_flush() -> None:
    # preflight=False never emits PREFLIGHT_TRANSCRIPT; the commit still flushes once so
    # the final includes the words held by the model delay.
    d = Driver(preflight=False).speak("yes").steps(HOLD).seconds(END, 0.3)
    assert d.state is m.TurnState.COMMITTED
    d.word("please", start=d.t - 0.8).flushed()
    assert not d.of(m.Preflight)
    assert len(d.of(m.SendFlush)) == 1
    assert d.texts(m.Final) == ["yes please"]


@pytest.mark.parametrize(
    ("words", "expected"),
    [((), [""]), (("call", "me"), ["call me"])],
)
def test_manual_flush_is_always_answered_with_a_final(
    words: tuple[str, ...], expected: list[str]
) -> None:
    # commit_user_turn waits for a FINAL_TRANSCRIPT after its flush; it must get one,
    # empty when nothing was heard, and an open turn must end with it. It must come at
    # the reply, with no step after it: push-to-talk stops the audio before asking.
    d = Driver()
    if words:
        d.speak(*words)
    d.request_flush().flushed(settle=False)
    assert d.texts(m.Final) == expected
    assert len(d.of(m.EndOfSpeech)) == (1 if words else 0)
    assert d.state is m.TurnState.IDLE


def test_warmup_steps_cannot_open_a_turn_and_start_threshold_opens_one_before_words() -> None:
    # The head has no context during warm-up, so its scores are neither scored nor
    # acted on; after it, a low score opens the turn before the first word (barge-in).
    d = Driver(warmup_steps=3, start_threshold=0.05).steps(SPEECH, 3)
    assert d.scorer.steps == 0 and d.machine.last_score is None
    assert not d.of(m.StartOfSpeech)
    d.steps(SPEECH)
    assert len(d.of(m.StartOfSpeech)) == 1
    assert d.state is m.TurnState.SPEAKING
    assert not d.of(m.Interim)


def test_delayed_words_do_not_end_a_pause() -> None:
    # Words arrive ~1.2 s after they start, so the tail of the speech before a pause
    # arrives during it. It must join the turn without counting as a resume.
    d = _until_eager(Driver().speak("what", "time"))
    d.word("is", start=d.t - 1.0).word("it", start=d.t - 0.9)
    assert d.state is m.TurnState.EAGER
    d.flushed()
    assert d.texts(m.Preflight) == ["what time is it"]


def test_flush_reply_after_resume_emits_no_preflight() -> None:
    # A preflight sent after the speaker resumed would be stale on arrival and waste a
    # preemptive generation.
    d = _until_eager(Driver().speak("wait")).steps(SPEECH).flushed()
    assert d.state is m.TurnState.SPEAKING
    assert not d.of(m.Preflight)


def test_unchanged_words_are_not_preflighted_twice() -> None:
    # A score dip with no new words leaves the first preemptive generation valid; a
    # second identical preflight would restart it and spend another framework slot.
    d = _until_eager(Driver().speak("maybe")).flushed()
    _until_eager(d.steps(SPEECH)).flushed()
    assert len(d.of(m.SendFlush)) == 2
    assert d.texts(m.Preflight) == ["maybe"]


def test_words_after_the_commit_point_open_the_next_turn() -> None:
    # While the commit waits for its flush reply, a word of the committed turn joins its
    # final, and a word spoken after the commit opens the next turn once it is emitted.
    d = Driver(preflight=False).speak("first").steps(HOLD).seconds(END, 0.3)
    commit_t = d.t
    d.word("turn", start=commit_t - 0.5).word("second", start=commit_t + 0.1)
    d.flushed(settle=False).steps(SPEECH, m.FLUSH_SETTLE_STEPS)
    assert d.texts(m.Final) == ["first turn"]
    assert len(d.of(m.StartOfSpeech)) == 2
    assert d.texts(m.Interim)[-1] == "second"
    assert d.state is m.TurnState.SPEAKING


def test_word_arriving_after_its_turn_was_emitted_opens_the_next_turn() -> None:
    # After a false cut-off the user is still talking. A word that reaches us once the
    # turn is emitted must not be lost: it opens a new turn, which lets the user barge in
    # on the reply, even when the word started before the commit point.
    d = Driver(preflight=False).speak("done").steps(HOLD).seconds(END, 0.3).flushed()
    d.clear().word("actually", start=d.t - 0.5)
    assert len(d.of(m.StartOfSpeech)) == 1
    assert d.texts(m.Interim) == ["actually"]
    assert d.state is m.TurnState.SPEAKING


def test_turn_without_words_ends_without_a_final() -> None:
    # A turn opened on the score alone (a cough, noise) ends the user turn without
    # inventing a transcript or a preflight.
    d = _until_eager(Driver(start_threshold=0.05).steps(SPEECH))
    assert d.state is m.TurnState.EAGER
    d.flushed().steps(END)
    assert not d.of(m.Final) and not d.of(m.Preflight)
    assert len(d.of(m.EndOfSpeech)) == 1
    assert d.state is m.TurnState.IDLE


def test_manual_flush_overtaken_by_the_commit_gets_a_single_final() -> None:
    # commit_user_turn during EAGER: the eager reply lets the turn commit before the
    # manual flush is answered. That final already answers the manual flush; its reply
    # must not add an empty FINAL_TRANSCRIPT outside any turn (live check).
    d = _until_eager(Driver().speak("yes", "exactly")).request_flush()
    eager_id, manual_id = (a.flush_id for a in d.of(m.SendFlush))
    d.flushed(eager_id).steps(END)
    assert d.texts(m.Final) == ["yes exactly"]
    d.flushed(manual_id)
    assert d.texts(m.Final) == ["yes exactly"]
    assert d.state is m.TurnState.IDLE


def test_finalize_keeping_the_turn_hands_it_to_the_next_connection() -> None:
    # A reconnect mid-sentence must not end the user's turn: the words so far are
    # emitted as a final (the framework appends it to the turn) and the turn ends on the
    # next connection, with no second START_OF_SPEECH.
    d = Driver().speak("so", "what").finalize_keeping_turn()
    assert d.texts(m.Final) == ["so what"]
    assert not d.of(m.EndOfSpeech)
    assert d.state is m.TurnState.SPEAKING
    # the next connection: its audio clock restarts at zero
    d.on(signals.Ready(10, 1920, 24000, "test-model", "req-2"))
    d.t = 0.0
    d.steps(HOLD).seconds(END, PROFILE.min_silence + signals.STEP_DURATION).flushed()
    assert len(d.of(m.EndOfSpeech)) == 1
    assert len(d.of(m.StartOfSpeech)) == 1
    assert d.state is m.TurnState.IDLE


def test_turn_carried_across_a_reconnect_mid_pause_ends_without_waiting() -> None:
    # Live check: a reconnect while the user was silent restarted the turn in SPEAKING,
    # so it ended seconds late and END_OF_SPEECH named that late point as the speech end.
    # The pause must go on from the new connection's first audio.
    d = Driver().speak("yes").steps(HOLD, 3).finalize_keeping_turn()
    assert d.state is m.TurnState.PAUSED
    d.on(signals.Ready(10, 1920, 24000, "test-model", "req-2"))
    d.t = 0.0
    d.seconds(HOLD, PROFILE.max_silence + signals.STEP_DURATION).flushed()
    (eos,) = d.of(m.EndOfSpeech)
    assert eos.end_time == 0.0
    assert d.state is m.TurnState.IDLE


def test_one_flush_reply_answers_every_older_flush() -> None:
    # With an eager flush and a manual flush in flight, a single reply to the newer one
    # must still answer both: the manual one gets its final.
    d = _until_eager(Driver().speak("ok")).request_flush()
    eager_id, manual_id = (a.flush_id for a in d.of(m.SendFlush))
    assert eager_id < manual_id
    d.flushed(manual_id)
    assert d.texts(m.Final) == ["ok"]
    assert d.state is m.TurnState.IDLE


# ---------------------------------------------------------------------------
# signals and presets


def test_warmup_steps_are_dropped_and_do_not_shift_timestamps() -> None:
    # The server opens every stream with steps at total_duration_s == 0. Counting them
    # stamped every Gradium score 240 ms late on eot-bench.
    def step(total: float) -> dict[str, Any]:
        return {
            "type": "step",
            "step_idx": 0,
            "total_duration_s": total,
            "vad": [{"horizon_s": h, "inactivity_prob": 0.5} for h in signals.HORIZONS],
        }

    parsed = [signals.parse(step(t)) for t in (0.0, 0.0, 0.0, 0.08, 0.16)]
    assert parsed[:3] == [None, None, None]
    assert [s.audio_time for s in parsed[3:] if isinstance(s, signals.Step)] == [0.08, 0.16]


def test_every_preset_is_valid_and_overrides_are_validated() -> None:
    # Users pick presets by name and tweak single knobs; a bad combination must fail at
    # construction rather than as a turn that can never end. Learned presets load the
    # bundled weights; fallback presets must not, or the fallback would never run.
    for kind in ("learned", "fallback"):
        for eagerness in ("responsive", "balanced", "prudent"):
            p = preset(eagerness, scorer=kind)  # type: ignore[arg-type]
            assert p.weights == ("default" if kind == "learned" else None)
    assert preset("prudent", overrides={"max_silence": 6.0}).max_silence == 6.0
    with pytest.raises(ValueError):
        preset("balanced", overrides={"eager_threshold": 0.95, "commit_threshold": 0.9})
    with pytest.raises(ValueError):
        preset("balanced", overrides={"delay_in_frames": -1})
    with pytest.raises(ValueError):
        preset("balanced", overrides={"no_such_knob": 1})  # type: ignore[typeddict-unknown-key]


@pytest.mark.parametrize("min_silence", [None, 0.32])
def test_flush_waits_only_for_the_min_silence_the_user_sets(min_silence: float | None) -> None:
    # No preset waits between the start of a pause and its flush: the flush goes out on
    # the first step whose score allows it, so the latency is the scorer's own. A user
    # who wants a wait sets `min_silence`, under any preset and scorer, and the flush
    # then waits exactly that long.
    overrides: Any = {} if min_silence is None else {"min_silence": min_silence}
    expected = 0.0 if min_silence is None else min_silence
    for kind in ("learned", "fallback"):
        for eagerness in ("responsive", "balanced", "prudent"):
            assert preset(eagerness, overrides, scorer=kind).min_silence == expected  # type: ignore[arg-type]

    d = Driver(min_silence=expected).speak("a").steps(HOLD)
    paused_at = d.t
    while not d.of(m.SendFlush):
        d.steps(LIKELY)
    assert d.t - paused_at == pytest.approx(max(expected, signals.STEP_DURATION))


# ---------------------------------------------------------------------------
# stream helpers

SAMPLE_RATE = 24000
NO_RETRY = APIConnectOptions(max_retry=0, retry_interval=0.0, timeout=5)
ONE_RETRY = APIConnectOptions(max_retry=1, retry_interval=0.0, timeout=5)


@dataclass
class _Msg:
    type: aiohttp.WSMsgType
    data: Any = None
    extra: Any = None


class AwaitFlush:
    """Script marker: wait for the client's next flush and answer it with `flushed`."""


class Gate:
    """Script marker: hold the script until `release` is set. `reached` is set once the
    client has handled every frame before the gate."""

    def __init__(self) -> None:
        self.reached = asyncio.Event()
        self.release = asyncio.Event()


class Server:
    """Frame builders for the scripted Gradium server; `t` is the audio clock."""

    def __init__(self) -> None:
        self.t = 0.0

    @staticmethod
    def ready(model: str = "test-model") -> dict[str, Any]:
        return {
            "type": "ready",
            "request_id": "req-1",
            "model_ext": model,
            "sample_rate": SAMPLE_RATE,
            "frame_size": 1920,
            "delay_in_frames": 10,
        }

    def steps(self, score: float, n: int = 1) -> list[dict[str, Any]]:
        out = []
        for _ in range(n):
            self.t = round(self.t + signals.STEP_DURATION, 6)
            out.append(
                {
                    "type": "step",
                    "step_idx": round(self.t / signals.STEP_DURATION),
                    "total_duration_s": self.t,
                    "vad": [{"horizon_s": h, "inactivity_prob": score} for h in signals.HORIZONS],
                }
            )
        return out

    @staticmethod
    def word(text: str, start: float, stop: float) -> list[dict[str, Any]]:
        return [
            {"type": "text", "text": text, "start_s": start},
            {"type": "end_text", "stop_s": stop},
        ]


class FakeWebSocket:
    """Replays a script of server frames, reacting to the client's flush and EOS.

    Script items: a dict is sent as a TEXT frame, a str as a raw TEXT frame, `AwaitFlush`
    waits for a client flush and answers it, a `Gate` holds the script, and the int `close_code` closes the socket.
    Once the script is exhausted, every client flush is answered at once and the
    client's end_of_stream gets the server's end_of_stream and a normal close.
    """

    def __init__(self, script: Sequence[Any], *, close_code: int = 1000) -> None:
        self._script: deque[Any] = deque(script)
        self._out: deque[_Msg] = deque()
        self._client: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.close_code = close_code
        self.sent: list[dict[str, Any]] = []

    def sent_of(self, type_: str) -> list[dict[str, Any]]:
        return [msg for msg in self.sent if msg["type"] == type_]

    async def send_str(self, data: str) -> None:
        msg = json.loads(data)
        self.sent.append(msg)
        if msg["type"] in ("flush", "end_of_stream"):
            self._client.put_nowait(msg)

    async def receive(self) -> _Msg:
        while not self._out:
            if self._script:
                item = self._script.popleft()
                if isinstance(item, Gate):
                    item.reached.set()
                    await item.release.wait()
                elif isinstance(item, AwaitFlush):
                    flush = await self._client.get()
                    assert flush["type"] == "flush", flush
                    self._text({"type": "flushed", "flush_id": flush["flush_id"]})
                elif isinstance(item, int):
                    self._out.append(_Msg(aiohttp.WSMsgType.CLOSE, item))
                else:
                    self._text(item)
                continue
            client = await self._client.get()
            if client["type"] == "flush":
                self._text({"type": "flushed", "flush_id": client["flush_id"]})
            else:
                self._text({"type": "end_of_stream"})
                self._out.append(_Msg(aiohttp.WSMsgType.CLOSE, 1000))
        return self._out.popleft()

    def _text(self, frame: dict[str, Any] | str) -> None:
        data = frame if isinstance(frame, str) else json.dumps(frame)
        self._out.append(_Msg(aiohttp.WSMsgType.TEXT, data))

    async def ping(self) -> None:
        pass

    async def close(self) -> bool:
        return True

    def exception(self) -> BaseException | None:
        return None


class FakeSession:
    """Hands out one scripted socket per connection attempt."""

    def __init__(self, *sockets: FakeWebSocket) -> None:
        self._sockets = deque(sockets)
        self.connects: list[dict[str, Any]] = []
        self.urls: list[str] = []

    async def ws_connect(self, url: str, **kwargs: Any) -> FakeWebSocket:
        self.connects.append(kwargs)
        self.urls.append(url)
        return self._sockets.popleft()


def make_stream(
    *sockets: FakeWebSocket,
    conn_options: APIConnectOptions = NO_RETRY,
    pinned: bool = True,
    **kwargs: Any,
) -> tuple[Any, Any, FakeSession]:
    """A provider and stream on `sockets`; `pinned` sets every knob to PROFILE."""
    from livekit.plugins.gradium import STTv2

    session = FakeSession(*sockets)
    if pinned:
        kwargs["overrides"] = dataclasses.asdict(PROFILE)
    provider = STTv2(
        api_key="test-key",
        http_session=session,  # type: ignore[arg-type]
        **kwargs,
    )
    return provider, provider.stream(conn_options=conn_options), session


def audio_frame() -> rtc.AudioFrame:
    return rtc.AudioFrame.create(sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=1920)


async def collect(
    stream: Any, until: Callable[[SpeechEvent], bool] | None = None
) -> list[SpeechEvent]:
    """Events until `until` matches one (included) or the stream ends."""
    events: list[SpeechEvent] = []
    async for ev in stream:
        events.append(ev)
        if until is not None and until(ev):
            break
    return events


def of_type(events: list[SpeechEvent], type_: SpeechEventType) -> list[SpeechEvent]:
    return [ev for ev in events if ev.type == type_]


def texts(events: list[SpeechEvent], type_: SpeechEventType) -> list[str]:
    return [ev.alternatives[0].text for ev in of_type(events, type_)]


def is_type(type_: SpeechEventType) -> Callable[[SpeechEvent], bool]:
    return lambda ev: ev.type == type_


# ---------------------------------------------------------------------------
# stream


async def test_stream_flushes_once_and_preflight_matches_final() -> None:
    # On a likely end the stream sends exactly one flush, previews the turn with a
    # preflight that the final then matches (so the generation is adopted), and stamps
    # END_OF_SPEECH with the last word's end in the caller's clock.
    srv = Server()
    script = [
        srv.ready(),
        *srv.steps(SPEECH, 2),
        *srv.word("hello", 0.1, 0.4),
        *srv.word("there", 0.5, 0.83),
        *srv.steps(HOLD),
        *srv.steps(LIKELY, 2),
        AwaitFlush(),
        *srv.steps(LIKELY, m.FLUSH_SETTLE_STEPS),
        *srv.steps(END),
    ]
    ws = FakeWebSocket(script)
    _, stream, session = make_stream(ws)
    stream.start_time_offset = 7.0
    stream.push_frame(audio_frame())
    events = await collect(stream, until=is_type(SpeechEventType.END_OF_SPEECH))
    await stream.aclose()

    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.PREFLIGHT_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert texts(events, SpeechEventType.PREFLIGHT_TRANSCRIPT) == ["hello there"]
    assert texts(events, SpeechEventType.FINAL_TRANSCRIPT) == ["hello there"]
    offset = stream.start_time_offset
    assert offset > 6.0
    assert events[-1].alternatives[0].end_time == pytest.approx(offset + 0.83)
    assert len(ws.sent_of("flush")) == 1
    setup = ws.sent[0]
    assert setup["type"] == "setup"
    assert setup["json_config"] == {"delay_in_frames": 10, "language": "en"}
    assert session.connects[0]["headers"]["x-api-key"] == "test-key"
    assert "test-key" not in json.dumps(ws.sent)


@pytest.mark.parametrize(("close_code", "connects"), [(1011, 2), (1002, 1)])
async def test_unexpected_close_keeps_words_and_retries_only_transient_failures(
    close_code: int, connects: int
) -> None:
    # A dropped socket must not lose the words received mid-pause; a server failure is
    # retried, while a request the server rejects as malformed (1002) is not. The words
    # arrive as a final at once. A retried connection inherits the turn, while a
    # terminal failure ends it before the stream raises.
    srv = Server()
    first = FakeWebSocket(
        [
            srv.ready(),
            *srv.steps(SPEECH, 2),
            *srv.word("still", 0.0, 0.3),
            *srv.steps(HOLD, 3),
            close_code,
        ],
        close_code=close_code,
    )
    second = FakeWebSocket([Server.ready()])
    _, stream, session = make_stream(first, second, conn_options=ONE_RETRY)
    stream.push_frame(audio_frame())

    if connects == 1:
        events: list[SpeechEvent] = []
        with pytest.raises(APIStatusError):
            async for ev in stream:
                events.append(ev)
        assert events[-1].type == SpeechEventType.END_OF_SPEECH
    else:
        events = await collect(stream, until=is_type(SpeechEventType.FINAL_TRANSCRIPT))
        assert not of_type(events, SpeechEventType.END_OF_SPEECH)
        stream.end_input()
        events += await collect(stream)
        assert [ev.type for ev in events][-2:] == [
            SpeechEventType.FINAL_TRANSCRIPT,
            SpeechEventType.END_OF_SPEECH,
        ]
        assert len(of_type(events, SpeechEventType.START_OF_SPEECH)) == 1
    assert texts(events, SpeechEventType.FINAL_TRANSCRIPT)[0] == "still"
    assert len(session.connects) == connects


async def test_failed_retry_setup_ends_the_inherited_turn() -> None:
    # A turn handed to a retry that never connects has no later connection to end it.
    # The session must still get END_OF_SPEECH before the stream raises, or it would
    # wait on a user turn that can no longer end.
    srv = Server()
    ws = FakeWebSocket([srv.ready(), *srv.word("hello", 0.0, 0.3), 1011], close_code=1011)
    _, stream, session = make_stream(ws, conn_options=ONE_RETRY)
    async with stream:
        events: list[SpeechEvent] = []
        with pytest.raises(APIConnectionError):
            async for ev in stream:
                events.append(ev)
    assert len(session.connects) == 2
    assert texts(events, SpeechEventType.FINAL_TRANSCRIPT) == ["hello"]
    assert events[-1].type == SpeechEventType.END_OF_SPEECH


async def test_malformed_messages_are_skipped() -> None:
    # A message the stream cannot parse is logged and dropped; the session goes on.
    srv = Server()
    script = [
        srv.ready(),
        "not json",
        "[1, 2]",
        {"type": "step", "total_duration_s": 0.08},
        {"type": "text", "start_s": 0.0},
        *srv.steps(SPEECH, 2),
        *srv.word("fine", 0.1, 0.3),
    ]
    _, stream, session = make_stream(FakeWebSocket(script))
    stream.push_frame(audio_frame())
    events = await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
    stream.end_input()
    events += await collect(stream)
    assert texts(events, SpeechEventType.FINAL_TRANSCRIPT) == ["fine"]
    assert len(session.connects) == 1


async def test_update_options_reconnects_only_for_setup_options() -> None:
    # Thresholds change live on the running connection. A setup option needs a new
    # connection: the old one is drained first, so the words it held are not lost, and
    # the user's turn is not ended by the reconnect (live check: a reconnect mid-sentence
    # used to emit END_OF_SPEECH, a false cut-off caused by a settings change).
    srv = Server()
    first = FakeWebSocket([srv.ready(), *srv.steps(SPEECH, 2), *srv.word("hello", 0.0, 0.3)])
    second = FakeWebSocket([Server.ready(), *Server.word("bonjour", 0.0, 0.2)])
    provider, stream, session = make_stream(first, second)
    stream.push_frame(audio_frame())
    events = await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))

    provider.update_options(overrides={"commit_threshold": 0.95})
    assert stream.machine.profile.commit_threshold == 0.95
    provider.update_options(language="fr")
    events += await collect(stream, until=is_type(SpeechEventType.FINAL_TRANSCRIPT))
    assert not of_type(events, SpeechEventType.END_OF_SPEECH)
    stream.end_input()
    events += await collect(stream)

    finals = of_type(events, SpeechEventType.FINAL_TRANSCRIPT)
    assert [(ev.alternatives[0].text, ev.alternatives[0].language) for ev in finals] == [
        ("hello", "en"),
        ("bonjour", "fr"),
    ]
    assert [ev.type for ev in events].count(SpeechEventType.START_OF_SPEECH) == 1
    assert events[-1].type == SpeechEventType.END_OF_SPEECH
    assert len(first.sent_of("end_of_stream")) == 1
    assert len(session.connects) == 2
    assert second.sent[0]["json_config"]["language"] == "fr"
    assert stream.machine.profile.commit_threshold == 0.95


async def test_provider_update_validates_every_stream_before_applying() -> None:
    # A provider update is all or nothing. Streams can carry their own overrides, so an
    # update valid for the provider can be invalid for one stream; rejecting it must
    # leave the provider and every stream as they were, with no reconnect.
    first = FakeWebSocket([Server.ready()])
    second = FakeWebSocket([Server.ready()])
    provider, stream_with_override, session = make_stream(first, second, pinned=False, weights=None)
    other_stream = provider.stream(conn_options=NO_RETRY)

    async with stream_with_override, other_stream:
        stream_with_override.update_options(overrides={"min_silence": 1.0})
        provider_profile = provider.profile
        overridden_profile = stream_with_override.machine.profile

        with pytest.raises(ValueError, match="must exceed min_silence"):
            provider.update_options(language="fr", overrides={"max_silence": 0.8})

        assert provider.profile == provider_profile
        assert other_stream.machine.profile == provider_profile
        assert stream_with_override.machine.profile == overridden_profile
        for stream in (stream_with_override, other_stream):
            stream.end_input()
            await collect(stream)
        assert len(session.connects) == 2
        assert first.sent[0]["json_config"]["language"] == "en"
        assert second.sent[0]["json_config"]["language"] == "en"


async def test_end_input_ends_the_turn_without_an_empty_final() -> None:
    # end_input() queues a flush before closing the input. It is not a manual flush:
    # answering it emitted an empty FINAL_TRANSCRIPT outside any turn on every stream
    # end (live check). The open turn ends with its words, once.
    srv = Server()
    ws = FakeWebSocket([srv.ready(), *srv.steps(SPEECH, 2), *srv.word("bye", 0.0, 0.3)])
    _, stream, _ = make_stream(ws)
    stream.push_frame(audio_frame())
    events = await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
    stream.end_input()
    events += await collect(stream)
    assert [ev.type for ev in events] == [
        SpeechEventType.START_OF_SPEECH,
        SpeechEventType.INTERIM_TRANSCRIPT,
        SpeechEventType.FINAL_TRANSCRIPT,
        SpeechEventType.END_OF_SPEECH,
    ]
    assert not ws.sent_of("flush")


async def test_drain_collects_words_without_sending_a_new_flush() -> None:
    # After end_of_stream the server still returns steps and the last words. The words
    # belong in the final transcript, but the steps must not drive the turn: a likely
    # end of turn there would send a flush on a socket that is closing.
    srv = Server()

    class DrainSocket(FakeWebSocket):
        async def send_str(self, data: str) -> None:
            await super().send_str(data)
            if json.loads(data)["type"] == "end_of_stream":
                for msg in [*srv.steps(LIKELY, 8), *srv.word("there", 0.24, 0.32)]:
                    self._text(msg)

    ws = DrainSocket([srv.ready(), *srv.word("hello", 0.0, 0.16)])
    _, stream, _ = make_stream(ws)
    async with stream:
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        stream.end_input()
        events = await collect(stream)

    assert texts(events, SpeechEventType.FINAL_TRANSCRIPT) == ["hello there"]
    assert events[-1].type == SpeechEventType.END_OF_SPEECH
    assert not ws.sent_of("flush")


class _FailingDrainSocket(FakeWebSocket):
    """Answers the client's end_of_stream with a close and no end_of_stream, or, with
    `close_code=None`, not at all."""

    def __init__(self, script: Sequence[Any], *, close_code: int | None) -> None:
        super().__init__(script, close_code=close_code or 1000)
        self._answer = close_code

    async def send_str(self, data: str) -> None:
        msg = json.loads(data)
        if msg["type"] != "end_of_stream":
            await super().send_str(data)
            return
        self.sent.append(msg)
        if self._answer is not None:
            self._out.append(_Msg(aiohttp.WSMsgType.CLOSE, self._answer))


@pytest.mark.parametrize(
    ("close_code", "error"),
    [(1000, None), (1011, "closed while draining"), (None, "did not end the session in time")],
)
async def test_draining_that_loses_words_is_an_error(
    close_code: int | None, error: str | None
) -> None:
    # A server failure after the client's end_of_stream, a close or no answer at all,
    # loses the words the model still held. The session must hear about it as an error,
    # as for a failure mid-stream, instead of a normal end with a truncated transcript.
    # The words received before still reach the final, and the turn still ends.
    srv = Server()
    ws = _FailingDrainSocket(
        [srv.ready(), *srv.steps(SPEECH, 2), *srv.word("hello", 0.0, 0.3)], close_code=close_code
    )
    _, stream, _ = make_stream(ws)
    stream.push_frame(audio_frame())
    events = await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
    stream.end_input()
    if error is not None:
        with pytest.raises((APIConnectionError, APIStatusError), match=error):
            async for ev in stream:
                events.append(ev)
    else:
        events += await collect(stream)
    assert texts(events, SpeechEventType.FINAL_TRANSCRIPT) == ["hello"]
    assert events[-1].type == SpeechEventType.END_OF_SPEECH


@pytest.mark.parametrize("language", ["en", "ja-JP", "any", "not-a-language"])
async def test_language_reaches_the_server_as_given(language: str) -> None:
    # The server owns the list of languages: the hint is sent untouched, so a new server
    # language needs no plugin release and a wrong one gets the server's own error.
    srv = Server()
    ws = FakeWebSocket([srv.ready(), *srv.steps(SPEECH, 2), *srv.word("ok", 0.0, 0.2)])
    _, stream, _ = make_stream(ws, language=language)
    stream.push_frame(audio_frame())
    await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
    await stream.aclose()
    assert ws.sent[0]["json_config"]["language"] == language


async def test_api_host_selects_the_websocket_url(monkeypatch: pytest.MonkeyPatch) -> None:
    # Users choose the API host only; scheme and path belong to the plugin. A full URL
    # (the old `model_endpoint` form) must fail at construction, not at connect time.
    from livekit.plugins.gradium import STTv2

    monkeypatch.setenv("GRADIUM_API", "env.example.test")
    for kwargs, host in (
        ({}, "env.example.test"),
        ({"gradium_api": "eu.example.test"}, "eu.example.test"),
    ):
        ws = FakeWebSocket([Server().ready()])
        _, stream, session = make_stream(ws, **kwargs)
        stream.push_frame(audio_frame())
        stream.end_input()
        await collect(stream)
        await stream.aclose()
        assert session.urls == [f"wss://{host}/api/speech/asr"]
    with pytest.raises(ValueError):
        STTv2(api_key="test-key", gradium_api="wss://api.gradium.ai/api/speech/asr")


async def test_stream_scores_the_audio_it_sends_with_the_acoustic_model() -> None:
    # With the acoustic extra, the stream must run the trigger on exactly the audio it
    # sends, on the connection's audio clock, and hand the machine a score stamped with
    # the time the silence fired: the training tables assume that clock.
    import numpy as np

    from livekit.plugins.gradium.stt_v2 import acoustic
    from livekit.plugins.gradium.stt_v2.scorer import load_weights

    if not acoustic.runtime_available():
        pytest.skip("the acoustic extra is not installed")

    ws = FakeWebSocket([Server.ready(load_weights("default").model), *Server.word("ok", 0.0, 0.2)])
    _, stream, _ = make_stream(ws, pinned=False)
    reported: list[tuple[float | None, float]] = []
    stream.machine.on_acoustic = lambda score, t: reported.append((score, t))  # type: ignore[method-assign]
    async with stream:
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        tone = (8000 * np.sin(2 * np.pi * 220 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)).astype(
            np.int16
        )
        pcm = np.concatenate((tone, np.zeros(1920 * 8 - len(tone) % 1920, np.int16)))
        for i in range(0, len(pcm), 1920):
            frame = rtc.AudioFrame(pcm[i : i + 1920].tobytes(), SAMPLE_RATE, 1, 1920)
            stream.push_frame(frame)
        # the clock is virtual but inference runs on a real thread: wait for the task
        while len(ws.sent_of("audio")) < len(pcm) // 1920:
            await asyncio.sleep(0.01)
        await asyncio.gather(*stream._acoustic_tasks)
    assert len(reported) == 1
    score, t = reported[0]
    assert t == pytest.approx(1.2)
    assert score is not None and 0.0 <= score <= 1.0


@pytest.mark.parametrize("model_matches", [True, False])
async def test_anticipate_runs_its_anticipator_only_on_the_model_it_was_trained_for(
    model_matches: bool,
) -> None:
    # The anticipator reads Gradium's probabilities: on another server model it must not
    # run (the stream behaves as `responsive`). When it runs, it must get the level of
    # every frame sent, stamped on the connection's audio clock, including the audio
    # sent before `ready` installed it.
    from livekit.plugins.gradium.stt_v2.scorer import load_weights

    model = load_weights("default").model if model_matches else "other-model"
    gate = Gate()
    ws = FakeWebSocket([gate, Server.ready(model), *Server.word("ok", 0.0, 0.2)])
    _, stream, _ = make_stream(ws, pinned=False, eagerness="anticipate")
    energy: list[float] = []
    stream.machine.on_energy = lambda e: energy.append(e.time)  # type: ignore[method-assign]
    async with stream:
        for _ in range(3):
            stream.push_frame(audio_frame())
        while len(ws.sent_of("audio")) < 3:
            await asyncio.sleep(0.01)
        gate.release.set()
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        stream.push_frame(audio_frame())
        while len(ws.sent_of("audio")) < 4:
            await asyncio.sleep(0.01)
        assert (stream.machine.predictor.anticipator is not None) == model_matches
    assert energy == pytest.approx([0.08, 0.16, 0.24, 0.32])


@pytest.mark.parametrize(
    ("model_matches", "delay_matches"), [(True, True), (False, True), (True, False)]
)
async def test_thresholds_follow_the_scorer_that_loaded(
    model_matches: bool, delay_matches: bool
) -> None:
    # The learned and fallback scores live on different scales. When the server model
    # or delay differs from the training configuration, the stream falls back to
    # min(p2, p3) and must also switch to the thresholds calibrated for it; otherwise the
    # preset's false cut-off budget no longer holds.
    from livekit.plugins.gradium.stt_v2.scorer import LearnedScorer, load_weights

    weights = load_weights("default")
    model = weights.model if model_matches else "another-model"
    srv = Server()
    ready = srv.ready(model)
    ready["delay_in_frames"] = weights.delay_in_frames if delay_matches else 16
    ws = FakeWebSocket([ready, *srv.steps(SPEECH, 2), *srv.word("ok", 0.0, 0.2)])
    _, stream, _ = make_stream(ws, pinned=False, eagerness="prudent")
    stream.push_frame(audio_frame())
    await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
    learned = model_matches and delay_matches
    scorer = stream.machine.scorer
    assert isinstance(scorer, LearnedScorer) is learned

    def expected(eagerness: Any) -> TurnProfile:
        # a learned scorer's presets are those of the trees that score (format 1, or the
        # acoustic ones when the acoustic model runs)
        if isinstance(scorer, LearnedScorer):
            return scorer.presets.profile(eagerness, {}, weights="default")
        return preset(eagerness, scorer="fallback")

    assert stream.machine.profile == expected("prudent")
    # a turn knob update keeps the thresholds of the scorer in use
    stream.update_options(eagerness="responsive")
    assert stream.machine.profile == expected("responsive")
    await stream.aclose()


async def test_stream_runs_the_presets_of_its_weights_file(tmp_path: Any) -> None:
    # Pinning a weights file pins the behaviour: the stream takes its thresholds from
    # the file whose trees produce the score, not from the plugin release.
    from livekit.plugins.gradium.stt_v2.scorer import WEIGHTS_DIR, load_weights

    data = json.loads((WEIGHTS_DIR / "default.json").read_text())
    data["presets"]["balanced"]["commit_threshold"] = 0.97
    if "acoustic" in data:  # the presets of the acoustic trees, when the model runs
        data["acoustic"]["presets"]["balanced"]["commit_threshold"] = 0.97
    path = tmp_path / "pinned.json"
    path.write_text(json.dumps(data))
    ws = FakeWebSocket([Server.ready(load_weights("default").model), *Server.word("ok", 0.0, 0.2)])
    provider, stream, _ = make_stream(ws, pinned=False, weights=path)
    assert provider.profile.commit_threshold == 0.97
    async with stream:
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        assert stream.machine.profile.commit_threshold == 0.97


# loading the weights runs in a thread: on virtual time the clock would jump past the
# scripted server's liveness timeout while the script is held
@pytest.mark.real_time
async def test_weights_update_mid_turn_takes_effect_when_the_turn_ends() -> None:
    # The scorer in use holds the turn's context: its feature history, and whether a
    # flush was sent. A new scorer swapped in mid-turn scores the rest of the turn
    # without it (after a flush, with the forest for unflushed steps), so the update
    # must wait for the turn to end.
    from livekit.plugins.gradium.stt_v2.scorer import FallbackScorer, LearnedScorer, load_weights

    srv = Server()
    hold = Gate()
    script = [
        srv.ready(load_weights("default").model),
        *srv.steps(SPEECH, 2),
        *srv.word("hello", 0.1, 0.4),
        hold,
        *srv.steps(HOLD),
        *srv.steps(LIKELY, 2),
        AwaitFlush(),
        *srv.steps(END, m.FLUSH_SETTLE_STEPS),
    ]
    _, stream, _ = make_stream(FakeWebSocket(script))  # PROFILE pins the fallback
    async with stream:
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        stream.update_options(weights="default")
        await stream._scorer_task
        assert isinstance(stream.machine.scorer, FallbackScorer)
        hold.release.set()
        await collect(stream, until=is_type(SpeechEventType.END_OF_SPEECH))
        assert isinstance(stream.machine.scorer, LearnedScorer)


def test_overrides_must_hold_for_every_scorer_the_weights_can_run() -> None:
    # Whether the acoustic model runs depends on what is installed, and its trees have
    # their own presets. Overrides that break those presets must be rejected when the
    # stream is configured, on every machine, not when the server's `ready` loads the
    # acoustic scorer: the stream would fail there and retry forever.
    from livekit.plugins.gradium import STTv2

    with pytest.raises(ValueError, match="resume_threshold must be below"):
        # below the Gradium-only `balanced` pause threshold (0.25), above the acoustic
        # one (0.15)
        STTv2(api_key="test-key", overrides={"resume_threshold": 0.2})


async def test_update_that_changes_the_scorer_is_checked_against_the_new_one() -> None:
    # Switching to the fallback with an override that only the fallback's presets accept
    # must apply: validating it against the scorer being replaced rejected a valid update
    # after it had already been half applied.
    from livekit.plugins.gradium.stt_v2.scorer import FallbackScorer, LearnedScorer, load_weights

    gate = Gate()  # no turn open: the new scorer is installed at once
    ws = FakeWebSocket([Server.ready(load_weights("default").model), gate])
    _, stream, _ = make_stream(ws, pinned=False)
    async with stream:
        await gate.reached.wait()
        assert isinstance(stream.machine.scorer, LearnedScorer)
        # above every learned `balanced` pause threshold, below the fallback's (0.3)
        stream.update_options(weights=None, overrides={"resume_threshold": 0.28})
        await stream._scorer_task
        assert isinstance(stream.machine.scorer, FallbackScorer)
        assert stream.machine.profile.resume_threshold == 0.28


# the reload reads the file in a thread: on virtual time the clock would jump past the
# scripted server's liveness timeout meanwhile
@pytest.mark.real_time
async def test_rewritten_weights_file_is_reloaded_by_an_update(tmp_path: Any) -> None:
    # A weights file rewritten at the same path is a new detector version. An update
    # must load it into running streams, trees and presets together, as new streams
    # do; keying the loaded scorer on the path alone kept the old one.
    import os

    from livekit.plugins.gradium.stt_v2.scorer import WEIGHTS_DIR, load_weights

    def write(commit: float) -> None:
        data = json.loads((WEIGHTS_DIR / "default.json").read_text())
        for presets in (data["presets"], data.get("acoustic", {}).get("presets", {})):
            if presets:
                presets["balanced"]["commit_threshold"] = commit
        path.write_text(json.dumps(data))

    path = tmp_path / "tuned.json"
    write(0.97)
    gate = Gate()  # no turn open: the new scorer is installed at once
    ws = FakeWebSocket([Server.ready(load_weights("default").model), gate])
    _, stream, _ = make_stream(ws, pinned=False, weights=path)
    async with stream:
        await gate.reached.wait()
        assert stream.machine.profile.commit_threshold == 0.97
        write(0.98)
        mtime = path.stat().st_mtime_ns + 1_000_000  # filesystems with coarse mtimes
        os.utime(path, ns=(mtime, mtime))
        stream.update_options(weights=path)
        await stream._scorer_task
        assert stream.machine.profile.commit_threshold == 0.98


async def test_stream_scores_with_the_weight_set_of_its_language(tmp_path: Any) -> None:
    # With a per-language weights file, the connection's language picks the weight set
    # and its presets; a language the file has no set for runs the fallback scorer with
    # the fallback's thresholds. Switching language reconnects and re-selects both.
    from livekit.plugins.gradium.stt_v2.scorer import (
        WEIGHTS_DIR,
        FallbackScorer,
        LearnedScorer,
        load_weights,
    )

    single = json.loads((WEIGHTS_DIR / "default.json").read_text())
    single.pop("format")
    single["presets"]["balanced"]["commit_threshold"] = 0.97
    path = tmp_path / "per-language.json"
    path.write_text(json.dumps({"format": 2, "languages": {"fr": single}}))
    model = load_weights("default").model
    first = FakeWebSocket([Server.ready(model), *Server.word("hello", 0.0, 0.2)])
    second = FakeWebSocket([Server.ready(model), *Server.word("bonjour", 0.0, 0.2)])
    provider, stream, _ = make_stream(first, second, pinned=False, weights=path, language="en")
    fallback = preset("balanced", {"weights": path}, scorer="fallback")
    assert provider.profile == fallback

    async with stream:
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        assert isinstance(stream.machine.scorer, FallbackScorer)
        assert stream.machine.profile == fallback
        stream.update_options(language="fr")
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        assert isinstance(stream.machine.scorer, LearnedScorer)
        assert stream.machine.profile.commit_threshold == 0.97


@pytest.mark.parametrize(("tuned_for", "warns"), [(None, False), ("other", True)])
async def test_threshold_overrides_tuned_for_another_scorer_are_reported(
    tuned_for: str | None, warns: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # A threshold override is a score of the scorer it was tuned against. When the user
    # says which one, and another scorer runs (new weights, the acoustic trees, or the
    # fallback), the stream must say the override no longer means the same instead of
    # applying it silently.
    from livekit.plugins.gradium.stt_v2.scorer import load_weights
    from livekit.plugins.gradium.stt_v2.stt import _load_scorer

    weights = load_weights("default")
    if tuned_for is None:  # the scorer this environment runs: with or without acoustics
        tuned_for = _load_scorer("default", "en", weights.model, weights.delay_in_frames)[0].name
    ws = FakeWebSocket([Server.ready(weights.model), *Server.word("ok", 0.0, 0.2)])
    _, stream, _ = make_stream(
        ws,
        pinned=False,
        overrides={"commit_threshold": 0.9, "max_silence": 4.0},
        overrides_tuned_for=tuned_for,
    )
    with caplog.at_level(logging.WARNING, logger="livekit.plugins.gradium"):
        async with stream:
            await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
    reported = [r.getMessage() for r in caplog.records if "tuned for" in r.getMessage()]
    assert len(reported) == (1 if warns else 0)
    if warns:
        # only the score knob: a duration means the same under any scorer
        assert "commit_threshold" in reported[0] and "max_silence" not in reported[0]


async def test_scorer_is_reselected_when_server_delay_changes_on_reconnect() -> None:
    # The scorer is chosen per connection, from what that connection's `ready` reports.
    # A reconnect that lands on another delay must drop the learned scorer: its
    # word-timing features would no longer mean what they meant in training.
    from livekit.plugins.gradium.stt_v2.scorer import (
        FallbackScorer,
        LearnedScorer,
        load_weights,
    )

    model = load_weights("default").model
    first = FakeWebSocket([Server.ready(model), *Server.word("hello", 0.0, 0.2)])
    ready = Server.ready(model)
    ready["delay_in_frames"] = 16
    second = FakeWebSocket([ready, *Server.word("bonjour", 0.0, 0.2)])
    _, stream, _ = make_stream(first, second, pinned=False)

    async with stream:
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        assert isinstance(stream.machine.scorer, LearnedScorer)
        stream.update_options(language="fr")
        await collect(stream, until=is_type(SpeechEventType.INTERIM_TRANSCRIPT))
        assert isinstance(stream.machine.scorer, FallbackScorer)
