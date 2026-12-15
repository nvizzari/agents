import pytest

from livekit import rtc
from livekit.plugins.gradium import UserFocus
from livekit.plugins.gradium.user_focus import CALIBRATION_MS, HOLD_MS, _LevelGate

pytestmark = pytest.mark.unit

FRAME_MS = 20
CALLER = 3000.0  # RMS of the caller's speech, close to the mic
NEARBY = CALLER / 10 ** (15 / 20)  # another voice, 15 dB quieter


def feed(focus: _LevelGate, rms: float, ms: int, agent_speaking: bool = False) -> list[bool]:
    """Feeds `ms` of speech at `rms`; returns which frames passed."""
    return [
        focus.passes(rms, speech=True, agent_speaking=agent_speaking) for _ in range(ms // FRAME_MS)
    ]


def mix(focus: _LevelGate, ms: int) -> None:
    """A conversation: the caller and a nearby voice taking turns, every half second."""
    for i in range(ms // 500):
        feed(focus, CALLER if i % 2 == 0 else NEARBY, 500)


def test_nothing_is_gated_before_anything_is_known():
    # In a quiet room with no reference yet, gating would only risk cutting the caller's
    # first words.
    focus = _LevelGate(margin_db=12, frame_ms=FRAME_MS)
    assert all(feed(focus, NEARBY, CALIBRATION_MS - FRAME_MS))


def test_voices_heard_during_the_greeting_are_gated_before_the_caller_speaks():
    # The caller listens to the greeting, so a voice heard meanwhile is someone else: it
    # must not leak into the caller's first turn, which the caller still opens.
    focus = _LevelGate(margin_db=12, frame_ms=FRAME_MS)
    feed(focus, NEARBY, 3000, agent_speaking=True)
    feed(focus, 0.0, HOLD_MS + FRAME_MS)
    assert not any(feed(focus, NEARBY, 1000))
    assert all(feed(focus, CALLER, 500))


def test_nearby_voice_is_gated_and_the_caller_is_not():
    # The point of the feature: once the caller has spoken, a voice 15 dB below them never
    # reaches STT, while the caller at their usual level always does.
    focus = _LevelGate(margin_db=12, frame_ms=FRAME_MS)
    mix(focus, 4000)
    feed(focus, 0.0, HOLD_MS + FRAME_MS)  # silence closes the gate's hold
    assert not any(feed(focus, NEARBY, 1000))
    assert all(feed(focus, CALLER, 1000))


def test_calibrates_while_someone_talks_non_stop():
    # A voice nearby that never pauses keeps any turn from ending, so the caller's level
    # must be learned from the audio itself, not from completed turns.
    focus = _LevelGate(margin_db=12, frame_ms=FRAME_MS)
    for _ in range(6):
        feed(focus, NEARBY, 300)
        feed(focus, CALLER + NEARBY, 400)  # the caller speaking over the other voice
    assert focus.level_db is not None
    feed(focus, 0.0, HOLD_MS + FRAME_MS)
    assert not any(feed(focus, NEARBY, 500))


def test_quiet_word_endings_right_after_the_caller_survive():
    # Word endings are quieter than their start; the hold keeps them, or STT would hear
    # truncated words.
    focus = _LevelGate(margin_db=12, frame_ms=FRAME_MS)
    mix(focus, 4000)
    feed(focus, CALLER, 200)
    assert all(feed(focus, NEARBY, HOLD_MS - FRAME_MS))


def test_background_does_not_take_over_while_the_caller_listens():
    # The caller stays quiet while the agent talks: the nearby voice heard meanwhile must
    # not become the caller's level, or that voice gets to interrupt the agent.
    focus = _LevelGate(margin_db=12, frame_ms=FRAME_MS)
    mix(focus, 4000)
    feed(focus, NEARBY, 30_000, agent_speaking=True)
    feed(focus, 0.0, HOLD_MS + FRAME_MS)
    assert not any(feed(focus, NEARBY, 500))


def test_background_alone_drifts_the_level_only_slowly():
    # Pauses where only the nearby voice talks (the caller thinking, the agent silent) must
    # not open the gate to it within a normal pause.
    focus = _LevelGate(margin_db=12, frame_ms=FRAME_MS)
    mix(focus, 4000)
    feed(focus, NEARBY, 20_000)
    feed(focus, 0.0, HOLD_MS + FRAME_MS)
    assert not any(feed(focus, NEARBY, 500))


def test_focus_toggle_keeps_stereo_timing_and_resets_calibration():
    focus = UserFocus()

    def frame(level: int) -> rtc.AudioFrame:
        return rtc.AudioFrame(level.to_bytes(2, "little") * 1920, 48000, 2, 960)

    loud, quiet = frame(3000), frame(500)
    assert focus._process(quiet) is quiet
    focus.enabled = True
    for _ in range(100):
        focus._process(loud)
    for _ in range(20):
        gated = focus._process(quiet)
    assert gated.duration == quiet.duration and gated.num_channels == 2
    assert not any(gated.data) and all(quiet.data)
    focus.enabled = False
    assert focus._process(quiet) is quiet
    focus.enabled = True
    assert focus._process(quiet) is quiet
