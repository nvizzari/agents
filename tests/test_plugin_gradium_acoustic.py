"""Tests for the acoustic end-of-turn model of Gradium `STTv2` (`gradium.stt_v2.acoustic`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from livekit.plugins.gradium.stt_v2 import acoustic, stt
from livekit.plugins.gradium.stt_v2.scorer import LearnedScorer, load_weights
from livekit.plugins.gradium.stt_v2.signals import Step, Word

pytestmark = pytest.mark.unit

# Written by `tools/eot/train.py export` with the bundled weights; see `write_fixture`.
FIXTURE = Path(__file__).parent / "gradium_scorer_steps.json"
RATE = acoustic.SAMPLE_RATE


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (8000 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * RATE), dtype=np.int16)


def _events(pcm: np.ndarray) -> list[acoustic.Silence | acoustic.SilenceEnded]:
    """Push `pcm` as the plugin sends it, one 80 ms frame at a time."""
    tail = acoustic.AudioTail()
    out: list[acoustic.Silence | acoustic.SilenceEnded] = []
    for i in range(0, len(pcm), 1920):
        out += tail.push(pcm[i : i + 1920].tobytes())
    return out


def _replay(scorer: LearnedScorer, events: list[list[object]]) -> list[float]:
    """Feed fixture events (`step`, `word`, `flush`, `acoustic`); return the step scores."""
    scores, audio_time = [], 0.0
    for kind, *args in events:
        if kind == "step":
            audio_time = float(args[0])  # type: ignore[arg-type]
            probs = tuple(float(x) for x in args[1:])  # type: ignore[arg-type]
            scores.append(scorer.on_step(Step(audio_time, probs)))  # type: ignore[arg-type]
        elif kind == "word":
            scorer.on_word(Word(text=str(args[0]), start_time=float(args[1])), audio_time)  # type: ignore[arg-type]
        elif kind == "flush":
            scorer.on_flush()
        else:
            score = None if args[1] is None else float(args[1])  # type: ignore[arg-type]
            scorer.on_acoustic(score, float(args[0]))  # type: ignore[arg-type]
    return scores


def test_trigger_fires_once_per_silence_at_the_step_after_0_2_s() -> None:
    # The head and the trees were trained on the audio this trigger chose: once per
    # silence, at the first 80 ms step boundary after 0.2 s of silence, with the 8 s of
    # audio ending there, and the score dropped at the first sound. Any drift between this
    # and training changes every acoustic feature.
    pcm = np.concatenate((_tone(1.0), _silence(1.0), _tone(0.5), _silence(1.0)))
    events = _events(pcm)
    assert [(type(e).__name__, round(e.time, 3)) for e in events] == [
        ("Silence", 1.2),
        ("SilenceEnded", 2.01),
        ("Silence", 2.72),
    ]
    first = events[0]
    assert isinstance(first, acoustic.Silence)
    end = int(round(first.time * RATE))
    assert np.array_equal(first.audio[-end:], pcm[:end])
    assert not first.audio[:-end].any()  # zero-padded before the connection's audio


def test_trigger_windows_do_not_depend_on_how_the_audio_is_chunked() -> None:
    # The scores were trained on windows taken from 80 ms frames. A caller pushing larger
    # chunks must get the same events and the same audio in each window; writing a whole
    # chunk before evaluating the triggers inside it overwrote the oldest audio.
    pcm = np.concatenate([_tone(2.0), _silence(0.6), _tone(9.0), _silence(10.0)])
    framed = _events(pcm)
    chunked = acoustic.AudioTail().push(pcm.tobytes())
    fired = [e for e in framed if isinstance(e, acoustic.Silence)]
    assert len(fired) == 2
    assert [(type(e), e.time) for e in chunked] == [(type(e), e.time) for e in framed]
    for a, b in zip(chunked, framed, strict=True):
        if isinstance(a, acoustic.Silence):
            assert isinstance(b, acoustic.Silence)
            np.testing.assert_array_equal(a.audio, b.audio)


def test_steady_noise_never_fires() -> None:
    # In steady noise no frame is 35 dB below the loudest: the acoustic model must stay
    # silent, so the scorer runs its format 1 trees exactly as without the model.
    rng = np.random.default_rng(0)
    pcm = np.concatenate((_tone(1.0), _silence(1.0))) + rng.normal(0, 300, 2 * RATE)
    assert _events(pcm.astype(np.int16)) == []


def test_without_an_acoustic_score_the_acoustic_scorer_is_todays() -> None:
    # Until the trigger fires, and for good when it never does (steady noise), the
    # acoustic scorer must give exactly the scores of the format 1 trees.
    fixture = json.loads(FIXTURE.read_text())
    weights = load_weights("default")
    for turn in fixture["turns"]:
        assert _replay(LearnedScorer(weights, acoustic=True), turn["events"]) == _replay(
            LearnedScorer(weights), turn["events"]
        )


def test_acoustic_scorer_matches_trained_model() -> None:
    # The pure-Python trees must give the scores the trained models give on recorded
    # streams with their acoustic events, or the benchmark numbers do not describe what
    # ships.
    fixture = json.loads(FIXTURE.read_text())
    weights = load_weights("default")
    n_acoustic = 0
    for turn in fixture["acoustic_turns"]:
        got = _replay(LearnedScorer(weights, acoustic=True), turn["events"])
        assert got == pytest.approx(turn["expected"], abs=1e-9), turn["id"]
        n_acoustic += sum(1 for e in turn["events"] if e[0] == "acoustic" and e[2] is not None)
    assert n_acoustic > 0, "the fixture must exercise the acoustic trees"


def test_encoder_gives_the_embeddings_the_head_was_trained_on() -> None:
    # The head is trained on embeddings from this front end and encoder file. Another
    # onnxruntime or numpy must still give them, or live scores are not training scores.
    pytest.importorskip("onnxruntime")
    fixture = json.loads(FIXTURE.read_text())["encoder"]
    assert acoustic.file_sha256(acoustic.ENCODER_FILE) == fixture["sha256"]
    # `tools/eot/train.py encoder_probe()`
    rng = np.random.default_rng(0)
    x = rng.standard_normal(8 * RATE) * 3000.0
    x[: 6 * RATE] *= np.repeat(rng.uniform(0, 1, 60), RATE // 10)
    x[6 * RATE :] *= 0.01
    got = acoustic.load_encoder().embed(x.astype(np.int16))
    assert got == pytest.approx(np.asarray(fixture["embedding"]), abs=1e-4)


def test_without_onnxruntime_the_stream_scores_as_today(monkeypatch: pytest.MonkeyPatch) -> None:
    # The acoustic model is an optional extra: without it the stream must run the format
    # 1 trees with their presets, exactly as before the model existed.
    monkeypatch.setattr(acoustic, "runtime_available", lambda: False)
    monkeypatch.setattr(acoustic, "_encoder", None)
    monkeypatch.setattr(acoustic, "_failure", None)
    weights = load_weights("default")
    assert weights.acoustic is not None
    scorer, model = stt._load_scorer("default", "en", weights.model, weights.delay_in_frames)
    assert model is None
    assert isinstance(scorer, LearnedScorer)
    assert scorer.acoustic is None
    assert scorer.name == weights.name
    assert scorer.presets is weights.presets
