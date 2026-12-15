"""Level-based voice focus for LiveKit audio input."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from livekit import rtc
from livekit.agents import AgentSession
from livekit.agents.voice import io

CALIBRATION_MS = 1500  # speech heard before gating starts
HOLD_MS = 300  # gate stays open this long after audio at the caller's level: keeps word endings
WINDOW_MS = 3000  # speech the level is computed over
FALL_DB_PER_S = (
    0.1  # how fast the level may drop, per second of speech (20 s of others alone: -2 dB)
)
_PERCENTILE = 0.9  # the caller's level: the loud parts of recent speech
_UPDATE_MS = 500  # how often the level is recomputed
OTHERS_MARGIN_DB = 6.0  # before calibration: pass only audio this much louder than voices heard while the agent spoke


def to_db(rms: float) -> float:
    return 20 * math.log10(max(rms, 1.0))


@dataclass
class _LevelGate:
    margin_db: float = 12.0  # gate audio this far below the caller's level
    frame_ms: int = 20
    level_db: float | None = None  # the caller's speaking level, once calibrated
    _recent: deque[float] = field(
        default_factory=deque
    )  # levels of recent speech frames (raw audio)
    _speech_ms: int = 0
    _since_update_ms: int = 0
    _hold_ms: int = 0
    _others: deque[float] = field(
        default_factory=deque
    )  # levels of speech heard while the agent spoke

    def __post_init__(self) -> None:
        self._recent = deque(maxlen=WINDOW_MS // self.frame_ms)
        self._others = deque(maxlen=WINDOW_MS // self.frame_ms)

    def passes(self, rms: float, speech: bool, agent_speaking: bool = False) -> bool:
        """Whether a frame reaches speech detection and STT (else it is replaced by silence).
        `speech`: the frame is loud enough to be speech at all (raw, before gating)."""
        db = to_db(rms)
        if speech and agent_speaking:
            self._others.append(db)
        elif speech:
            self._learn(db)
        if self.level_db is None:
            if not self._others:
                return True  # nothing to go on yet (a quiet room): let everything through
            ordered = sorted(self._others)
            threshold = ordered[int(_PERCENTILE * (len(ordered) - 1))] + OTHERS_MARGIN_DB
        else:
            threshold = self.level_db - self.margin_db
        if db >= threshold:
            self._hold_ms = HOLD_MS
            return True
        if self._hold_ms > 0:
            self._hold_ms -= self.frame_ms
            return True
        return False

    def _learn(self, db: float) -> None:
        self._recent.append(db)
        self._speech_ms += self.frame_ms
        self._since_update_ms += self.frame_ms
        if self._since_update_ms < _UPDATE_MS or self._speech_ms < CALIBRATION_MS:
            return
        self._since_update_ms = 0
        ordered = sorted(self._recent)
        loud = ordered[int(_PERCENTILE * (len(ordered) - 1))]
        if self.level_db is None or loud > self.level_db:
            self.level_db = loud  # the caller got louder (or this is calibration): follow at once
        else:  # quieter recent speech: maybe the caller lowered their voice, maybe only others talk
            self.level_db = max(loud, self.level_db - FALL_DB_PER_S * _UPDATE_MS / 1000)


class UserFocus(rtc.FrameProcessor[rtc.AudioFrame]):
    """Suppress quieter voices. Create one instance per caller and attach it to the session."""

    def __init__(
        self, *, enabled: bool = False, margin_db: float = 12.0, speech_rms: float = 300.0
    ) -> None:
        self._session: AgentSession | None = None
        self._enabled = enabled
        self._margin = margin_db
        self._speech_rms = speech_rms
        self._gate = _LevelGate(margin_db=margin_db, frame_ms=10)

    def attach(self, session: AgentSession) -> None:
        self._session = session

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        if value != self._enabled:
            self._gate = _LevelGate(margin_db=self._margin, frame_ms=10)
        self._enabled = value

    def _close(self) -> None:
        self._session = None
        self.enabled = False

    def wrap(self, source: io.AudioInput) -> io.AudioInput:
        """Apply focus after an existing room processor such as Krisp."""
        return _FocusedInput(source, self)

    def _process(self, frame: rtc.AudioFrame) -> rtc.AudioFrame:
        if not self.enabled:
            return frame
        samples = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
        step = max(1, frame.sample_rate // 100)
        out = None
        speaking = self._session is not None and self._session.agent_state == "speaking"
        for start in range(0, len(samples), step):
            piece = samples[start : start + step]
            rms = float(np.sqrt(np.mean(piece.astype(np.float64) ** 2)))
            if not self._gate.passes(rms, speech=rms > self._speech_rms, agent_speaking=speaking):
                if out is None:
                    out = samples.copy()
                out[start : start + step] = 0
        if out is None:
            return frame
        return rtc.AudioFrame(
            out.tobytes(), frame.sample_rate, frame.num_channels, frame.samples_per_channel
        )


class _FocusedInput(io.AudioInput):
    def __init__(self, source: io.AudioInput, focus: UserFocus) -> None:
        super().__init__(label="UserFocus", source=source)
        self._focus = focus

    async def __anext__(self) -> rtc.AudioFrame:
        return self._focus._process(await super().__anext__())
