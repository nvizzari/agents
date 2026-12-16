"""Level-based voice focus for LiveKit audio input."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from livekit import rtc
from livekit.agents import AgentSession
from livekit.agents.voice import io

CALIBRATION_MS = 1500
HOLD_MS = 300
WINDOW_MS = 3000
FALL_DB_PER_S = 0.1
_PERCENTILE = 0.9
_UPDATE_MS = 500
OTHERS_MARGIN_DB = 6.0


def to_db(rms: float) -> float:
    return 20 * math.log10(max(rms, 1.0))


@dataclass
class _LevelGate:
    margin_db: float = 12.0  # gate audio this far below the caller's level
    frame_ms: int = 20
    calibration_ms: int = CALIBRATION_MS
    hold_ms: int = HOLD_MS
    window_ms: int = WINDOW_MS
    fall_db_per_s: float = FALL_DB_PER_S
    percentile: float = _PERCENTILE
    update_ms: int = _UPDATE_MS
    others_margin_db: float = OTHERS_MARGIN_DB
    level_db: float | None = field(default=None, init=False)
    _recent: deque[tuple[float, float]] = field(default_factory=deque, init=False)
    _others: deque[tuple[float, float]] = field(default_factory=deque, init=False)
    _speech_ms: float = field(default=0, init=False)
    _others_ms: float = field(default=0, init=False)
    _since_update_ms: float = field(default=0, init=False)
    _hold_ms: float = field(default=0, init=False)

    def __post_init__(self) -> None:
        for name in ("frame_ms", "window_ms", "update_ms", "hold_ms", "calibration_ms"):
            value = getattr(self, name)
            minimum = 0 if name in ("hold_ms", "calibration_ms") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("margin_db", "others_margin_db", "fall_db_per_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0 <= self.percentile <= 1:
            raise ValueError("percentile must be in [0, 1]")

    def _remember(self, history: deque[tuple[float, float]], now: float, db: float) -> None:
        history.append((now, db))
        while history[0][0] <= now - self.window_ms:
            history.popleft()

    def _level(self, history: deque[tuple[float, float]]) -> float:
        ordered = sorted(db for _, db in history)
        return ordered[int(self.percentile * (len(ordered) - 1))]

    def passes(
        self,
        rms: float,
        speech: bool,
        agent_speaking: bool = False,
        *,
        duration_ms: float | None = None,
    ) -> bool:
        """Whether a frame reaches speech detection and STT (else it is replaced by silence).
        `speech`: the frame is loud enough to be speech at all (raw, before gating)."""
        duration = self.frame_ms if duration_ms is None else duration_ms
        db = to_db(rms)
        if speech and agent_speaking:
            self._others_ms += duration
            self._remember(self._others, self._others_ms, db)
        elif speech:
            self._learn(db, duration)
        if self.level_db is None:
            if not self._others:
                return True  # nothing to go on yet (a quiet room): let everything through
            threshold = self._level(self._others) + self.others_margin_db
        else:
            threshold = self.level_db - self.margin_db
        if db >= threshold:
            self._hold_ms = self.hold_ms
            return True
        if self._hold_ms > 0:
            self._hold_ms -= duration
            return True
        return False

    def _learn(self, db: float, duration: float) -> None:
        self._speech_ms += duration
        self._remember(self._recent, self._speech_ms, db)
        self._since_update_ms += duration
        if self._since_update_ms < self.update_ms or self._speech_ms < self.calibration_ms:
            return
        elapsed = self._since_update_ms
        self._since_update_ms = 0
        loud = self._level(self._recent)
        if self.level_db is None or loud > self.level_db:
            self.level_db = loud  # the caller got louder (or this is calibration): follow at once
        else:  # quieter recent speech: maybe the caller lowered their voice, maybe only others talk
            self.level_db = max(loud, self.level_db - self.fall_db_per_s * elapsed / 1000)


class UserFocus(rtc.FrameProcessor[rtc.AudioFrame]):
    """Mute sounds that are much quieter than the caller's voice.

    Use one instance per caller. Call `attach(session)` so the filter can tell
    when the agent is speaking. The filter assumes that the caller is the loudest
    speaker near the microphone. It cannot separate equally loud voices.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        margin_db: float = 12.0,
        speech_rms: float = 300.0,
        frame_ms: int = 10,
        calibration_ms: int = CALIBRATION_MS,
        hold_ms: int = HOLD_MS,
        window_ms: int = WINDOW_MS,
        fall_db_per_s: float = FALL_DB_PER_S,
        percentile: float = _PERCENTILE,
        update_ms: int = _UPDATE_MS,
        others_margin_db: float = OTHERS_MARGIN_DB,
    ) -> None:
        """Configure how the filter learns the caller's volume and mutes quieter audio.

        Args:
            enabled: Enable filtering immediately. When disabled, the filter passes
                audio through unchanged. Switching it on or off clears the learned
                levels and preserves these settings.
            margin_db: How far below the caller's estimated volume a sound can be,
                in decibels, before the filter mutes it. A larger margin lets
                quieter sounds through.
            speech_rms: Only audio whose root mean square (RMS) amplitude exceeds
                this value contributes to the volume estimates. Use 16-bit PCM
                units from 0 up to, but excluding, 32768.
            frame_ms: Maximum length in milliseconds of each slice of incoming
                audio. The filter measures volume and decides whether to mute
                each slice separately.
            calibration_ms: Minimum amount of speech, in milliseconds, needed to
                estimate the caller's volume. Only speech heard while the agent
                is silent counts. The first estimate also requires one update interval.
            hold_ms: How many milliseconds to keep passing quieter audio after the
                volume drops below the threshold. This preserves soft word endings.
                Set to zero to mute quieter audio immediately.
            window_ms: How many milliseconds of recent speech to keep for each
                volume estimate. Longer histories make the estimates less
                sensitive to brief changes in volume.
            fall_db_per_s: Maximum decrease in the caller's estimated volume,
                in decibels per second of speech. Increases take effect at the
                next update. Set to zero to prevent the estimate from falling.
            percentile: Which part of the recorded volume range to use for both
                estimates. Values range from 0 (quietest) to 1 (loudest).
                The default of 0.9 selects the 90th percentile.
            update_ms: How many milliseconds of additional speech to collect
                between updates to the caller's estimated volume.
            others_margin_db: Before calibration, a sound must exceed the volume
                estimated during agent speech by at least this many decibels
                to open the filter. Until the filter has a reference level,
                it lets all audio through.
        """
        self._session: AgentSession | None = None
        self._enabled = enabled
        if not 0 <= speech_rms < 32768:
            raise ValueError("speech_rms must be in [0, 32768)")
        self._speech_rms = speech_rms
        self._gate = _LevelGate(
            margin_db=margin_db,
            frame_ms=frame_ms,
            calibration_ms=calibration_ms,
            hold_ms=hold_ms,
            window_ms=window_ms,
            fall_db_per_s=fall_db_per_s,
            percentile=percentile,
            update_ms=update_ms,
            others_margin_db=others_margin_db,
        )

    def attach(self, session: AgentSession) -> None:
        """Use the session's speaking state to keep agent audio out of the caller estimate."""
        self._session = session

    @property
    def enabled(self) -> bool:
        """Whether filtering is active. Changing this value clears the learned levels."""
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        if value != self._enabled:
            self._gate = replace(self._gate)  # reset learned state, retain configuration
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
        step = max(1, frame.sample_rate * self._gate.frame_ms // 1000)
        out = None
        speaking = self._session is not None and self._session.agent_state == "speaking"
        for start in range(0, len(samples), step):
            piece = samples[start : start + step]
            rms = float(np.sqrt(np.mean(piece.astype(np.float64) ** 2)))
            if not self._gate.passes(
                rms,
                speech=rms > self._speech_rms,
                agent_speaking=speaking,
                duration_ms=len(piece) * 1000 / frame.sample_rate,
            ):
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
