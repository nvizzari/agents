"""Turn settings shared by the Reecall agent and the paired benchmark.

Silence and endpointing delays are in milliseconds. The threshold is LiveKit's
minimum probability for treating a pause as a completed turn. The lexical
filter uses Reecall's acknowledgement list while the agent is speaking.
"""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Literal

from livekit.agents import TurnHandlingOptions, inference
from livekit.agents.vad import VAD
from livekit.plugins import gradium, silero


@dataclass(frozen=True)
class Profile:
    """Settings for one replay and its matching live agent.

    The speech and silence durations control the local voice detector. The energy
    detector compares RMS volume with a threshold in 16-bit PCM units. The other
    profiles use Silero. The 550 ms baseline keeps Silero's 50 ms onset. Shorter
    windows require 100 ms of speech unless speech_ms overrides that value.

    The turn detector chooses between the minimum and maximum endpointing delays.
    A threshold override sets the probability required to use the shorter delay.
    Gradium's delay is measured in 80 ms frames. The interruption mode decides
    whether to ask LiveKit to classify overlaps. min_words sets how much text
    the session needs before it pauses playback. lexical enables the Reecall
    acknowledgement filter. speculative_flush chooses when Gradium prepares an
    early transcript. Both modes leave final turn detection to LiveKit.
    """

    vad: Literal["silero", "energy"] = "silero"
    silence: int = 300
    detector: Literal["v1", "v1-mini", "vad"] = "v1"
    minimum: int = 300
    maximum: int = 1500
    delay: int = 6
    interruption: Literal["vad", "adaptive"] = "adaptive"
    threshold: float | None = None
    rms: int | None = None
    min_words: int | None = None
    lexical: bool | None = None
    speech_ms: int | None = None
    speculative_flush: gradium.SpeculativeFlushMode | None = None

    def settings(self) -> dict[str, object]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    def make_vad(self) -> VAD:
        if self.vad == "energy":
            return gradium.VAD(min_silence_ms=self.silence, rms_threshold=self.rms or 300)
        return silero.VAD.load(
            min_silence_duration=self.silence / 1000,
            min_speech_duration=(self.speech_ms or (50 if self.silence == 550 else 100)) / 1000,
        )

    def handling(self) -> TurnHandlingOptions:
        options = TurnHandlingOptions(
            endpointing={
                "mode": "fixed",
                "min_delay": self.minimum / 1000,
                "max_delay": self.maximum / 1000,
            },
            interruption={"mode": self.interruption, "min_words": self.min_words or 0},
        )
        if self.detector == "vad":
            options["turn_detection"] = "vad"
        else:
            detector = inference.TurnDetector(
                version=self.detector, local_fallback=self.detector == "v1-mini"
            )
            if self.threshold is not None:
                detector.update_options(unlikely_threshold=self.threshold)
            options["turn_detection"] = detector
        return options

    def backchannel_filter(
        self, language: str, speaking: Callable[[], bool]
    ) -> Callable[[str], bool] | None:
        if not self.lexical:
            return None
        from voice_common.turn_taking import is_backchannel

        return lambda text: speaking() and is_backchannel(text, language)


PROFILES = {
    "cloud": Profile(silence=550, maximum=2500),
    "mini": Profile(detector="v1-mini"),
    "balanced": Profile(),
    "fast": Profile(detector="vad"),
    "energy": Profile(vad="energy", detector="vad"),
    "careful": Profile(minimum=600, maximum=2500, threshold=0.7),
    "hybrid": Profile(vad="energy", silence=360, minimum=600, maximum=2500, threshold=0.7, rms=100),
    "two_words": Profile(minimum=600, maximum=2500, threshold=0.7, min_words=2),
    "responsive": Profile(minimum=700, maximum=2500, threshold=0.7, lexical=True, speech_ms=50),
    "quick": Profile(
        minimum=600, maximum=2500, threshold=0.7, min_words=1, lexical=True, interruption="vad"
    ),
    "standalone": Profile(silence=550, maximum=2500, detector="v1-mini"),
    "filtered": Profile(
        silence=400, minimum=650, maximum=2500, min_words=1, lexical=True, interruption="vad"
    ),
    "silero480": Profile(silence=480, minimum=720, maximum=2500, lexical=True, speech_ms=50),
    "bounded": Profile(silence=400, minimum=650, maximum=1500, lexical=True, speech_ms=50),
    "adaptive": Profile(silence=400, minimum=650, maximum=2500, lexical=True, speech_ms=50),
    "both": Profile(silence=400, minimum=650, maximum=2500, min_words=1, lexical=True),
    "guard": Profile(detector="vad", minimum=800),
    "plain": Profile(detector="vad", interruption="vad"),
}

PROFILES["padded_gated"] = replace(PROFILES["silero480"], speculative_flush="padded_gated")
PROFILES["learned"] = replace(PROFILES["silero480"], speculative_flush="learned")
