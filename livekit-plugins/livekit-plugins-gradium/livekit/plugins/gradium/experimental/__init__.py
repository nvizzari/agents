"""Experimental Gradium STT with client-side end-of-turn detection.

The public names are `STTExperimental`, its stream, the eagerness levels and the
overrides. The modules behind them (`signals`, `scorer`, `machine`, `profiles`) hold the
detection logic; they change with it and are not a stable API. They have no network
I/O, so the offline simulator and the eot-bench adapter import them directly.
"""

from .profiles import Eagerness, TurnOverrides
from .stt import SpeechStream, STTExperimental

__all__ = [
    "Eagerness",
    "STTExperimental",
    "SpeechStream",
    "TurnOverrides",
]
