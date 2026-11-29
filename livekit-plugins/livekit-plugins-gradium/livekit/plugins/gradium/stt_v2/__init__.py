"""Gradium STT with client-side end-of-turn detection (`STTv2`).

The public names are `STTv2`, its stream, the eagerness levels and the
overrides. The modules behind them (`signals`, `scorer`, `predictor`, `machine`,
`profiles`) hold the detection logic; they change with it and are not a stable API. They
have no network I/O, so the offline simulator and the eot-bench adapter import them
directly. `predictor.EndOfTurnPredictor` decides when turns end; `machine.TurnMachine`
wraps it with the transcript and the flush protocol.
"""

from .profiles import Eagerness, TurnOverrides
from .stt import SpeechStream, STTv2

__all__ = [
    "Eagerness",
    "STTv2",
    "SpeechStream",
    "TurnOverrides",
]
