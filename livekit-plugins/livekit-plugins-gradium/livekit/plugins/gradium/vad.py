"""Local energy detector with reecall defaults."""

from collections import deque
from time import perf_counter

import numpy as np

from livekit import rtc
from livekit.agents import vad


class VAD(vad.VAD):
    """Detect speech locally by measuring the volume of mono 16-bit PCM audio.

    A sustained loud sound can trigger the detector even when nobody is speaking.
    """

    def __init__(
        self,
        *,
        rms_threshold: float = 300,
        window_ms: int = 20,
        min_speech_ms: int = 100,
        min_silence_ms: int = 300,
    ) -> None:
        """Configure the speech detector.

        Args:
            rms_threshold: A window counts as speech when its root mean square
                (RMS) amplitude exceeds this value. Use 16-bit PCM units from
                0 up to, but excluding, 32768. Raise it to ignore more background noise.
            window_ms: Number of milliseconds of audio in each volume measurement.
                Each window must contain a whole number of samples at the input
                sample rate. Shorter windows give finer timing.
            min_speech_ms: How long the volume must stay above the threshold
                before the detector reports that speech has started. Increase
                this to ignore brief sounds such as clicks.
            min_silence_ms: How long the volume must stay at or below the threshold
                before the detector reports that speech has ended. Increase this
                to allow longer pauses between words.

        All durations are positive integer milliseconds. The detector rounds both
        minimum durations up to the next whole window when necessary.
        """
        if not 0 <= rms_threshold < 32768:
            raise ValueError("rms_threshold must be in [0, 32768)")
        for name, value in (
            ("window_ms", window_ms),
            ("min_speech_ms", min_speech_ms),
            ("min_silence_ms", min_silence_ms),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        super().__init__(capabilities=vad.VADCapabilities(update_interval=window_ms / 1000))
        self._threshold = rms_threshold
        self._window_ms = window_ms
        self._speech_windows = (min_speech_ms + window_ms - 1) // window_ms
        self._silence_windows = (min_silence_ms + window_ms - 1) // window_ms

    def stream(self) -> vad.VADStream:
        return _Stream(self)


class _Stream(vad.VADStream):
    def __init__(self, detector: VAD) -> None:
        self._detector = detector
        super().__init__(detector)

    async def _main_task(self) -> None:
        detector = self._detector
        window_ms = detector._window_ms
        pending = bytearray()
        # Bound audio retention for always-on noise, while continuing to detect silence.
        segment: deque[rtc.AudioFrame] = deque(maxlen=max(1, 60_000 // window_ms))
        rate = index = voiced = quiet = elapsed = 0
        speaking = False
        async for frame in self._input_ch:
            if isinstance(frame, self._FlushSentinel):
                pending.clear()
                segment.clear()
                voiced = quiet = elapsed = 0
                speaking = False
                continue
            if (
                frame.num_channels != 1
                or frame.sample_rate <= 0
                or frame.sample_rate * window_ms % 1000
                or (rate and rate != frame.sample_rate)
            ):
                raise ValueError(
                    "Expected mono PCM at a constant rate with whole samples per VAD window"
                )
            rate = frame.sample_rate
            size = rate * window_ms // 1000
            pending.extend(frame.data.cast("B"))
            while len(pending) >= size * 2:
                start = perf_counter()
                pcm = pending[: size * 2]
                del pending[: size * 2]
                window = rtc.AudioFrame(pcm, rate, 1, size)
                samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
                active = float(samples @ samples) > size * detector._threshold**2
                index += size
                voiced = voiced + 1 if active else 0
                quiet = 0 if active else quiet + 1
                if speaking or active:
                    segment.append(window)
                    elapsed += 1
                else:
                    segment.clear()
                    elapsed = 0

                transition = None
                if not speaking and voiced == detector._speech_windows:
                    speaking = True
                    transition = vad.VADEventType.START_OF_SPEECH
                elif speaking and quiet == detector._silence_windows:
                    speaking = False
                    transition = vad.VADEventType.END_OF_SPEECH

                cost = perf_counter() - start
                for kind in (vad.VADEventType.INFERENCE_DONE, transition):
                    if kind is None:
                        continue
                    self._event_ch.send_nowait(
                        vad.VADEvent(
                            type=kind,
                            samples_index=index,
                            timestamp=index / rate,
                            speech_duration=max(0, elapsed - quiet) * window_ms / 1000,
                            silence_duration=quiet * window_ms / 1000,
                            frames=list(segment) if kind == transition else [window],
                            probability=float(active),
                            inference_duration=cost,
                            speaking=speaking,
                            raw_accumulated_speech=voiced * window_ms / 1000,
                            raw_accumulated_silence=quiet * window_ms / 1000,
                        )
                    )
                if transition == vad.VADEventType.END_OF_SPEECH:
                    segment.clear()
                    elapsed = 0
