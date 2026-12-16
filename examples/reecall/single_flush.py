"""Experimental single-turn adapter for the paced Reecall replay.

Use a Gradium stream with vad_bucket=None. Each FINAL then acknowledges exactly
one manual flush in order. Only LiveKit can authorize the final transcript.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from dataclasses import replace

import numpy as np

from livekit.agents.stt import SpeechEventType as Event


class SingleFlush:
    """Preview one quiet interval per clip and let LiveKit confirm or replace it.

    quiet_ms sets how long the input must stay below the energy threshold.
    With a predictor, the recognizer must also send a sufficiently high VAD score.
    gate_draft keeps the preview private until LiveKit requests a transcript.
    The adapter assumes a fresh stream per clip and ordered flush replies.
    """

    manual_flush = True

    def __init__(
        self, stream, trace, *, quiet_ms=300, predictor=None, gate_draft=False, recognizer=None
    ):
        self._stream = stream
        self._recognizer = recognizer
        self._trace = trace
        self._quiet_ms = quiet_ms
        self._predictor = predictor
        self._gate_draft = gate_draft
        self._energy = deque(maxlen=60)
        self._history = deque(maxlen=5)
        self._index = None
        self._voiced = self._quiet = 0
        self._armed = self._attempted = False
        self._previewing = self._confirmed = self._invalid = False
        self._saved = None
        self._settle = None
        self._replies = deque()
        self._out = asyncio.Queue()
        self._reader = None

    @property
    def start_time_offset(self):
        return self._stream.start_time_offset

    @start_time_offset.setter
    def start_time_offset(self, value):
        self._stream.start_time_offset = value

    async def __aenter__(self):
        await self._stream.__aenter__()
        if self._predictor is not None:
            self._recognizer.on("vad_step", self.observe)
        self._reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *args):
        if self._predictor is not None:
            self._recognizer.off("vad_step", self.observe)
        self._reader.cancel()
        await asyncio.gather(self._reader, return_exceptions=True)
        if self._settle:
            self._settle.cancel()
        await self._stream.__aexit__(*args)

    async def __aiter__(self):
        while (event := await self._out.get()) is not None:
            yield event
        await self._reader

    def push_frame(self, frame):
        if frame.num_channels != 1 or frame.samples_per_channel * 50 != frame.sample_rate:
            raise ValueError("The single-flush replay expects 20 ms of mono PCM per frame")
        self._stream.push_frame(frame)
        x = np.frombuffer(frame.data, dtype="<i2").astype(float)
        rms = math.sqrt(float(x @ x) / len(x))
        self._energy.append(20 * math.log10(max(1, rms) / 32768))
        voiced = self._energy[-1] > -42 if self._predictor else rms > 300
        self._voiced = self._voiced + 20 if voiced else 0
        self._armed |= self._voiced >= 100
        self._quiet = 0 if voiced else self._quiet + 20
        if voiced:
            self._invalidate("audio")
        if not self._predictor:
            self._consider()

    def observe(self, step):
        if step.stream is not self._stream or not self._predictor:
            return
        if self._index is not None and step.step_index != self._index + 1:
            self._history.clear()
            self._invalidate("gap")
        self._index = step.step_index
        try:
            self._history.append([step.inactivity[h] for h in (0.5, 1, 2, 3)])
        except KeyError:
            self._history.clear()
            return
        if (
            self._predictor.score(list(self._history), list(self._energy))
            >= self._predictor.threshold
        ):
            self._consider()

    def _consider(self):
        if self._attempted or not self._armed or self._quiet < self._quiet_ms:
            return
        self._previewing = self._attempted = True
        self._send("preview")

    def _send(self, purpose):
        self._trace("wire_flush", purpose=purpose)
        self._replies.append(purpose)
        self._stream.flush()

    def flush(self):
        """LiveKit asks for a final transcript at its normal endpoint."""
        self._trace("flush")
        self._attempted = True
        if not self._previewing or self._confirmed:
            self._send("manual")
            return
        self._confirmed = True
        # A settled reply can go straight to FINAL. Otherwise start generation
        # during the remaining correction window, only after LiveKit asks.
        if self._gate_draft and self._settle and not self._invalid:
            self._out.put_nowait(replace(self._saved, type=Event.PREFLIGHT_TRANSCRIPT))
        self._decide()

    def _invalidate(self, reason):
        if self._previewing and not self._invalid:
            self._trace("invalidated", reason=reason)
            self._invalid = True
            self._decide()

    def _decide(self):
        if not self._confirmed or not self._previewing:
            return
        if self._invalid:
            self._previewing = False
            self._send("correction")
        elif self._saved is not None and self._settle is None:
            self._trace("reused_flush")
            self._previewing = False
            self._out.put_nowait(self._saved)
            self._saved = None

    def _settled(self):
        self._settle = None
        self._decide()

    async def _read(self):
        try:
            async for event in self._stream:
                if event.type == Event.END_OF_SPEECH:
                    # Only the external VAD controls the endpoint in this replay.
                    continue
                if event.type == Event.INTERIM_TRANSCRIPT and self._saved is not None:
                    self._invalidate("word")
                if event.type != Event.FINAL_TRANSCRIPT:
                    self._out.put_nowait(event)
                    continue
                if not self._replies:
                    raise RuntimeError("Unexpected Gradium final without a flush")
                purpose = self._replies.popleft()
                text = event.alternatives[0].text
                self._trace("ack", purpose=purpose, chars=len(text))
                if purpose == "preview":
                    self._saved = event
                    if not text:
                        self._invalidate("empty")
                    if not self._invalid:
                        if not self._gate_draft or self._confirmed:
                            self._out.put_nowait(replace(event, type=Event.PREFLIGHT_TRANSCRIPT))
                        # Keep accepting corrections while the LLM works on the draft.
                        self._settle = asyncio.get_running_loop().call_later(0.08, self._settled)
                    self._decide()
                    continue
                if purpose == "correction":
                    prefix = self._saved.alternatives[0].text
                    self._saved = None
                    if prefix:
                        combined = " ".join(filter(None, (prefix, text)))
                        data = replace(event.alternatives[0], text=combined)
                        event = replace(event, alternatives=[data])
                self._out.put_nowait(event)
        finally:
            self._out.put_nowait(None)
