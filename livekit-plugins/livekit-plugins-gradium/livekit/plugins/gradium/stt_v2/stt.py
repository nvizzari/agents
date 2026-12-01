# Copyright 2026 LiveKit, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""`STTv2`: Gradium speech-to-text that owns end-of-turn detection.

The stream only does I/O: it connects, sends audio in 80 ms frames, parses server
messages with `signals.parse`, feeds them to `machine.TurnMachine` and turns the
machine's actions into `SpeechEvent`s and `flush` messages. Every turn decision lives in
the machine. Use it with `turn_detection="stt"`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import json
import os
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    LanguageCode,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

from ..api import ws_headers
from ..log import log_server_message, logger
from ..models import LogLevel
from ..tts import _close_error
from . import acoustic, signals
from .anticipation import (
    AnticipationWeights,
    Anticipator,
    EnergyTrack,
    load_anticipation_weights,
)
from .machine import (
    Action,
    EndOfSpeech,
    Final,
    Interim,
    Preflight,
    SendFlush,
    StartOfSpeech,
    TurnMachine,
    TurnState,
)
from .profiles import FALLBACK_PRESETS, Eagerness, TurnOverrides, TurnProfile
from .scorer import (
    DEFAULT_WEIGHTS,
    FallbackScorer,
    LearnedScorer,
    Scorer,
    Weights,
    load_scorer,
    load_weights_file,
    weights_path,
)

SAMPLE_RATE = 24000
# Samples per audio message: one 80 ms model step.
SAMPLES_PER_FRAME = 1920
# Language hint that asks the server to transcribe any language.
ANY_LANGUAGE = "any"
DEFAULT_GRADIUM_API = "api.gradium.ai"
# Path of the streaming speech-to-text websocket on a Gradium API host:
# https://docs.gradium.ai/api-reference/endpoint/stt-websocket
_STT_PATH = "/api/speech/asr"
# Close codes that end a draining connection normally. Any other close before the
# server's end_of_stream lost the words it still held, and is reported as an error.
_NORMAL_CLOSE_CODES = frozenset({1000})
# Longest wait, after the client's end_of_stream, for the server to return its last
# words and its own end_of_stream.
_DRAIN_TIMEOUT = 5.0


# Knobs that are scores of one scorer: an override of these is tied to the weights it
# was tuned against.
_SCORE_KNOBS = frozenset(
    {
        "eager_threshold",
        "commit_threshold",
        "pause_threshold",
        "resume_threshold",
        "start_threshold",
    }
)


@dataclass(frozen=True)
class _Settings:
    """Everything a stream is configured with; rebuilt, never mutated, on update."""

    eagerness: Eagerness
    overrides: TurnOverrides
    overrides_tuned_for: str | None
    language: str
    keywords: tuple[str, ...]
    keyword_boost: float | None
    temperature: float | None
    log_level: LogLevel | None
    weights: str | Path | None = dataclasses.field(init=False)
    """The weight set to load; None asks for the fallback scorer."""
    weights_version: int | None = dataclasses.field(init=False)
    """Modification time of the weights file when these settings were built: a stream
    reloads its scorer when it changes, even at the same path."""
    profile: TurnProfile = dataclasses.field(init=False)
    """The knobs for the requested scorer: the presets of the weight set for `language`
    when the file loads and has one, the fallback's otherwise. Overrides are applied and
    validated."""
    _fallback: TurnProfile = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        weights = self.overrides.get("weights", DEFAULT_WEIGHTS)
        fallback = FALLBACK_PRESETS.profile(self.eagerness, self.overrides, weights=None)
        loaded: Weights | None = None
        version: int | None = None
        if weights is not None:
            try:
                # read once per file version; the stream reports a bad file
                version = weights_path(weights).resolve().stat().st_mtime_ns
                loaded = load_weights_file(weights).for_language(self.language)
            except (OSError, ValueError):
                loaded = None
        if loaded is not None and loaded.acoustic is not None:
            # The acoustic trees bring their own presets, used when the acoustic model
            # loads, which depends on what is installed. Validate the overrides against
            # them here, so a configuration is valid or not whatever the machine.
            loaded.acoustic.presets.profile(self.eagerness, self.overrides, weights=weights)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "weights_version", version)
        object.__setattr__(self, "_fallback", fallback)
        object.__setattr__(
            self, "profile", self._learned(loaded, weights) if loaded is not None else fallback
        )

    def _learned(self, weights: Weights, source: str | Path | None) -> TurnProfile:
        return weights.presets.profile(self.eagerness, self.overrides, weights=source)

    def profile_for(self, scorer: Scorer) -> TurnProfile:
        """The profile whose thresholds were calibrated for `scorer`.

        A learned scorer brings its presets with its weights (those of its acoustic
        trees when they score), so the thresholds always belong to the trees that produce
        the score.
        """
        if isinstance(scorer, LearnedScorer):
            return scorer.presets.profile(self.eagerness, self.overrides, weights=self.weights)
        return self._fallback

    @property
    def weights_key(self) -> tuple[str | Path | None, int | None]:
        """The weights file and its version: a scorer loaded for another key is stale."""
        return (self.weights, self.weights_version)

    def mistuned_overrides(self, scorer: Scorer) -> list[str]:
        """Score overrides tuned against another scorer than `scorer`, if declared."""
        if self.overrides_tuned_for is None or self.overrides_tuned_for == scorer.name:
            return []
        return sorted(_SCORE_KNOBS & set(self.overrides))

    @property
    def delay_in_frames(self) -> int:
        return self.profile.delay_in_frames

    def setup_key(self) -> tuple[Any, ...]:
        """The options sent in the setup message: changing one needs a new connection."""
        return (
            self.language,
            self.keywords,
            self.keyword_boost,
            self.temperature,
            self.log_level,
            self.delay_in_frames,
        )

    def updated(
        self,
        *,
        eagerness: NotGivenOr[Eagerness],
        overrides: NotGivenOr[TurnOverrides],
        overrides_tuned_for: NotGivenOr[str | None],
        weights: NotGivenOr[str | Path | None],
        delay_in_frames: NotGivenOr[int],
        language: NotGivenOr[str],
        keywords: NotGivenOr[list[str] | None],
        keyword_boost: NotGivenOr[float | None],
        temperature: NotGivenOr[float | None],
        log_level: NotGivenOr[LogLevel | None],
    ) -> _Settings:
        merged: TurnOverrides = {**self.overrides, **(overrides if is_given(overrides) else {})}
        if is_given(weights):
            merged["weights"] = weights
        if is_given(delay_in_frames):
            merged["delay_in_frames"] = delay_in_frames
        return _Settings(
            eagerness=eagerness if is_given(eagerness) else self.eagerness,
            overrides=merged,
            overrides_tuned_for=(
                overrides_tuned_for if is_given(overrides_tuned_for) else self.overrides_tuned_for
            ),
            language=language if is_given(language) else self.language,
            keywords=tuple(keywords or ()) if is_given(keywords) else self.keywords,
            keyword_boost=keyword_boost if is_given(keyword_boost) else self.keyword_boost,
            temperature=temperature if is_given(temperature) else self.temperature,
            log_level=log_level if is_given(log_level) else self.log_level,
        )


def _stt_url(gradium_api: str) -> str:
    """The streaming STT websocket URL on the API host `gradium_api`."""
    if not gradium_api or "/" in gradium_api:
        raise ValueError(
            f"gradium_api must be a host such as {DEFAULT_GRADIUM_API!r}, without scheme "
            f"or path, got {gradium_api!r}"
        )
    return f"wss://{gradium_api}{_STT_PATH}"


class STTv2(stt.STT):
    def __init__(
        self,
        *,
        eagerness: Eagerness = "balanced",
        overrides: TurnOverrides | None = None,
        overrides_tuned_for: str | None = None,
        weights: NotGivenOr[str | Path | None] = NOT_GIVEN,
        language: str = "en",
        keywords: list[str] | None = None,
        keyword_boost: float | None = None,
        temperature: float | None = None,
        delay_in_frames: NotGivenOr[int] = NOT_GIVEN,
        log_level: LogLevel | None = None,
        api_key: str | None = None,
        gradium_api: str | None = None,
        model_name: str = "default",
        http_session: aiohttp.ClientSession | None = None,
        anticipation_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        """Gradium STT whose turn detection is a client-side state machine.

        Use with `turn_detection="stt"`. The turn ends on Gradium's inactivity
        probabilities fused by a scorer; a likely end first sends a `flush` and emits a
        `PREFLIGHT_TRANSCRIPT` so the session can start the LLM early.

        Args:
            eagerness: How much false cut-off risk buys latency: "responsive" (10%
                budget), "balanced" (5%) or "prudent" (2%). In background noise, pick
                one level stricter than in quiet. "anticipate" (experimental) is
                "responsive" plus an end-of-turn anticipator that reads the level of the
                audio sent: it flushes on the first silent steps of a likely end, about
                0.3 s earlier than "responsive", for more false cut-offs and wasted
                preflights. It needs the learned weights it was trained with
                (`weights/anticipate.json`); otherwise it runs as "responsive".
            overrides: Turn knobs to set on top of the preset; see `TurnProfile`. They
                apply whichever scorer runs (learned, or the fallback). The knobs follow
                the state machine and may change between releases. The threshold knobs
                are scores of one scorer: re-tune them when the weights change.
            overrides_tuned_for: Name of the weights the threshold overrides were tuned
                against (the `name` in the weights file, logged at debug level when a
                stream starts). When another scorer runs, including the fallback, the
                stream logs a warning naming the overrides that no longer mean the same.
            weights: Name or path of the scorer weight set; None forces the
                `min(p2, p3)` fallback. Defaults to the bundled set. A weights file is
                a complete detector version: trees, feature definitions and the presets
                calibrated for them, so pinning a file pins the behaviour. The file is
                read here; a running stream reloads it when an update finds it
                changed.
            language: Language hint, sent to the server as given; "any" transcribes
                any language. The server rejects a hint it does not know, which fails
                the stream.
            keywords: Words or phrases to favor in the transcript.
            keyword_boost: How strongly to favor the keywords; the server defaults to 2.
            temperature: Decoding temperature; the server default when None.
            delay_in_frames: Model delay in 80 ms steps; defaults to the preset's. The
                server rejects a delay it does not serve, which fails the stream.
            log_level: Lowest level of the server's log messages to receive and log;
                None asks for none.
            api_key: Defaults to the `GRADIUM_API_KEY` environment variable.
            gradium_api: Host of the Gradium API, without scheme or path. Defaults to
                the `GRADIUM_API` environment variable, then `api.gradium.ai`. The
                plugin connects to `wss://<gradium_api>/api/speech/asr`; see
                https://docs.gradium.ai/api-reference/endpoint/stt-websocket.
            model_name: Server model name sent in the setup message.
            http_session: Session used for the websocket; the job's by default.
            anticipation_overrides: With `eagerness="anticipate"`, knobs of the
                anticipator to set on top of its weights file (`AnticipationKnobs`), e.g.
                `{"flush_min_silence": 0.32}`: a later flush loses the turn's last word
                less often, for more latency.

        Raises:
            ValueError: Invalid knobs or anticipation overrides.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                aligned_transcript=False,
                offline_recognize=False,
                manual_flush=True,
            )
        )
        api_key = api_key or os.environ.get("GRADIUM_API_KEY")
        if not api_key:
            raise ValueError("Gradium API key is required: pass `api_key` or set `GRADIUM_API_KEY`")
        self._api_key = api_key
        self._url = _stt_url(gradium_api or os.environ.get("GRADIUM_API") or DEFAULT_GRADIUM_API)
        self._model_name = model_name
        self._settings = _Settings(
            eagerness=eagerness,
            overrides={},
            overrides_tuned_for=overrides_tuned_for,
            language=language,
            keywords=(),
            keyword_boost=None,
            temperature=None,
            log_level=None,
        ).updated(
            eagerness=NOT_GIVEN,
            overrides=overrides or {},
            overrides_tuned_for=NOT_GIVEN,
            weights=weights,
            delay_in_frames=delay_in_frames,
            language=NOT_GIVEN,
            keywords=keywords,
            keyword_boost=keyword_boost,
            temperature=temperature,
            log_level=log_level,
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SpeechStream]()
        self._anticipation_overrides = dict(anticipation_overrides or {})
        if self._anticipation_overrides:
            # fail here rather than as a stream that silently runs `responsive`
            _with_overrides(load_anticipation_weights(), self._anticipation_overrides)

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return "Gradium"

    @property
    def profile(self) -> TurnProfile:
        """The turn knobs for the requested scorer. For debugging: not a stable API.

        A stream switches to the fallback scorer's profile when the weights cannot be
        used (missing file, or a different server model or delay); see `SpeechStream`.
        """
        return self._settings.profile

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._session = utils.http_context.http_session()
        return self._session

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("STTv2 only supports streaming")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        settings = self._settings
        if is_given(language):
            settings = dataclasses.replace(settings, language=language)
        stream = SpeechStream(
            stt=self,
            conn_options=conn_options,
            settings=settings,
            api_key=self._api_key,
            url=self._url,
            model_name=self._model_name,
            http_session=self._ensure_session(),
            anticipation_overrides=self._anticipation_overrides,
        )
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        eagerness: NotGivenOr[Eagerness] = NOT_GIVEN,
        overrides: NotGivenOr[TurnOverrides] = NOT_GIVEN,
        overrides_tuned_for: NotGivenOr[str | None] = NOT_GIVEN,
        weights: NotGivenOr[str | Path | None] = NOT_GIVEN,
        delay_in_frames: NotGivenOr[int] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        keywords: NotGivenOr[list[str] | None] = NOT_GIVEN,
        keyword_boost: NotGivenOr[float | None] = NOT_GIVEN,
        temperature: NotGivenOr[float | None] = NOT_GIVEN,
        log_level: NotGivenOr[LogLevel | None] = NOT_GIVEN,
    ) -> None:
        """Update new and running streams.

        Turn knobs apply from the next step without reconnecting; `overrides` merge into
        the ones already set. `weights` reloads the scorer in place. Options sent in the
        setup message (`language`, `keywords`, `keyword_boost`, `temperature`,
        `delay_in_frames`, `log_level`) reconnect each running stream once the audio
        already queued has been sent, so no audio is lost.

        Raises:
            ValueError: The resulting knobs are invalid; nothing is changed.
        """
        kwargs: dict[str, Any] = {
            "eagerness": eagerness,
            "overrides": overrides,
            "overrides_tuned_for": overrides_tuned_for,
            "weights": weights,
            "delay_in_frames": delay_in_frames,
            "language": language,
            "keywords": keywords,
            "keyword_boost": keyword_boost,
            "temperature": temperature,
            "log_level": log_level,
        }
        settings = self._settings.updated(**kwargs)
        staged = []
        for stream in self._streams:
            updated = stream._settings.updated(**kwargs)
            staged.append((stream, updated, stream._prepare_settings(updated)))
        # nothing has raised: apply to the provider and every stream
        self._settings = settings
        for stream, updated, profile in staged:
            stream._apply_settings(updated, profile)


@dataclass(frozen=True)
class _LoadedScorer:
    key: tuple[Any, ...]
    scorer: Scorer
    model: acoustic.AcousticModel | None
    ready: signals.Ready


@dataclass
class _Reconnect(stt.SpeechStream._FlushSentinel):
    """Queued behind pending audio: end the connection and open one with new options."""

    generation: int


@dataclass
class _Connection:
    generation: int
    closing: bool = False
    """The client sent end_of_stream: a close or the server's end_of_stream is expected."""
    reconnect: bool = False


class SpeechStream(stt.SpeechStream):
    def __init__(
        self,
        *,
        stt: STTv2,
        conn_options: APIConnectOptions,
        settings: _Settings,
        api_key: str,
        url: str,
        model_name: str,
        http_session: aiohttp.ClientSession,
        anticipation_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._settings = settings
        self._api_key = api_key
        self._url = url
        self._model_name = model_name
        self._session = http_session
        # until `ready` names the server model, the fallback scorer and its thresholds
        fallback = FallbackScorer()
        self._machine = TurnMachine(settings.profile_for(fallback), fallback)
        self._connection_language = settings.language
        self._request_id = ""
        self._server_ready: signals.Ready | None = None
        self._scorer_key: tuple[Any, ...] | None = None
        self._scorer_task: asyncio.Task[None] | None = None
        # a scorer loaded by a settings update while a turn was open: installed when the
        # turn ends, so one turn is scored by one scorer
        self._pending_scorer: _LoadedScorer | None = None
        # the acoustic model of the scorer in use, None when it has none or cannot run
        self._acoustic: acoustic.AcousticModel | None = None
        # the audio sent on the current connection and its trigger, when the acoustic
        # extra is installed
        self._tail: acoustic.AudioTail | None = None
        self._acoustic_tasks: set[asyncio.Task[None]] = set()
        # level features of the audio sent on the current connection, for the anticipator
        self._energy = EnergyTrack()
        self._anticipation_overrides = dict(anticipation_overrides or {})
        self._anticipation: AnticipationWeights | None = None
        self._anticipation_failure_logged = False
        # bumped by each update that needs a new connection
        self._generation = 0
        self._malformed_logged = False

    @property
    def machine(self) -> TurnMachine:
        """The turn state machine, for debugging: current state and last score.

        Not a stable API: states and knobs change with the detection logic.
        """
        return self._machine

    def update_options(
        self,
        *,
        eagerness: NotGivenOr[Eagerness] = NOT_GIVEN,
        overrides: NotGivenOr[TurnOverrides] = NOT_GIVEN,
        overrides_tuned_for: NotGivenOr[str | None] = NOT_GIVEN,
        weights: NotGivenOr[str | Path | None] = NOT_GIVEN,
        delay_in_frames: NotGivenOr[int] = NOT_GIVEN,
        language: NotGivenOr[str] = NOT_GIVEN,
        keywords: NotGivenOr[list[str] | None] = NOT_GIVEN,
        keyword_boost: NotGivenOr[float | None] = NOT_GIVEN,
        temperature: NotGivenOr[float | None] = NOT_GIVEN,
        log_level: NotGivenOr[LogLevel | None] = NOT_GIVEN,
    ) -> None:
        """Same as `STTv2.update_options`, for this stream only."""
        new = self._settings.updated(
            eagerness=eagerness,
            overrides=overrides,
            overrides_tuned_for=overrides_tuned_for,
            weights=weights,
            delay_in_frames=delay_in_frames,
            language=language,
            keywords=keywords,
            keyword_boost=keyword_boost,
            temperature=temperature,
            log_level=log_level,
        )
        self._apply_settings(new, self._prepare_settings(new))

    def _reloads_scorer(self, new: _Settings) -> bool:
        return new.weights_key != self._settings.weights_key and self._server_ready is not None

    def _prepare_settings(self, new: _Settings) -> TurnProfile | None:
        """The profile `new` gives the scorer in use, computed before anything changes.

        Raises `ValueError` when the overrides do not hold for that scorer's presets.
        None when `new` loads another scorer: the profile then follows that scorer once
        it is installed, and the current one keeps its profile until then.
        """
        if self._reloads_scorer(new):
            return None
        return new.profile_for(self._machine.scorer)

    def _apply_settings(self, new: _Settings, profile: TurnProfile | None) -> None:
        old = self._settings
        reload = self._reloads_scorer(new)
        self._settings = new
        if profile is not None:
            self._machine.profile = profile
        self._sync_anticipator()
        ready = self._server_ready
        if reload and ready is not None:
            if self._scorer_task is not None:
                self._scorer_task.cancel()
            self._pending_scorer = None
            self._scorer_task = asyncio.create_task(self._install_scorer(ready, at_turn_end=True))
        if new.setup_key() != old.setup_key():
            self._generation += 1
            with contextlib.suppress(utils.aio.ChanClosed):
                # behind the audio already queued, which the current connection sends
                self._input_ch.send_nowait(_Reconnect(self._generation))

    async def aclose(self) -> None:
        if self._scorer_task is not None:
            await utils.aio.cancel_and_wait(self._scorer_task)
        await utils.aio.cancel_and_wait(*self._acoustic_tasks)
        await super().aclose()

    async def _install_scorer(self, ready: signals.Ready, *, at_turn_end: bool = False) -> None:
        """Load the scorer for the connection's language and the server's model and
        delay, unless already loaded.

        The machine's thresholds follow the scorer that actually loaded: when the
        weights are unusable, or hold no weight set for the language, the fallback runs
        with the fallback's calibrated profile.

        With `at_turn_end` (a settings update), a scorer loaded while a turn is open is
        installed when the turn ends: the scorer in use holds the turn's context, its
        feature history and whether a flush was sent, and a new one would score the
        rest of the turn without it.
        """
        weights_key = self._settings.weights_key
        weights = self._settings.weights
        language = self._connection_language
        key = (weights_key, language, ready.model, ready.delay_in_frames)
        if key == self._scorer_key:
            # still the right scorer; the settings may have changed while it was kept
            self._machine.profile = self._settings.profile_for(self._machine.scorer)
            return
        scorer: Scorer
        model: acoustic.AcousticModel | None
        if weights is None:
            scorer, model = FallbackScorer(), None
        else:
            # reads the weights file and the acoustic model: keep it off the event loop
            scorer, model = await asyncio.to_thread(
                _load_scorer, weights, language, ready.model, ready.delay_in_frames
            )
        if (
            weights_key != self._settings.weights_key
            or language != self._connection_language
            or ready is not self._server_ready
        ):
            return  # superseded by a settings update or reconnect while loading
        loaded = _LoadedScorer(key, scorer, model, ready)
        if at_turn_end and self._machine.state is not TurnState.IDLE:
            self._pending_scorer = loaded
            return
        self._use_scorer(loaded)

    def _install_pending_scorer(self) -> None:
        """Install the scorer held back by `_install_scorer` once no turn is open."""
        loaded = self._pending_scorer
        if loaded is None or self._machine.state is not TurnState.IDLE:
            return
        self._pending_scorer = None
        if (
            loaded.ready is self._server_ready
            and loaded.key[0] == self._settings.weights_key
            and loaded.key[1] == self._connection_language
        ):
            self._use_scorer(loaded)

    def _use_scorer(self, loaded: _LoadedScorer) -> None:
        scorer, ready = loaded.scorer, loaded.ready
        self._scorer_key = loaded.key
        self._machine.set_scorer(scorer)
        self._machine.profile = self._settings.profile_for(scorer)
        self._acoustic = loaded.model
        self._sync_anticipator()
        logger.debug("Gradium scorer %s for model %s", scorer.name, ready.model)
        mistuned = self._settings.mistuned_overrides(scorer)
        if mistuned:
            logger.warning(
                "Gradium turn overrides %s were tuned for %r but the scorer in use is %r: "
                "their thresholds are scores of the other scorer, re-tune them",
                mistuned,
                self._settings.overrides_tuned_for,
                scorer.name,
            )

    def _sync_anticipator(self) -> None:
        """Run the anticipator when the `anticipate` preset asks for it and the scorer in
        use reads the server model and delay it was trained on; stop it otherwise."""
        weights = self._anticipation_weights()
        current = self._machine.predictor.anticipator
        if weights is None:
            if current is not None:
                self._machine.set_anticipator(None)
            return
        if current is None or current.weights is not weights:
            self._machine.set_anticipator(Anticipator(weights))

    def _anticipation_weights(self) -> AnticipationWeights | None:
        scorer = self._machine.scorer
        if self._settings.eagerness != "anticipate" or not isinstance(scorer, LearnedScorer):
            return None
        try:
            loaded = load_anticipation_weights()
            weights = self._anticipation
            if weights is None or weights.meta is not loaded.meta:
                weights = self._anticipation = _with_overrides(loaded, self._anticipation_overrides)
        except (OSError, ValueError) as e:
            reason = f"its weights are unusable ({e})"
        else:
            if (weights.model, weights.delay_in_frames) == (
                scorer.weights.model,
                scorer.weights.delay_in_frames,
            ):
                return weights
            reason = (
                f"it was trained for model {weights.model!r} at delay "
                f"{weights.delay_in_frames}, the scorer reads {scorer.weights.model!r} at "
                f"delay {scorer.weights.delay_in_frames}"
            )
        if not self._anticipation_failure_logged:
            self._anticipation_failure_logged = True
            logger.warning("Gradium anticipation off, running as 'responsive': %s", reason)
        return None

    # connection

    async def _main_task(self) -> None:
        try:
            await super()._main_task()
        except Exception:
            # A retry can inherit the open turn, but a replacement stream cannot.
            self._emit(self._machine.finalize())
            raise

    async def _run(self) -> None:
        while True:
            conn = _Connection(generation=self._generation)
            settings = self._settings
            ws = await self._connect_ws(settings)
            self._connection_language = settings.language
            self._input_ch.restart_provider_clock()
            # the audio clock restarts with the connection; results still being computed
            # describe the previous one
            await utils.aio.cancel_and_wait(*self._acoustic_tasks)
            # follows the audio from the connection's first sample, before `ready` says
            # whether the scorer has an acoustic model
            self._tail = acoustic.AudioTail() if acoustic.runtime_available() else None
            self._energy = EnergyTrack()
            ended = False
            try:
                await self._run_connection(ws, conn)
                ended = not conn.reconnect
            finally:
                self._server_ready = None
                self._pending_scorer = None
                # Whatever ended the connection, no received word stays buffered. Only the
                # end of input ends the user's turn: after a reconnect or a failure the
                # base class retries, and the turn continues on the next connection.
                self._emit(self._machine.finalize(keep_turn=not ended))
                with contextlib.suppress(Exception):
                    await ws.close()
            if not conn.reconnect:
                return

    async def _run_connection(self, ws: aiohttp.ClientWebSocketResponse, conn: _Connection) -> None:
        send_task = asyncio.create_task(self._send_loop(ws, conn))
        recv_task = asyncio.create_task(self._recv_loop(ws, conn))
        try:
            done, _ = await asyncio.wait(
                (send_task, recv_task), return_when=asyncio.FIRST_COMPLETED
            )
            if recv_task in done:
                recv_task.result()
                return
            send_task.result()
            # Sending stopped: end of input, a reconnect, or a failed write. The server
            # answers end_of_stream with its last words; after a failed write, the close
            # that follows carries the real reason.
            done, _ = await asyncio.wait((recv_task,), timeout=_DRAIN_TIMEOUT)
            if recv_task in done:
                recv_task.result()
            elif conn.closing:
                # A healthy session answers end_of_stream within a second. The words
                # received are emitted by `_run`; the ones the server still held are
                # lost, which the caller must hear about.
                raise APIConnectionError("Gradium did not end the session in time")
            else:
                raise APIConnectionError("Gradium connection stalled after a failed write")
        finally:
            await utils.aio.gracefully_cancel(send_task, recv_task)

    async def _connect_ws(self, settings: _Settings) -> aiohttp.ClientWebSocketResponse:
        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(
                    self._url, headers=ws_headers(self._api_key), autoping=False
                ),
                self._conn_options.timeout,
            )
        except asyncio.TimeoutError:
            raise APIConnectionError("failed to connect to Gradium") from None
        except aiohttp.ClientResponseError as e:
            # the request info holds the API key header: do not chain or format it
            raise APIStatusError(
                f"failed to connect to Gradium: {e.message}", status_code=e.status, body=None
            ) from None
        except Exception as e:
            raise APIConnectionError(f"failed to connect to Gradium ({type(e).__name__})") from None

        json_config: dict[str, Any] = {
            "delay_in_frames": settings.delay_in_frames,
            "language": settings.language,
        }
        if settings.temperature is not None:
            json_config["temp"] = settings.temperature
        if settings.keywords:
            keywords: dict[str, Any] = {"words": list(settings.keywords)}
            if settings.keyword_boost is not None:
                keywords["boost"] = settings.keyword_boost
            json_config["keywords"] = keywords
        setup: dict[str, Any] = {
            "type": "setup",
            "model_name": self._model_name,
            "input_format": "pcm",
            "json_config": json_config,
        }
        if settings.log_level is not None:
            setup["log_level"] = settings.log_level
        if not await _send(ws, setup):
            with contextlib.suppress(Exception):
                await ws.close()
            raise APIConnectionError("Gradium closed the connection during setup")
        return ws

    async def _send_loop(self, ws: aiohttp.ClientWebSocketResponse, conn: _Connection) -> None:
        bstream = utils.audio.AudioByteStream(
            sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=SAMPLES_PER_FRAME
        )
        async for item in self._input_ch:
            if isinstance(item, _Reconnect):
                if item.generation <= conn.generation:
                    continue  # this connection already carries those options
                conn.reconnect = True
                break
            if isinstance(item, self._FlushSentinel):
                if not await self._send_audio(ws, bstream.flush()):
                    return
                if self._input_ch.closed and self._input_ch.empty():
                    # the flush `end_input()` queues before closing: end_of_stream below
                    # returns the last words, and nobody waits for a manual answer
                    continue
                await self._apply(ws, self._machine.request_flush())
                continue
            if not await self._send_audio(ws, bstream.write(item.data.tobytes())):
                return
        # end of input, or a reconnect: send what is buffered and ask the server to
        # return its last words
        if not await self._send_audio(ws, bstream.flush()):
            return
        conn.closing = True
        await _send(ws, {"type": "end_of_stream"})

    async def _send_audio(
        self, ws: aiohttp.ClientWebSocketResponse, frames: list[rtc.AudioFrame]
    ) -> bool:
        """Send `frames`, and run the acoustic trigger and the level features on them
        once sent."""
        if not await _send_audio(ws, frames):
            return False
        # followed from the connection's first sample, so its clock is the steps' even
        # when the anticipator starts later (once `ready` names the model)
        for frame in frames:
            for energy in self._energy.push(frame.data):
                self._machine.on_energy(energy)
        tail = self._tail
        if tail is None:
            return True
        for frame in frames:
            events = tail.push(frame.data)
            if self._acoustic is None:
                continue
            for event in events:
                if isinstance(event, acoustic.SilenceEnded):
                    self._machine.on_acoustic(None, event.time)
                    continue
                self._machine.on_acoustic_request(event.time)
                task = asyncio.create_task(self._score_audio(tail, event))
                self._acoustic_tasks.add(task)
                task.add_done_callback(self._acoustic_tasks.discard)
        return True

    async def _score_audio(self, tail: acoustic.AudioTail, event: acoustic.Silence) -> None:
        model = self._acoustic
        if model is None:
            return
        try:
            score = await asyncio.to_thread(model.score, event.audio)
        except Exception:
            # the predictor gives up on the request after two steps
            logger.exception("Gradium acoustic model failed")
            return
        if tail is self._tail and model is self._acoustic:
            self._machine.on_acoustic(score, event.time)

    async def _recv_loop(self, ws: aiohttp.ClientWebSocketResponse, conn: _Connection) -> None:
        monitor = utils.aio.WebSocketMonitor(
            ws, liveness_timeout=self._conn_options.liveness_timeout
        )
        while True:
            msg = await monitor.receive()
            if msg.type in (
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
            ):
                if conn.closing and ws.close_code in _NORMAL_CLOSE_CODES:
                    return
                # The words received so far are emitted by `_run` whatever ended the
                # connection; an abnormal close while draining lost the ones the server
                # still held, so it is an error like any other.
                raise _close_error(
                    "Gradium connection closed while draining"
                    if conn.closing
                    else "Gradium connection closed unexpectedly",
                    code=ws.close_code,
                    body=f"{msg.data=} {msg.extra=}",
                    reason=msg.extra,
                )
            if msg.type == aiohttp.WSMsgType.ERROR:
                raise APIConnectionError("Gradium connection lost") from ws.exception()
            if msg.type != aiohttp.WSMsgType.TEXT:
                logger.warning("unexpected Gradium message type %s", msg.type)
                continue

            try:
                data = json.loads(msg.data)
                if not isinstance(data, dict):
                    raise ValueError("not a JSON object")
                sig = signals.parse(data)
            except ValueError as e:  # json.JSONDecodeError is a ValueError
                self._log_malformed(e)
                continue
            if sig is None:
                continue

            if isinstance(sig, signals.ServerLog):
                log_server_message(data)
                continue
            if isinstance(sig, signals.Ready):
                self._request_id = sig.request_id
                self._server_ready = sig
                await self._install_scorer(sig)

            if conn.closing and isinstance(sig, signals.Step):
                # Draining can still return buffered steps. Keep collecting words,
                # but stop making turn decisions that could send a new flush.
                self._mark_provider_progress()
                continue

            if not isinstance(sig, (signals.EndOfStream, signals.ServerError)):
                # the connection's end is handled once, by `_run`, which knows whether the
                # user's turn continues on another connection
                await self._apply(ws, self._machine.on_signal(sig))
                if self._pending_scorer is not None:
                    self._install_pending_scorer()

            if isinstance(sig, (signals.Step, signals.Word, signals.WordEnd, signals.Flushed)):
                self._mark_provider_progress()
            elif isinstance(sig, signals.EndOfStream):
                if conn.closing:
                    return
                # A duration limit, for instance. Raise so the base class reconnects.
                raise APIStatusError(
                    "Gradium ended the session while input was still open",
                    status_code=ws.close_code or -1,
                    body=data,
                )
            elif isinstance(sig, signals.ServerError):
                raise _close_error(
                    f"Gradium returned error: {sig.message}", code=sig.code, body=sig.raw
                )

    def _log_malformed(self, error: ValueError) -> None:
        # one warning per stream: a server bug would otherwise log 12 times a second
        if not self._malformed_logged:
            self._malformed_logged = True
            logger.warning("skipping malformed Gradium message: %s", error)
        else:
            logger.debug("skipping malformed Gradium message: %s", error)

    # actions

    async def _apply(self, ws: aiohttp.ClientWebSocketResponse, actions: Sequence[Action]) -> None:
        for action in actions:
            if isinstance(action, SendFlush):
                # a failed write surfaces as the close the receive loop reads next
                await _send(ws, {"type": "flush", "flush_id": action.flush_id})
            else:
                self._emit((action,))

    def _emit(self, actions: Sequence[Action]) -> None:
        offset = self.start_time_offset
        hint = self._connection_language
        language = LanguageCode("" if hint == ANY_LANGUAGE else hint)
        for action in actions:
            if isinstance(action, StartOfSpeech):
                event = stt.SpeechEvent(
                    type=stt.SpeechEventType.START_OF_SPEECH, request_id=self._request_id
                )
            elif isinstance(action, SendFlush):
                raise AssertionError("finalize must not send a flush")
            else:
                event = stt.SpeechEvent(
                    type=_EVENT_TYPES[type(action)],
                    request_id=self._request_id,
                    alternatives=[
                        stt.SpeechData(
                            language=language,
                            text=action.text,
                            start_time=action.start_time + offset,
                            end_time=action.end_time + offset,
                        )
                    ],
                )
            with contextlib.suppress(utils.aio.ChanClosed):
                self._event_ch.send_nowait(event)


def _with_overrides(
    weights: AnticipationWeights, overrides: Mapping[str, Any]
) -> AnticipationWeights:
    if not overrides:
        return weights
    try:
        knobs = dataclasses.replace(weights.knobs, **overrides)
    except TypeError as e:  # an unknown knob
        raise ValueError(f"unknown anticipation knobs: {e}") from e
    return dataclasses.replace(weights, knobs=knobs)


def _load_scorer(
    weights: str | Path, language: str, model: str, delay_in_frames: int
) -> tuple[Scorer, acoustic.AcousticModel | None]:
    """The scorer for the connection, with its acoustic model when it has one that runs.

    Without the model (the `acoustic` extra not installed, or a file that fails to load),
    the weight set scores with its format 1 trees and presets, as before the acoustic
    model existed.
    """
    scorer = load_scorer(
        weights, language=language, model=model, delay_in_frames=delay_in_frames, acoustic=True
    )
    if not isinstance(scorer, LearnedScorer) or scorer.acoustic is None:
        return scorer, None
    acoustic_model = acoustic.load_model(scorer.acoustic)
    if acoustic_model is None:
        return LearnedScorer(scorer.weights), None
    return scorer, acoustic_model


_EVENT_TYPES: dict[type[Action], stt.SpeechEventType] = {
    Interim: stt.SpeechEventType.INTERIM_TRANSCRIPT,
    Preflight: stt.SpeechEventType.PREFLIGHT_TRANSCRIPT,
    Final: stt.SpeechEventType.FINAL_TRANSCRIPT,
    EndOfSpeech: stt.SpeechEventType.END_OF_SPEECH,
}


async def _send(ws: aiohttp.ClientWebSocketResponse, payload: dict[str, Any]) -> bool:
    """Send one JSON message; False when the socket is already closing."""
    try:
        await ws.send_str(json.dumps(payload))
    except (aiohttp.ClientError, ConnectionError):
        return False
    return True


async def _send_audio(ws: aiohttp.ClientWebSocketResponse, frames: list[rtc.AudioFrame]) -> bool:
    for frame in frames:
        audio = base64.b64encode(frame.data).decode("ascii")
        if not await _send(ws, {"type": "audio", "audio": audio}):
            return False
    return True
