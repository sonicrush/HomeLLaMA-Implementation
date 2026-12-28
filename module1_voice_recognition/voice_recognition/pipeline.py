"""The :class:`VoiceRecognition` facade: one audio clip -> one UserSession.

Term paper: Section IV-C (Fig. 4).

This is the class the rest of the HomeLLaMA system is allowed to know about.
It composes the two independent model wrappers (:class:`SpeechToText`,
:class:`SpeakerIdentifier`) and implements the Module-1 responsibility from
the project plan:

    "Convert spoken commands into text ... identify the speaker ... and
     return a standardized user session containing the user ID and the
     recognized command."

Workflow of one :meth:`VoiceRecognition.recognize` call::

    audio (any rate / channels)  -- or-->  WAV/FLAC file
        |
        v
    prepare_audio()          mono -> 16 kHz -> trim silence -> VAD stats
        |
        v
    validate_prepared()      raises NoSpeech / TooNoisy errors
        |
        +--> SpeechToText.transcribe()      -> "turn on the lights"
        |
        +--> SpeakerIdentifier.identify()   -> SpeakerMatch("alice", 0.71)
        |         (TooShortForIdentificationError degrades to unknown;
        |          short commands are still transcribed)
        v
    UserSession(transcript=..., user_id=..., is_known_speaker=...)

Integration notes for the other module teams
---------------------------------------------
* Dependency injection: ``stt=`` / ``speaker_id=`` accept ready-made
  instances (including *mocks* -- this is how the unit tests run without
  torch or sherpa-onnx installed) or ``None`` to disable that capability.
  ``speaker_id=None`` gives an STT-only assistant (every session is a
  guest); ``stt=None`` gives a speaker-verification-only service.
* The facade does not know about Modules 3-8; it only emits the
  :class:`~voice_recognition.data_types.UserSession` data structure agreed
  in the project plan.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Union

from .audio_utils import AudioLike, load_audio, prepare_audio, validate_prepared
from .config import VoiceRecognitionConfig
from .data_types import SpeakerMatch, UserSession
from .exceptions import (
    ConfigError,
    TooShortForIdentificationError,
)
from .speaker_id import SpeakerIdentifier
from .stt import SpeechToText

logger = logging.getLogger("voice_recognition.pipeline")

#: Sentinel for "build the real thing from config" (vs None = disabled).
AUTO = "auto"
Component = Union[str, object, None]


def _resolve_component(value: Component, builder, name: str):
    if value is AUTO or value == "auto":
        return builder()
    if value is None:
        return None
    return value  # a pre-built instance (or a mock in tests)


class VoiceRecognition:
    """Public entry point of HomeLLaMA Module 1.

    Example -- how Module 5 (Interaction Manager) will use it::

        vr = VoiceRecognition()                    # loads both models
        session = vr.recognize_file("command.wav")  # -> UserSession
        if session.is_known_speaker:
            prefs = user_profiles.get(session.user_id)
        plan = model.plan(session.transcript, prefs, devices)
    """

    def __init__(
        self,
        config: Optional[VoiceRecognitionConfig] = None,
        stt: Component = AUTO,
        speaker_id: Component = AUTO,
    ):
        self.config = (
            config if isinstance(config, VoiceRecognitionConfig)
            else VoiceRecognitionConfig.from_dict(config or {})
        )
        self._stt = _resolve_component(
            stt,
            lambda: SpeechToText(self.config.stt, self.config.audio),
            "stt",
        )
        self._speaker_id = _resolve_component(
            speaker_id,
            lambda: SpeakerIdentifier(self.config.speaker_id, self.config.audio),
            "speaker_id",
        )
        if self._stt is None and self._speaker_id is None:
            raise ConfigError(
                "VoiceRecognition needs at least one capability: pass "
                "stt=None to disable transcription, speaker_id=None to "
                "disable identification -- not both."
            )
        logger.info(
            "VoiceRecognition ready (stt=%s, speaker_id=%s)",
            "on" if self._stt else "off",
            "on" if self._speaker_id else "off",
        )

    # ------------------------------------------------------------------ #
    # Introspection (useful for Evaluation, Module 8)
    # ------------------------------------------------------------------ #
    @property
    def stt(self) -> Optional[SpeechToText]:
        return self._stt

    @property
    def speaker_id(self) -> Optional[SpeakerIdentifier]:
        return self._speaker_id

    # ------------------------------------------------------------------ #
    # Main API
    # ------------------------------------------------------------------ #
    def recognize(
        self,
        audio: AudioLike,
        sample_rate: int = 16000,
    ) -> UserSession:
        """Transcribe a clip and identify its speaker in one pass.

        Raises the typed audio errors (:class:`NoSpeechDetectedError`,
        :class:`TooNoisyError`, :class:`AudioInputError`) -- those are the
        "handle noisy/empty audio" failures the module spec requires.
        """
        t0 = time.perf_counter()
        prepared = prepare_audio(audio, sample_rate, self.config.audio)
        validate_prepared(prepared, self.config.audio)

        # --- speech to text ------------------------------------------------- #
        transcript = ""
        if self._stt is not None:
            transcript = self._stt.transcribe(prepared, self.config.audio.sample_rate)

        # --- speaker identification ----------------------------------------- #
        match: Optional[SpeakerMatch] = None
        if self._speaker_id is not None:
            try:
                match = self._speaker_id.identify(
                    prepared, self.config.audio.sample_rate
                )
            except TooShortForIdentificationError as e:
                # The command is still valuable even if we cannot tell who
                # spoke: degrade to "unknown" instead of failing everything.
                logger.warning("Speaker degraded to unknown: %s", e)
                match = SpeakerMatch(
                    user_id=None,
                    score=0.0,
                    threshold=getattr(self._speaker_id.config, "threshold", 0.0),
                    is_known=False,
                    scores={},
                    num_enrolled_users=len(self._speaker_id.list_users()),
                )

        elapsed = time.perf_counter() - t0
        session = UserSession(
            transcript=transcript,
            user_id=match.user_id if match else None,
            is_known_speaker=match.is_known if match else False,
            speaker_confidence=match.score if match else 0.0,
            duration_seconds=prepared.duration_seconds,
            speech_seconds=prepared.speech_seconds,
            snr_db=prepared.snr_db,
            processing_seconds=elapsed,
            asr_model=self._stt.model_name if self._stt else "",
            speaker_model=(
                self._speaker_id.model_name
                if self._speaker_id and hasattr(self._speaker_id, "model_name")
                else ""
            ),
        )
        logger.debug("recognize() finished: %s", session.to_dict())
        return session

    def recognize_file(self, wav_path: str) -> UserSession:
        """Convenience: recognise from an audio file (WAV/FLAC/OGG/...)."""
        samples, sr = load_audio(wav_path)
        return self.recognize(samples, sr)

    # ------------------------------------------------------------------ #
    # Single-capability helpers
    # ------------------------------------------------------------------ #
    def transcribe_only(self, audio: AudioLike, sample_rate: int = 16000) -> str:
        """Just the ASR part (used when the speaker model is disabled)."""
        if self._stt is None:
            raise ConfigError("Transcription is disabled (stt=None).")
        prepared = prepare_audio(audio, sample_rate, self.config.audio)
        validate_prepared(prepared, self.config.audio)
        return self._stt.transcribe(prepared, self.config.audio.sample_rate)

    def identify_only(self, audio: AudioLike, sample_rate: int = 16000) -> SpeakerMatch:
        """Just the speaker part; *does* raise TooShortForIdentificationError.

        Unlike the full recognize(), an explicit speaker query deserves an
        explicit failure when there is not enough speech to answer it.
        """
        if self._speaker_id is None:
            raise ConfigError("Speaker identification is disabled (speaker_id=None).")
        prepared = prepare_audio(audio, sample_rate, self.config.audio)
        validate_prepared(prepared, self.config.audio)
        return self._speaker_id.identify(prepared, self.config.audio.sample_rate)

    # ------------------------------------------------------------------ #
    # Speaker management (delegated to SpeakerIdentifier)
    # ------------------------------------------------------------------ #
    def register_user(
        self, user_id: str, audio: AudioLike, sample_rate: int = 16000
    ) -> Dict:
        """Enroll one voice sample (call repeatedly to add more samples)."""
        if self._speaker_id is None:
            raise ConfigError("Speaker identification is disabled (speaker_id=None).")
        prepared = prepare_audio(audio, sample_rate, self.config.audio)
        return self._speaker_id.enroll(
            user_id, prepared, self.config.audio.sample_rate
        )

    def register_user_from_file(self, user_id: str, wav_path: str) -> Dict:
        samples, sr = load_audio(wav_path)
        return self.register_user(user_id, samples, sr)

    def remove_user(self, user_id: str) -> bool:
        if self._speaker_id is None:
            raise ConfigError("Speaker identification is disabled (speaker_id=None).")
        return self._speaker_id.delete_user(user_id)

    def remove_all_users(self) -> int:
        if self._speaker_id is None:
            raise ConfigError("Speaker identification is disabled (speaker_id=None).")
        return self._speaker_id.delete_all_users()

    def list_users(self) -> List[str]:
        if self._speaker_id is None:
            return []
        return self._speaker_id.list_users()
