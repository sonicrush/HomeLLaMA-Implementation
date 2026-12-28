"""HomeLLaMA Module 1: Voice Recognition and User Identification.

Offline speech-to-text (sherpa-onnx) + speaker identification (ECAPA-TDNN
via SpeechBrain), returning the standardised ``UserSession``.

This package is intentionally the ONLY thing other HomeLLaMA modules import::

    from voice_recognition import (
        VoiceRecognition,      # facade: audio -> UserSession
        UserSession,           # the shared data structure (the contract)
        SpeakerMatch,
        SpeechToText,          # standalone STT class
        SpeakerIdentifier,     # standalone speaker-ID class
        VoiceRecognitionConfig,
        ...exceptions...,
    )

Quick start::

    vr = VoiceRecognition()                         # models from ./models
    session = vr.recognize_file("command.wav")      # -> UserSession
    print(session.user_id, session.transcript)

    vr.register_user_from_file("alice", "alice.wav")  # enroll a speaker
    session = vr.recognize_file("command.wav")        # now identifies alice

Design summary (why the package is split like this)
---------------------------------------------------
``exceptions.py``   typed errors the Interaction Manager can branch on
``data_types.py``    UserSession / SpeakerMatch -- the shared contract
``config.py``        plain dataclasses + JSON config
``audio_utils.py``  load / resample / VAD / quality gates (numpy only)
``stt.py``          SpeechToText  -- ASR wrapper  (lazy sherpa-onnx import)
``speaker_id.py``   SpeakerIdentifier -- embeddings + local DB (lazy torch)
``pipeline.py``     VoiceRecognition facade -> UserSession

The two model wrappers never import each other; the facade is the only place
they meet. That is what keeps them independently testable and replaceable
(project requirement: "loosely coupled ... reusable and replaceable").
"""

import logging

__version__ = "1.0.0"

from .config import (          # noqa: F401
    ASR_MODEL_TYPES,
    AudioConfig,
    SpeakerIDConfig,
    STTConfig,
    VoiceRecognitionConfig,
)
from .data_types import SpeakerMatch, UserSession  # noqa: F401
from .exceptions import (      # noqa: F401
    AudioInputError,
    ConfigError,
    ModelNotAvailableError,
    NoSpeechDetectedError,
    SpeakerEnrollmentError,
    TooNoisyError,
    TooShortForIdentificationError,
    VoiceRecognitionError,
)
from .pipeline import VoiceRecognition  # noqa: F401
from .speaker_id import SpeakerIdentifier  # noqa: F401
from .stt import SpeechToText  # noqa: F401

__all__ = [
    # facade + contract
    "VoiceRecognition",
    "UserSession",
    "SpeakerMatch",
    # standalone classes
    "SpeechToText",
    "SpeakerIdentifier",
    # configuration
    "VoiceRecognitionConfig",
    "STTConfig",
    "SpeakerIDConfig",
    "AudioConfig",
    "ASR_MODEL_TYPES",
    # errors
    "VoiceRecognitionError",
    "AudioInputError",
    "NoSpeechDetectedError",
    "TooNoisyError",
    "TooShortForIdentificationError",
    "SpeakerEnrollmentError",
    "ModelNotAvailableError",
    "ConfigError",
    "__version__",
]

# Default logging config is left to the application; the demo calls
# logging.basicConfig(level=logging.INFO). Third-party model loggers
# (speechbrain) stay quiet unless the app opts in.
_ = logging.getLogger("voice_recognition")
