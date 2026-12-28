"""Exception hierarchy for the voice_recognition package (HomeLLaMA Module 1).

Every error raised by this module derives from :class:`VoiceRecognitionError`,
so client code can either catch the whole family with a single ``except`` or
handle specific failure modes granularly. This is deliberate: the Interaction
Manager (Module 5) needs to distinguish "no speech detected" from "audio too
noisy" to give the user useful feedback, while a batch script may only care
that "something went wrong".
"""

from __future__ import annotations


class VoiceRecognitionError(Exception):
    """Base class for all errors raised by this package."""


class ConfigError(VoiceRecognitionError):
    """Invalid configuration (unknown keys, bad values, conflicting options)."""


class ModelNotAvailableError(VoiceRecognitionError):
    """A pretrained model is missing on disk or could not be loaded.

    The error message always tells the user which file was expected and
    points to ``scripts/download_models.py``. This keeps the "works on a
    fresh clone" experience friendly for the rest of the team.
    """


class AudioInputError(VoiceRecognitionError):
    """The audio itself is unusable: empty, unreadable, wrong format, too long."""


class NoSpeechDetectedError(AudioInputError):
    """No (or almost no) speech found in the audio.

    Raised when the signal is near-digital silence, when the speech portion
    is shorter than the configured minimum, or when the ASR model decoded no
    words at all.
    """


class TooNoisyError(AudioInputError):
    """Speech, if any, is buried under noise (SNR below the configured floor).

    Only raised when ``AudioConfig.reject_noisy`` is True; otherwise the
    audio is processed with a warning.
    """


class SpeakerEnrollmentError(VoiceRecognitionError):
    """Voice enrollment failed (invalid user id, not enough speech, ...)."""


class TooShortForIdentificationError(NoSpeechDetectedError):
    """Enough audio for ASR, but not enough *speech* for a reliable embedding.

    Subclass of :class:`NoSpeechDetectedError`. The pipeline catches this one
    specifically and degrades the speaker result to "unknown" instead of
    failing the whole recognition, because a short command is still useful
    even if we cannot tell who said it.
    """
