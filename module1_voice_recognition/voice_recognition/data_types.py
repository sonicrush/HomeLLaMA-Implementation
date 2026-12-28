"""Shared data structures -- the integration contract of Module 1.

According to the HomeLLaMA module plan:

    "VoiceRecognition returns a UserSession."

That sentence is the whole contract. Other modules (Interaction Manager,
User Preference Learning, the SLM, Evaluation) should depend **only** on the
classes in this file (plus the public API re-exported from
``voice_recognition/__init__.py``), never on the internals of the STT or
speaker-recognition classes. This keeps Module 1 replaceable.

Design notes
------------
* Plain ``dataclasses`` with JSON-serialisable fields: no third-party
  serialisation library, no custom ``__reduce__`` magic, works with
  ``json.dumps`` after a one-line ``to_dict()``. A university team should be
  able to read every field in a debugger.
* ``UserSession.user_id is None`` + ``is_known_speaker == False`` is the
  standardised way to express "the speaker could not be identified". Modules
  5 and 7 branch on ``user_id``; when it is ``None`` they should treat the
  command as coming from a guest (e.g. ask for identity confirmation before
  touching personalised profiles).
* Diagnostics (``snr_db``, ``speech_seconds``, ``processing_seconds``,
  ``asr_model``) are included deliberately: the Evaluation module (Module 8)
  needs latency and provenance numbers to reproduce the paper's benchmark
  tables without re-instrumenting this module.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _now_iso() -> str:
    """Local time, second precision, ISO-8601 (e.g. ``2026-12-20T14:03:59``)."""
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Speaker match (result of SpeakerIdentifier.identify)
# ---------------------------------------------------------------------------

@dataclass
class SpeakerMatch:
    """Outcome of comparing one voice sample against all enrolled speakers.

    Attributes
    ----------
    user_id:
        The best-matching enrolled user id, or ``None`` when the best score
        stayed below ``threshold`` (unknown speaker) or when no user is
        enrolled at all.
    score:
        Cosine similarity in ``[-1.0, 1.0]`` between the query embedding and
        the closest enrolled embedding of that user.
    threshold:
        The decision threshold that was applied (from the config), reported
        back so callers can audit the decision.
    is_known:
        ``True`` iff ``score >= threshold``. Convenience flag so callers do
        not have to re-derive it.
    scores:
        Per-user best score, best first. Useful for calibrating the
        threshold on your own recordings (see README section 6).
    num_enrolled_users:
        How many users are currently enrolled (0 => guest-only database).
    """

    user_id: Optional[str] = None
    score: float = 0.0
    threshold: float = 0.0
    is_known: bool = False
    scores: Dict[str, float] = field(default_factory=dict)
    num_enrolled_users: int = 0

    @property
    def label(self) -> str:
        return self.user_id if self.is_known else "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "score": round(self.score, 4),
            "threshold": round(self.threshold, 4),
            "is_known": self.is_known,
            "scores": {u: round(s, 4) for u, s in self.scores.items()},
            "num_enrolled_users": self.num_enrolled_users,
        }


# ---------------------------------------------------------------------------
# UserSession (the standardised output of Module 1)
# ---------------------------------------------------------------------------

@dataclass
class UserSession:
    """Standardised result of one recognition pass: *who* said *what*.

    This is the object the rest of the HomeLLaMA system consumes. Example
    from Module 5::

        session = vr.recognize_file("command.wav")
        if session.is_known_speaker:
            profiles = preference_learning.retrieve(session.user_id)
        action_plan = model.plan(session.transcript, profiles, devices)
    """

    #: Recognised command text, already preprocessed (trimmed whitespace).
    #: Empty string only possible in speaker-only mode (STT disabled).
    transcript: str = ""

    #: Identified user id, or None if the speaker is unknown / not enrolled.
    user_id: Optional[str] = None

    #: False when speaker identification is disabled, failed, or below
    #: threshold. ``user_id is None`` whenever this is False.
    is_known_speaker: bool = False

    #: Cosine similarity of the winning speaker embedding (0.0 if unknown).
    speaker_confidence: float = 0.0

    #: ISO-8601 local timestamp of when the recognition finished.
    timestamp: str = field(default_factory=_now_iso)

    # --- diagnostics (used by Module 8: Evaluation and Benchmarking) ---

    #: Length of the (trimmed) audio clip that was actually processed.
    duration_seconds: float = 0.0
    #: Amount of speech (not silence/noise) detected inside the clip.
    speech_seconds: float = 0.0
    #: Estimated signal-to-noise ratio of the clip (dB, energy-based proxy).
    snr_db: float = 0.0
    #: Wall-clock time the whole recognition pass took (seconds).
    processing_seconds: float = 0.0
    #: Model provenance, e.g. "transducer:zipformer-small-en".
    asr_model: str = ""
    #: Model provenance, e.g. "ecapa-tdnn:spkrec-ecapa-voxceleb".
    speaker_model: str = ""

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        """JSON-serialisable representation (also handy for logging)."""
        return {
            "transcript": self.transcript,
            "user_id": self.user_id,
            "is_known_speaker": self.is_known_speaker,
            "speaker_confidence": round(self.speaker_confidence, 4),
            "timestamp": self.timestamp,
            "duration_seconds": round(self.duration_seconds, 3),
            "speech_seconds": round(self.speech_seconds, 3),
            "snr_db": round(self.snr_db, 1),
            "processing_seconds": round(self.processing_seconds, 3),
            "asr_model": self.asr_model,
            "speaker_model": self.speaker_model,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "UserSession":
        known = {f for f in cls.__dataclass_fields__}  # forward unknown keys
        return cls(**{k: v for k, v in d.items() if k in known})

    # ------------------------------------------------------------------ #
    @property
    def user_label(self) -> str:
        return self.user_id if self.is_known_speaker else "unknown"

    def __str__(self) -> str:
        lines = [
            "UserSession",
            f"  user       : {self.user_label}"
            + (f"  (cosine={self.speaker_confidence:.3f})" if self.is_known_speaker else ""),
            f"  command    : \"{self.transcript}\"",
            f"  timestamp  : {self.timestamp}",
            f"  audio      : {self.duration_seconds:.1f}s clip, "
            f"{self.speech_seconds:.1f}s speech, SNR {self.snr_db:.0f} dB",
            f"  latency    : {self.processing_seconds:.2f}s  "
            f"(ASR: {self.asr_model or 'off'}, speaker: {self.speaker_model or 'off'})",
        ]
        return "\n".join(lines)


def user_sessions_summary(sessions: List[UserSession]) -> str:
    """Small helper for logs/reports: one line per session."""
    return "\n".join(
        f"[{s.timestamp}] {s.user_label:>8}: \"{s.transcript}\""
        f"  ({s.processing_seconds:.2f}s)" for s in sessions
    )
