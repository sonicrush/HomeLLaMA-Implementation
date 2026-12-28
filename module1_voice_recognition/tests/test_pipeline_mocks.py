"""Unit tests for the pipeline + speaker logic with MOCKED model backends.

Per the project implementation strategy ("create unit tests and mock
implementations for dependencies that are not yet available"), these tests
run on a machine without sherpa-onnx, torch or SpeechBrain installed:

* ``FakeSTT`` / ``FakeSpeakerIdentifier`` implement exactly the duck-typed
  surface :class:`VoiceRecognition` actually uses. That implicit surface
  IS the module's replacement contract -- swap in any ASR/speaker engine
  that provides these four methods and the facade keeps working.
* The real :class:`SpeakerIdentifier` is tested with an injected
  ``embedding_fn`` (its official test hook): matching, thresholding,
  persistence and user management all execute for real, only the neural
  embedding is faked.

Run:  python -m pytest tests/test_pipeline_mocks.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_recognition import (                     # noqa: E402
    NoSpeechDetectedError,
    SpeakerEnrollmentError,
    SpeakerIdentifier,
    TooNoisyError,
    TooShortForIdentificationError,
    UserSession,
    VoiceRecognition,
)
from voice_recognition.data_types import SpeakerMatch  # noqa: E402

SR = 16000
RNG = np.random.default_rng(7)


# `speech_like` lives in the test helper of test_audio_utils; import it
# properly without relying on that side-effect import.
def _speech_like(seconds: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    gate = (np.sin(2 * np.pi * 4.0 * t) > -0.2).astype(np.float32)
    return (rng.normal(0, 0.25, len(t)).astype(np.float32) * gate).astype(np.float32)


# ---------------------------------------------------------------------------
# Fake backends (the duck-typed replacement contract)
# ---------------------------------------------------------------------------

class FakeSTT:
    """Returns a fixed transcript; records how often it was really called."""

    def __init__(self, transcript: str = "turn on the bedroom lights"):
        self.transcript = transcript
        self.calls = 0

    model_name = "fake-stt:test"

    def transcribe(self, audio, sample_rate: int = SR) -> str:
        self.calls += 1
        return self.transcript


class FakeSpeakerIdentifier:
    """Canned match results; no model, no disk."""

    def __init__(self, match: SpeakerMatch):
        self.match = match
        self.identify_calls = 0
        self._users = ["alice", "bob"]

    model_name = "fake-speaker:test"
    config = type("C", (), {"threshold": 0.55})()

    def identify(self, audio, sample_rate: int = SR) -> SpeakerMatch:
        self.identify_calls += 1
        return self.match

    def enroll(self, user_id, audio, sample_rate: int = SR):
        return {"user_id": user_id, "num_embeddings": 1}

    def list_users(self):
        return list(self._users)

    def delete_user(self, user_id):
        return self._users.remove(user_id) is None if user_id in self._users else False


def known_match(user_id="alice", score=0.72) -> SpeakerMatch:
    return SpeakerMatch(user_id=user_id, score=score, threshold=0.55,
                        is_known=True, scores={user_id: score}, num_enrolled_users=2)


def unknown_match(score=0.31) -> SpeakerMatch:
    return SpeakerMatch(user_id=None, score=score, threshold=0.55,
                        is_known=False, scores={"alice": score}, num_enrolled_users=2)


# ---------------------------------------------------------------------------
# Pipeline wiring
# ---------------------------------------------------------------------------

class TestVoiceRecognitionFacade:
    def test_recognize_returns_full_user_session(self):
        vr = VoiceRecognition(stt=FakeSTT(), speaker_id=FakeSpeakerIdentifier(known_match()))
        session = vr.recognize(_speech_like(2.0))
        assert isinstance(session, UserSession)
        assert session.transcript == "turn on the bedroom lights"
        assert session.user_id == "alice"
        assert session.is_known_speaker is True
        assert session.speaker_confidence == pytest.approx(0.72)
        assert session.duration_seconds == pytest.approx(2.0, abs=0.1)
        assert session.speech_seconds > 1.0
        assert session.processing_seconds >= 0.0
        assert session.asr_model == "fake-stt:test"
        assert session.speaker_model == "fake-speaker:test"
        assert session.timestamp

    def test_unknown_speaker_flow(self):
        vr = VoiceRecognition(stt=FakeSTT(), speaker_id=FakeSpeakerIdentifier(unknown_match()))
        session = vr.recognize(_speech_like(2.0))
        assert session.user_id is None
        assert session.is_known_speaker is False
        assert session.speaker_confidence == pytest.approx(0.31)

    def test_session_json_roundtrip(self):
        vr = VoiceRecognition(stt=FakeSTT(), speaker_id=FakeSpeakerIdentifier(known_match()))
        session = vr.recognize(_speech_like(2.0))
        d = json.loads(json.dumps(session.to_dict()))
        # to_dict() rounds diagnostic floats for readability, so compare the
        # serialised form (what downstream modules actually receive).
        assert UserSession.from_dict(d).to_dict() == session.to_dict()

    def test_models_not_called_on_bad_audio(self):
        """Empty/noisy audio must fail BEFORE any (slow) model inference."""
        stt, sid = FakeSTT(), FakeSpeakerIdentifier(known_match())
        vr = VoiceRecognition(stt=stt, speaker_id=sid)
        with pytest.raises(NoSpeechDetectedError):
            vr.recognize(np.zeros(SR, dtype=np.float32))
        with pytest.raises(TooNoisyError):
            vr.recognize(RNG.normal(0, 0.1, 3 * SR).astype(np.float32))
        assert stt.calls == 0 and sid.identify_calls == 0

    def test_speaker_id_degrades_on_too_short_audio(self):
        """A 0.4s 'yes' is transcribed but the speaker is unknown."""
        class ShortId(FakeSpeakerIdentifier):
            def identify(self, audio, sample_rate=SR):
                raise TooShortForIdentificationError("too short for embedding")

        vr = VoiceRecognition(stt=FakeSTT("yes"), speaker_id=ShortId(unknown_match()))
        session = vr.recognize(_speech_like(0.4))
        assert session.transcript == "yes"
        assert session.is_known_speaker is False and session.user_id is None

    def test_stt_only_mode(self):
        vr = VoiceRecognition(stt=FakeSTT(), speaker_id=None)
        session = vr.recognize(_speech_like(1.5))
        assert session.user_id is None and session.speaker_model == ""

    def test_speaker_only_mode(self):
        vr = VoiceRecognition(stt=None, speaker_id=FakeSpeakerIdentifier(known_match()))
        session = vr.recognize(_speech_like(1.5))
        assert session.transcript == ""
        assert session.user_id == "alice"

    def test_both_disabled_rejected(self):
        with pytest.raises(Exception):
            VoiceRecognition(stt=None, speaker_id=None)


# ---------------------------------------------------------------------------
# Real SpeakerIdentifier logic, fake embeddings
# ---------------------------------------------------------------------------

class TestSpeakerIdentifierLogic:
    """Embedding-free test of matching / threshold / persistence."""

    @pytest.fixture()
    def sid(self, tmp_path):
        def embedding_fn(samples, sr):
            # Deterministic fake voiceprint driven by the sign of the mean:
            # 'alice' test clips are produced with positive bias, 'bob' negative.
            bias = float(np.mean(samples)) * 1000.0
            v = np.zeros(8, dtype=np.float32)
            v[0] = 1.0                     # unit norm base
            v[1] = np.clip(bias, -1.0, 1.0)
            return v

        return SpeakerIdentifier(
            config={"db_path": str(tmp_path / "db.json"), "threshold": 0.5,
                    "min_enroll_speech_seconds": 0.5,
                    "min_identify_speech_seconds": 0.3},
            embedding_fn=embedding_fn,
        )

    @staticmethod
    def _clip(bias: float, seconds: float = 1.0) -> np.ndarray:
        x = _speech_like(seconds) + bias
        return x.astype(np.float32)

    def test_enroll_and_identify_same_user(self, sid):
        sid.enroll("alice", self._clip(0.01))
        match = sid.identify(self._clip(0.01, 2.0))
        assert match.is_known and match.user_id == "alice"
        assert match.score > 0.99

    def test_different_speaker_not_matched(self, sid):
        sid.enroll("alice", self._clip(0.01))
        match = sid.identify(self._clip(-0.01))
        assert not match.is_known and match.user_id is None
        assert match.scores["alice"] < sid.config.threshold

    def test_no_users_returns_unknown(self, sid):
        match = sid.identify(self._clip(0.01))
        assert not match.is_known
        assert match.num_enrolled_users == 0

    def test_max_over_multiple_enrollments(self, sid):
        sid.enroll("alice", self._clip(0.005))
        sid.enroll("alice", self._clip(0.01))
        assert sid.num_embeddings("alice") == 2
        match = sid.identify(self._clip(0.01))
        assert match.user_id == "alice"

    def test_delete_and_list(self, sid):
        sid.enroll("alice", self._clip(0.01))
        sid.enroll("bob", self._clip(-0.01))
        assert sid.list_users() == ["alice", "bob"]
        assert sid.delete_user("alice") is True
        assert sid.delete_user("alice") is False
        assert sid.list_users() == ["bob"]

    def test_db_persists_across_instances(self, sid, tmp_path):
        sid.enroll("alice", self._clip(0.01))
        sid2 = SpeakerIdentifier(
            config={"db_path": str(tmp_path / "db.json"), "threshold": 0.5},
            embedding_fn=lambda s, r: np.clip(np.array([1.0, np.mean(s) * 1000]), -1, 1),
        )
        assert "alice" in sid2.list_users()
        assert sid2.num_embeddings("alice") == 1

    def test_pruning_of_old_embeddings(self, sid):
        sid.config.max_embeddings_per_user = 3
        sid.enroll("alice", self._clip(0.01))
        for i in range(4):
            info = sid.enroll("alice", self._clip(0.01))
        assert info["num_embeddings"] == 3
        assert sid.num_embeddings("alice") == 3

    def test_invalid_user_ids_rejected(self, sid):
        for bad in ("", "has space", "a" * 65, "../etc/passwd", "x;drop"):
            with pytest.raises(SpeakerEnrollmentError):
                sid.enroll(bad, self._clip(0.01))

    def test_enrollment_needs_enough_speech(self, sid):
        with pytest.raises(SpeakerEnrollmentError):
            sid.enroll("alice", self._clip(0.01, seconds=0.2))

    def test_delete_all(self, sid):
        sid.enroll("alice", self._clip(0.01))
        assert sid.delete_all_users() == 1
        assert sid.list_users() == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
