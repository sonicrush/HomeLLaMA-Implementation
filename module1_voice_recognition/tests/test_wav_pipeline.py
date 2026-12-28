#!/usr/bin/env python3
"""WAV-file test for Module 1 -- the real end-to-end path.

Two ways to use this file:

1. Command-line tool (works with any WAV/FLAC files you have)::

     # transcribe + identify (uses enrolled users if any)
     python tests/test_wav_pipeline.py clip1.wav clip2.wav

     # enroll speakers first (repeat per user; 2+ files per user is best)
     python tests/test_wav_pipeline.py --enroll alice a1.wav a3.wav
     python tests/test_wav_pipeline.py --enroll bob   b1.wav b2.wav

     # then recognise: each clip gets a full UserSession
     python tests/test_wav_pipeline.py tests/data/speakerA_utt2.wav

     # error-path check: a silent or noise-only file is rejected cleanly
     python tests/test_wav_pipeline.py --selftest-bad-files

2. Pytest integration tests (skipped automatically when the pretrained
   models are not on disk)::

     python -m pytest tests/test_wav_pipeline.py -v

Bundled fixtures (tests/data/): two synthetic TTS "speakers" (A = voice
"jam", B = voice "kazi") with three/two utterances of smart-home commands,
plus the classic JFK recording at 44.1 kHz stereo (exercises resampling).

Model files: this script looks for models in $HOMELLAMA_MODELS_DIR or
./models -- download them with scripts/download_models.py first.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from voice_recognition import (                        # noqa: E402
    NoSpeechDetectedError,
    TooNoisyError,
    UserSession,
    VoiceRecognition,
    VoiceRecognitionConfig,
    VoiceRecognitionError,
)
from voice_recognition.audio_utils import load_audio   # noqa: E402

DATA_DIR = Path(__file__).parent / "data"

# ---------------------------------------------------------------------------
# helpers shared by CLI and pytest
# ---------------------------------------------------------------------------


def models_root() -> Path:
    return Path(os.environ.get("HOMELLAMA_MODELS_DIR", PROJECT_ROOT / "models"))


def models_available() -> bool:
    """True when both pretrained models are on disk (pytest skips otherwise)."""
    root = models_root()
    if not any((root / "asr").glob("**/tokens.txt")):
        return False
    return (root / "spkrec-ecapa-voxceleb" / "embedding_model.ckpt").exists()


def make_config(db_path: Path, threshold: float = 0.55) -> VoiceRecognitionConfig:
    cfg = VoiceRecognitionConfig()
    cfg.stt.model_dir = str(models_root() / "asr")
    cfg.speaker_id.model_dir = str(models_root() / "spkrec-ecapa-voxceleb")
    cfg.speaker_id.db_path = str(db_path)
    cfg.speaker_id.threshold = threshold
    return cfg


# ---------------------------------------------------------------------------
# CLI mode
# ---------------------------------------------------------------------------


def cli_main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="WAV-file test for the voice_recognition module",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--enroll", metavar="USER_ID",
                        help="enroll USER_ID from the given wav files")
    parser.add_argument("--db", default=str(PROJECT_ROOT / "voice_data" / "speaker_db.json"),
                        help="speaker database path")
    parser.add_argument("--threshold", type=float, default=0.55,
                        help="cosine similarity threshold")
    parser.add_argument("--selftest-bad-files", action="store_true",
                        help="generate silence/noise files and verify they are rejected")
    parser.add_argument("wavs", nargs="*", help="wav/flac files to process")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not models_available():
        print("Model files not found. Run first:\n"
              "  python scripts/download_models.py")
        return 1

    db = Path(args.db)
    vr = VoiceRecognition(make_config(db, args.threshold))

    if args.selftest_bad_files:
        return _selftest_bad_files(vr)

    if args.enroll:
        if not args.wavs:
            print("--enroll needs at least one wav file")
            return 2
        for wav in args.wavs:
            info = vr.register_user_from_file(args.enroll, wav)
            print(f"  enrolled '{wav}' -> {info['num_embeddings']} embedding(s), "
                  f"{info['speech_seconds']}s speech")
        print(f"users now: {vr.list_users()}")
        return 0

    if not args.wavs:
        # default demo: use the bundled fixtures
        args.wavs = [
            str(DATA_DIR / "speakerA_utt1.wav"),
            str(DATA_DIR / "speakerB_utt1.wav"),
            str(DATA_DIR / "jfk.flac"),
        ]
        print(f"(no files given; using bundled fixtures from {DATA_DIR})")

    sessions = []
    for wav in args.wavs:
        print(f"\n--- {wav} ---")
        try:
            session = vr.recognize_file(wav)
            print(session)
            sessions.append(session)
        except VoiceRecognitionError as e:
            print(f"  rejected: {type(e).__name__}: {e}")

    if sessions:
        print("\n%d/%d clips processed" % (len(sessions), len(args.wavs)))
    return 0


def _selftest_bad_files(vr) -> int:
    """Verify the typed error paths with generated (not stored) bad audio."""
    ok = True
    sr = 16000
    try:
        vr.recognize(np.zeros(2 * sr, dtype=np.float32))
        print("  FAIL: silence was not rejected"); ok = False
    except NoSpeechDetectedError:
        print("  OK: silence -> NoSpeechDetectedError")
    try:
        vr.recognize(np.random.default_rng(0).normal(0, 0.1, 3 * sr).astype(np.float32))
        print("  FAIL: noise was not rejected"); ok = False
    except TooNoisyError:
        print("  OK: stationary noise -> TooNoisyError")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# pytest mode (real models required; auto-skip when absent)
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.skipif(
    not models_available(),
    reason="pretrained models not downloaded; run scripts/download_models.py",
)


@pytest.fixture()
def vr(tmp_path):
    """Fresh pipeline with an empty per-test speaker database."""
    return VoiceRecognition(make_config(tmp_path / "db.json", threshold=0.55))


@pytest.fixture(scope="session")
def vr_enrolled(tmp_path_factory):
    """Pipeline with the two bundled synthetic speakers enrolled.

    Each speaker is enrolled with ONE utterance and identified with a
    *different* one, so every assertion is a true cross-utterance match.
    The default threshold (0.55) cleanly separates the measured scores on
    these fixtures: same-speaker 0.60-0.72, cross-speaker <= 0.50,
    unseen real voice (JFK) ~0.0.
    """
    db = tmp_path_factory.mktemp("enrolled_db") / "db.json"
    vr = VoiceRecognition(make_config(db, threshold=0.55))
    vr.register_user_from_file("alice", str(DATA_DIR / "speakerA_utt1.wav"))
    vr.register_user_from_file("bob", str(DATA_DIR / "speakerB_utt1.wav"))
    return vr


def _has_all(text: str, *words) -> bool:
    text = text.lower()
    return all(w in text for w in words)


class TestEndToEnd:
    def test_transcription_jfk(self, vr):
        """44.1 kHz stereo FLAC -> resampled -> near-perfect transcript."""
        session = vr.recognize_file(str(DATA_DIR / "jfk.flac"))
        assert _has_all(session.transcript, "americans", "country")

    def test_transcription_smart_home_commands(self, vr):
        for wav, expected in [
            ("speakerA_utt1.wav", "bedroom"),
            ("speakerB_utt2.wav", "kitchen"),
        ]:
            session = vr.recognize_file(str(DATA_DIR / wav))
            assert _has_all(session.transcript, expected), (wav, session.transcript)

    def test_speaker_a_identified(self, vr_enrolled):
        """Same speaker as enrollment, different utterance -> known."""
        session = vr_enrolled.recognize_file(str(DATA_DIR / "speakerA_utt2.wav"))
        assert session.is_known_speaker
        assert session.user_id == "alice"
        assert "temperature" in session.transcript

    def test_speaker_b_identified(self, vr_enrolled):
        session = vr_enrolled.recognize_file(str(DATA_DIR / "speakerB_utt2.wav"))
        assert session.is_known_speaker
        assert session.user_id == "bob"
        assert "music" in session.transcript

    def test_same_text_different_speakers_separated(self, vr_enrolled):
        """Both speakers say the *same* command; the identity must differ
        even though both transcripts describe the same command -> proves
        the embeddings capture the voice, not the words."""
        s_a = vr_enrolled.recognize_file(str(DATA_DIR / "speakerA_utt1.wav"))
        s_b = vr_enrolled.recognize_file(str(DATA_DIR / "speakerB_utt1.wav"))
        assert s_a.user_id == "alice" and s_b.user_id == "bob"
        assert "bedroom" in s_a.transcript and "bedroom" in s_b.transcript
        # same command, different speakers -> different voiceprints
        assert s_a.speaker_confidence != s_b.speaker_confidence

    def test_unknown_speaker_for_unenrolled_voice(self, vr_enrolled):
        """JFK is nobody in the database -> guest, but still transcribed."""
        session = vr_enrolled.recognize_file(str(DATA_DIR / "jfk.flac"))
        assert not session.is_known_speaker
        assert session.user_id is None
        assert session.transcript  # command still usable downstream

    def test_delete_user_then_unknown(self, vr, tmp_path):
        vr.register_user_from_file("alice", str(DATA_DIR / "speakerA_utt1.wav"))
        assert "alice" in vr.list_users()
        assert vr.remove_user("alice")
        session = vr.recognize_file(str(DATA_DIR / "speakerA_utt1.wav"))
        assert not session.is_known_speaker

    def test_error_paths(self, vr, tmp_path):
        """The module spec: handle empty and noisy audio with typed errors."""
        silent = np.zeros(int(2 * 16000), dtype=np.float32)
        with pytest.raises(NoSpeechDetectedError):
            vr.recognize(silent)
        noise = np.random.default_rng(3).normal(0, 0.1, 48000).astype(np.float32)
        with pytest.raises(TooNoisyError):
            vr.recognize(noise)

    def test_session_serialisable(self, vr_enrolled):
        session = vr_enrolled.recognize_file(str(DATA_DIR / "speakerA_utt2.wav"))
        import json

        d = json.loads(json.dumps(session.to_dict()))
        # compare serialised forms (to_dict rounds diagnostic floats)
        assert UserSession.from_dict(d).to_dict() == session.to_dict()


if __name__ == "__main__":
    raise SystemExit(cli_main())
