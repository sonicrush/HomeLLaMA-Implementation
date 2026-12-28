"""Module 1 from the microphone: who is speaking and what they said (a UserSession).

Term paper: Sections IV-C and V-B (voice interface and speaker identification).

Voices are enrolled with Module 1's own demo, in its own folder:
    python demos/mic_demo.py --enroll user_1          (run inside module1_voice_recognition)
By default this reads the same models and voiceprints that demo uses: the models/ and
voice_data/ folders next to the installed voice_recognition package. Other places can be
given with --voice-models and --voice-data (or HOMELLAMA_MODELS_DIR for the models).
"""
import os
from pathlib import Path

SAMPLE_RATE = 16000


def tidy(transcript):
    """Speech recognition often writes in capitals ("TURN OFF THE KITCHEN LIGHTS"); the model was
    trained on ordinary sentences, so give it "Turn off the kitchen lights"."""
    t = " ".join((transcript or "").split())
    if t.isupper():
        t = t.lower()
    return t[:1].upper() + t[1:]


def module1_folder():
    import voice_recognition
    return Path(voice_recognition.__file__).resolve().parents[1]


class VoiceInput:
    def __init__(self, recognizer, record, seconds=5, threshold=0.55):
        self.recognizer, self.record, self.seconds, self.threshold = recognizer, record, seconds, threshold

    @classmethod
    def create(cls, models_dir=None, data_dir=None, seconds=5, threshold=None):
        try:
            from voice_recognition import VoiceRecognition, VoiceRecognitionConfig
            from voice_recognition.audio_utils import record_microphone
        except ImportError as e:
            raise SystemExit(f"Module 1 (voice_recognition) isn't installed in this environment: {e}")
        root = module1_folder()
        models = Path(models_dir or os.environ.get("HOMELLAMA_MODELS_DIR") or root / "models").expanduser()
        data = Path(data_dir or root / "voice_data").expanduser()
        if not (models / "asr").exists():
            raise SystemExit(f"No voice models in {models}. Run Module 1's scripts/download_models.py, "
                             "or pass --voice-models with the folder that holds asr/ and spkrec-ecapa-voxceleb/.")
        cfg = VoiceRecognitionConfig()
        cfg.stt.model_dir = str(models / "asr")
        cfg.speaker_id.model_dir = str(models / "spkrec-ecapa-voxceleb")
        cfg.speaker_id.db_path = str(data / "speaker_db.json")
        if threshold is not None:
            cfg.speaker_id.threshold = threshold
        return cls(VoiceRecognition(cfg), record_microphone, seconds, cfg.speaker_id.threshold)

    def enrolled_users(self):
        return self.recognizer.list_users()

    def enroll(self, user_id, samples=None):
        """Add one voice sample to this user's voiceprints (Module 1): recorded from this
        computer's microphone, or a clip already recorded at 16 kHz (the phone page's).
        Returns Module 1's summary, e.g. {"num_embeddings": 3, "speech_seconds": 3.1, ...}."""
        if samples is None:
            samples = self.record(self.seconds, SAMPLE_RATE)
        return self.recognizer.register_user(user_id, samples, SAMPLE_RATE)

    def remove(self, user_id):
        """Delete this user's voiceprints. True if there were any."""
        return bool(self.recognizer.remove_user(user_id))

    def set_threshold(self, threshold):
        """Change the cut-off while running (Module 1's speaker-ID config is shared)."""
        cfg = getattr(getattr(self.recognizer, "config", None), "speaker_id", None)
        if cfg is not None:
            cfg.threshold = threshold
        self.threshold = threshold

    def too_short(self, heard):
        """True when Module 1 couldn't try to recognise the voice because there was too little
        speech (it then reports an unknown voice with a match of 0.00), as with a bare "yes"."""
        speech = getattr(heard, "speech_seconds", None)
        need = getattr(getattr(self.recognizer.config, "speaker_id", None), "min_identify_speech_seconds", 0.8)
        return (not heard.is_known_speaker and not heard.speaker_confidence and speech is not None
                and speech < need)

    def listen(self, seconds=None, samples=None):
        """Recognise one command (or answer): recorded from this computer's microphone, or a
        clip already recorded at 16 kHz (the phone page's). Returns Module 1's UserSession."""
        if samples is None:
            samples = self.record(seconds or self.seconds, SAMPLE_RATE)
        return self.recognizer.recognize(samples, SAMPLE_RATE)
