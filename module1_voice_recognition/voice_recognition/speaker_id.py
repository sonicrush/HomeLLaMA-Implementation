"""Speaker identification via ECAPA-TDNN voice embeddings (SpeechBrain).

Term paper: Section IV-C (speaker identification and its threshold).

The second model wrapper. It answers the question *"who said this?"* by
turning each utterance into a 192-dimensional *voiceprint* (an embedding)
and comparing voiceprints with cosine similarity.

Why ECAPA-TDNN (and not a classification model)
-----------------------------------------------
A classification model would need retraining for every new family member.
An embedding model is **open-set**: any number of speakers can be enrolled
at runtime with a few seconds of voice each, which is exactly what the
HomeLLaMA paper needs ("user identification ... linked to a unique user id").
ECAPA-TDNN is the standard high-accuracy architecture of this kind
(VoxCeleb EER ~0.8%), and SpeechBrain ships a pretrained checkpoint, so we
inherit the paper's "locally pretrained model" requirement for free.

What is stored on disk
----------------------
``speaker_db.json`` -- a JSON file with, per user, one 192-float embedding
per enrollment utterance. **Never raw audio**: once the embedding is
extracted, the samples are dropped. This is the concrete implementation of
the paper's privacy requirement ("do not save raw voice data unnecessarily")
and it also keeps the database tiny (~1.4 KB per utterance).

Identification policy
---------------------
Score against every enrolled embedding; a user's score is the **max** over
their enrollments (max-over-enrollments is standard practice and more robust
than averaging, because one clean enrollment is enough to recognise a user).
If the best score >= threshold -> known speaker; otherwise -> unknown.

The optional ``embedding_fn`` constructor argument swaps the SpeechBrain
model for any ``fn(samples, sr) -> vector`` callable. This is how the unit
tests exercise the full matching/thresholding/database logic without torch.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .audio_utils import (
    AudioLike,
    PreparedAudio,
    gate_empty,
    gate_noise,
    gate_silence,
    gate_speech_amount,
    prepare_audio,
    validate_prepared,
)
from .config import AudioConfig, SpeakerIDConfig
from .data_types import SpeakerMatch
from .exceptions import (
    ModelNotAvailableError,
    SpeakerEnrollmentError,
    TooShortForIdentificationError,
)

logger = logging.getLogger("voice_recognition.speaker_id")

#: User ids become part of nothing on disk (the DB is one JSON file), but we
#: still validate them: the id flows into other modules' profile namespaces
#: (Module 7 keys preference profiles by user id) and must be predictable.
_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

DB_VERSION = 1


def validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not _USER_ID_RE.match(user_id):
        raise SpeakerEnrollmentError(
            f"Invalid user id {user_id!r}: use 1-64 characters "
            f"from [A-Za-z0-9_.-] (it keys user profiles in other modules)."
        )
    return user_id


class SpeakerIdentifier:
    """Enroll, identify and delete speakers by voiceprint.

    Standalone usage::

        sid = SpeakerIdentifier()
        sid.enroll("alice", load_audio("alice.wav")[0])
        match = sid.identify(load_audio("who_is_this.wav")[0])
        print(match.label)              # "alice" or "unknown"
    """

    def __init__(
        self,
        config: Optional[SpeakerIDConfig] = None,
        audio_config: Optional[AudioConfig] = None,
        embedding_fn: Optional[Callable[[np.ndarray, int], np.ndarray]] = None,
    ):
        self.config = SpeakerIDConfig.from_optional(config)
        self.audio_config = AudioConfig.from_optional(audio_config)

        #: Test hook: when set, no SpeechBrain model is loaded and this
        #: callable produces embeddings instead. Production code never sets it.
        self._embedding_fn = embedding_fn
        self._model = None
        self._torch = None
        if embedding_fn is None:
            self._model, self._torch = self._load_model(self.config)
        else:
            logger.warning("SpeakerIdentifier running with an injected embedding_fn (test mode)")

        self._db_path = Path(self.config.db_path)
        self._db = self._load_db()
        logger.info(
            "SpeakerIdentifier ready (%d user(s) enrolled)", len(self._db["users"])
        )

    # ------------------------------------------------------------------ #
    # Model + database plumbing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_model(cfg: SpeakerIDConfig):
        """Load the pretrained ECAPA-TDNN (lazy imports, friendly errors)."""
        try:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError as e:
            raise ModelNotAvailableError(
                "SpeechBrain (and its torch dependency) are not installed. "
                "Run: pip install -r requirements.txt"
            ) from e

        # Local directory beats the HuggingFace id -> runs fully offline once
        # the model has been downloaded by scripts/download_models.py.
        source = cfg.model_source
        if not Path(source).exists():
            source = cfg.model_source  # e.g. "speechbrain/spkrec-ecapa-voxceleb"
        savedir = cfg.model_dir
        try:
            t0 = time.perf_counter()
            model = EncoderClassifier.from_hparams(
                source=source,
                savedir=savedir,
                run_opts={"device": cfg.device},
            )
        except Exception as e:
            raise ModelNotAvailableError(
                f"Could not load the speaker embedding model "
                f"(source={cfg.model_source!r}, savedir={savedir!r}): {e}. "
                f"If offline, first run: python scripts/download_models.py --speaker ecapa"
            ) from e
        logger.info("ECAPA-TDNN loaded in %.1fs", time.perf_counter() - t0)
        return model, torch

    @property
    def model_name(self) -> str:
        """Short provenance string recorded in every UserSession."""
        base = Path(self.config.model_source).name or "spkrec-ecapa-voxceleb"
        return f"ecapa-tdnn:{base}"

    def _load_db(self) -> Dict[str, Any]:
        if self._db_path.exists():
            try:
                with open(self._db_path, "r", encoding="utf-8") as f:
                    db = json.load(f)
                if db.get("version") == DB_VERSION and "users" in db:
                    return db
                raise ValueError("unsupported schema")
            except Exception as e:
                raise SpeakerEnrollmentError(
                    f"Speaker database {self._db_path} is unreadable ({e}); "
                    f"delete it or fix it manually -- it should be valid JSON."
                ) from e
        return {"version": DB_VERSION, "users": {}}

    def _save_db(self) -> None:
        """Atomic write (tmp file + rename) -- a crashed process cannot corrupt the DB."""
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._db_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self._db, f)
        tmp_path.replace(self._db_path)

    # ------------------------------------------------------------------ #
    # Embedding extraction
    # ------------------------------------------------------------------ #
    def embed(self, audio: AudioLike, sample_rate: int = 16000) -> np.ndarray:
        """Extract the 192-dim voiceprint from a clip (float32, unit-ish norm)."""
        prepared = prepare_audio(audio, sample_rate, self.audio_config)
        validate_prepared(prepared, self.audio_config)
        return self._embed_prepared(prepared)

    def _embed_prepared(self, prepared: PreparedAudio) -> np.ndarray:
        if self._embedding_fn is not None:
            vec = np.asarray(
                self._embedding_fn(prepared.samples, prepared.sample_rate), dtype=np.float32
            )
        else:
            wavs = self._torch.tensor(np.ascontiguousarray(prepared.samples)).unsqueeze(0)
            emb = self._model.encode_batch(wavs)          # shape (1, 1, 192)
            vec = emb.reshape(-1).detach().cpu().numpy().astype(np.float32)
        if vec.ndim != 1 or vec.size == 0:
            raise SpeakerEnrollmentError("Embedding extractor returned an invalid vector")
        return vec

    # ------------------------------------------------------------------ #
    # Public API: register / identify / delete
    # ------------------------------------------------------------------ #
    def enroll(
        self,
        user_id: str,
        audio: AudioLike,
        sample_rate: int = 16000,
    ) -> Dict[str, Any]:
        """Register one voice sample under ``user_id``.

        Call multiple times to add more enrollment utterances -- this
        improves robustness (identification takes the max over all of a
        user's embeddings). Only the embedding is kept; the audio is discarded.

        Returns a dict describing the enrollment; raises
        :class:`SpeakerEnrollmentError` for invalid ids or clips with too
        little speech.
        """
        validate_user_id(user_id)
        prepared = prepare_audio(audio, sample_rate, self.audio_config)
        # Enrollment composes the same quality gates as commands, but with
        # its own (stricter) speech minimum and its own error type, so the
        # demo can tell the user exactly what to redo.
        gate_empty(prepared)
        gate_silence(prepared)
        gate_noise(prepared, self.audio_config)
        gate_speech_amount(
            prepared,
            self.config.min_enroll_speech_seconds,
            SpeakerEnrollmentError,
            "enrollment",
        )

        embedding = self._embed_prepared(prepared).tolist()
        users = self._db["users"]
        user = users.setdefault(
            user_id,
            {"created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "embeddings": []},
        )
        user["embeddings"].append(embedding)

        pruned = 0
        max_n = self.config.max_embeddings_per_user
        if len(user["embeddings"]) > max_n:
            pruned = len(user["embeddings"]) - max_n
            user["embeddings"] = user["embeddings"][-max_n:]  # keep newest

        user["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._save_db()
        logger.info(
            "Enrolled %s (now %d embedding(s), %d pruned)",
            user_id, len(user["embeddings"]), pruned,
        )
        return {
            "user_id": user_id,
            "num_embeddings": len(user["embeddings"]),
            "speech_seconds": round(prepared.speech_seconds, 2),
            "pruned_oldest": pruned,
        }

    def enroll_file(self, user_id: str, path: str) -> Dict[str, Any]:
        from .audio_utils import load_audio

        samples, sr = load_audio(path)
        return self.enroll(user_id, samples, sr)

    # ------------------------------------------------------------------ #
    def identify(
        self, audio: AudioLike, sample_rate: int = 16000
    ) -> SpeakerMatch:
        """Match a clip against all enrolled users (cosine similarity).

        Raises :class:`TooShortForIdentificationError` (a subclass of
        ``NoSpeechDetectedError``) when the clip has too little speech for a
        reliable embedding -- the pipeline catches that and degrades to
        "unknown" while still transcribing the command.

        An empty database returns an all-unknown match rather than raising:
        a fresh installation should still recognise commands (guest mode).
        """
        prepared = prepare_audio(audio, sample_rate, self.audio_config)
        return self._identify_prepared(prepared)

    def _identify_prepared(self, prepared: PreparedAudio) -> SpeakerMatch:
        # Silence / noise gates first: those clips are unusable for anything.
        gate_empty(prepared)
        gate_silence(prepared)
        gate_noise(prepared, self.audio_config)

        users: Dict[str, Any] = self._db["users"]
        n_users = len(users)
        if n_users == 0:
            # Fresh installation: recognise commands in "guest mode"
            # rather than raising -- a match is meaningless anyway.
            return SpeakerMatch(
                user_id=None, score=0.0, threshold=self.config.threshold,
                is_known=False, scores={}, num_enrolled_users=0,
            )

        # Then the identification-specific speech minimum: raising the
        # TooShort... subclass lets the pipeline degrade to "unknown" while
        # still transcribing the command.
        gate_speech_amount(
            prepared,
            self.config.min_identify_speech_seconds,
            TooShortForIdentificationError,
            "speaker identification",
        )

        query = self._embed_prepared(prepared)
        q_norm = float(np.linalg.norm(query)) or 1.0

        scores: Dict[str, float] = {}
        for user_id, user in users.items():
            best = -1.0
            for emb in user["embeddings"]:
                ref = np.asarray(emb, dtype=np.float32)
                r_norm = float(np.linalg.norm(ref)) or 1.0
                best = max(best, float(np.dot(query / q_norm, ref / r_norm)))
            scores[user_id] = best

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_id, best_score = ranked[0]
        is_known = best_score >= self.config.threshold
        return SpeakerMatch(
            user_id=best_id if is_known else None,
            score=best_score,
            threshold=self.config.threshold,
            is_known=is_known,
            scores=scores,
            num_enrolled_users=n_users,
        )

    def identify_file(self, path: str) -> SpeakerMatch:
        from .audio_utils import load_audio

        samples, sr = load_audio(path)
        return self.identify(samples, sr)

    # ------------------------------------------------------------------ #
    def delete_user(self, user_id: str) -> bool:
        """Remove a user and every stored embedding. Returns True if found."""
        if user_id in self._db["users"]:
            del self._db["users"][user_id]
            self._save_db()
            logger.info("Deleted speaker %s", user_id)
            return True
        return False

    def delete_all_users(self) -> int:
        """Wipe the whole speaker database (demo/tests). Returns #removed."""
        n = len(self._db["users"])
        self._db["users"] = {}
        self._save_db()
        logger.info("Deleted all %d speaker(s)", n)
        return n

    def list_users(self) -> List[str]:
        return sorted(self._db["users"].keys())

    def num_embeddings(self, user_id: str) -> int:
        user = self._db["users"].get(user_id)
        return len(user["embeddings"]) if user else 0
