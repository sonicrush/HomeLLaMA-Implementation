"""Offline speech-to-text class (sherpa-onnx), one of the two model wrappers.

:class:`SpeechToText` is intentionally thin: it resolves which ONNX model
files to load, feeds a prepared 16 kHz waveform into a
``sherpa_onnx.OfflineRecognizer`` and returns the decoded string. All signal
handling (mono conversion, resampling, trimming, quality gates) already
happened in :mod:`voice_recognition.audio_utils`.

Why sherpa-onnx for the paper re-implementation
------------------------------------------------
* **Fully offline** (the HomeLLaMA privacy requirement): ONNX Runtime, no
  API calls, runs on a laptop CPU in real time or faster.
* The paper's assistant is *utterance*-oriented (the user says a command, the
  system reacts), so a non-streaming (offline) recognizer is the right tool
  -- simpler and more accurate than streaming ones. A streaming variant is a
  drop-in future upgrade (``sherpa_onnx.OnlineRecognizer``) if the team ever
  wants live subtitles.
* Ships models for the languages this project needs: zipformer (English),
  Paraformer (Chinese), SenseVoice (multilingual). Only the English model is
  used in this project; the others make another language a configuration change.

The sherpa-onnx import is *lazy* (inside ``__init__``) so that importing this
module -- and running unit tests with mocked backends -- works even on
machines where sherpa-onnx is not installed yet.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import time
from typing import Optional

import numpy as np

from .audio_utils import AudioLike, prepare_audio, validate_prepared
from .config import AudioConfig, STTConfig
from .exceptions import (
    ModelNotAvailableError,
    NoSpeechDetectedError,
)

logger = logging.getLogger("voice_recognition.stt")

#: Tags like "<|en|>" occasionally emitted by multilingual models.
_TAG_RE = re.compile(r"<\|[^|]*\|>")


def _find_one(base_dir: str, patterns, prefer_int8: bool) -> str:
    """Glob helper: return exactly one existing model file or raise."""
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.join(base_dir, "**", pattern), recursive=True))
        if prefer_int8:
            int8 = [m for m in matches if ".int8." in os.path.basename(m)]
            if int8:
                matches = int8
        else:
            fp32 = [m for m in matches if ".int8." not in os.path.basename(m)]
            if fp32:
                matches = fp32
        if matches:
            if len(matches) > 1:
                # Several distinct models of the same family in one folder is
                # ambiguous -> make the user point at one explicitly.
                raise ModelNotAvailableError(
                    f"Found multiple candidate files for {patterns[0]!r} under "
                    f"{base_dir!r}: {matches}. Keep one ASR model per folder or "
                    f"set the explicit path in STTConfig."
                )
            return matches[0]
    raise ModelNotAvailableError(
        f"Could not find {patterns[0]!r} under {base_dir!r}. "
        f"Download a model first, e.g.: python scripts/download_models.py --asr en-small"
    )


class SpeechToText:
    """Converts audio into text using a local sherpa-onnx ASR model.

    Usable both through the :class:`~voice_recognition.pipeline.VoiceRecognition`
    facade and on its own::

        stt = SpeechToText()
        print(stt.transcribe_file("command.wav"))
    """

    def __init__(
        self,
        config: Optional[STTConfig] = None,
        audio_config: Optional[AudioConfig] = None,
    ):
        self.config = STTConfig.from_optional(config)
        self.audio_config = AudioConfig.from_optional(audio_config)

        files = self._resolve_model_files(self.config)
        t0 = time.perf_counter()
        self._recognizer = self._build_recognizer(files)
        logger.info(
            "ASR ready (%s) in %.1fs", self.model_name, time.perf_counter() - t0
        )

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_model_files(cfg: STTConfig) -> dict:
        """Locate the model files, explicit or auto-discovered."""
        if cfg.model_type == "transducer":
            return {
                "encoder": cfg.encoder or _find_one(cfg.model_dir, ["encoder*.onnx"], cfg.use_int8),
                "decoder": cfg.decoder or _find_one(cfg.model_dir, ["decoder*.onnx"], cfg.use_int8),
                "joiner": cfg.joiner or _find_one(cfg.model_dir, ["joiner*.onnx"], cfg.use_int8),
                "tokens": cfg.tokens or _find_one(cfg.model_dir, ["tokens.txt"], False),
            }
        if cfg.model_type == "paraformer":
            return {
                "model": cfg.paraformer or cfg.model
                or _find_one(cfg.model_dir, ["model*.onnx"], cfg.use_int8),
                "tokens": cfg.tokens or _find_one(cfg.model_dir, ["tokens.txt"], False),
            }
        if cfg.model_type == "sense_voice":
            return {
                "model": cfg.model
                or _find_one(cfg.model_dir, ["model*.onnx"], cfg.use_int8),
                "tokens": cfg.tokens or _find_one(cfg.model_dir, ["tokens.txt"], False),
            }
        raise ModelNotAvailableError(
            f"Unknown model_type {cfg.model_type!r} (expected one of "
            f"'transducer', 'paraformer', 'sense_voice')."
        )

    def _build_recognizer(self, files: dict):
        """Instantiate the sherpa-onnx recognizer (lazy import)."""
        try:
            import sherpa_onnx
        except ImportError as e:
            raise ModelNotAvailableError(
                "sherpa-onnx is not installed. Run: pip install -r requirements.txt"
            ) from e

        cfg = self.config
        common = dict(
            tokens=files["tokens"],
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=cfg.feature_dim,
            decoding_method=cfg.decoding_method,
            debug=False,
            provider="cpu",
        )
        try:
            if cfg.model_type == "transducer":
                return sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=files["encoder"],
                    decoder=files["decoder"],
                    joiner=files["joiner"],
                    **common,
                )
            if cfg.model_type == "paraformer":
                return sherpa_onnx.OfflineRecognizer.from_paraformer(
                    paraformer=files["model"], **common
                )
            return sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=files["model"],
                use_itn=cfg.use_itn,
                language=cfg.language,
                **common,
            )
        except Exception as e:
            raise ModelNotAvailableError(
                f"Could not build the {cfg.model_type} recognizer: {e}"
            ) from e

    # ------------------------------------------------------------------ #
    @property
    def model_name(self) -> str:
        """Short provenance string recorded in every UserSession."""
        base = os.path.basename(os.path.normpath(self.config.model_dir))
        return f"{self.config.model_type}:{base}"

    # ------------------------------------------------------------------ #
    # Recognition
    # ------------------------------------------------------------------ #
    def transcribe(
        self, audio: AudioLike, sample_rate: int = 16000
    ) -> str:
        """Transcribe a clip (raw samples or PreparedAudio) into text.

        Raises :class:`NoSpeechDetectedError` when the decoded text is empty:
        for a voice assistant an empty transcript is a failure, not a result,
        and the Interaction Manager should ask the user to repeat.
        """
        prepared = prepare_audio(audio, sample_rate, self.audio_config)
        validate_prepared(prepared, self.audio_config)

        t0 = time.perf_counter()
        stream = self._recognizer.create_stream()
        # sherpa-onnx resamples internally when given the true rate; our
        # prepared audio is already 16 kHz, which the recognizer was built
        # with, so the values agree.
        stream.accept_waveform(
            self.config.sample_rate, np.ascontiguousarray(prepared.samples, dtype=np.float32)
        )
        self._recognizer.decode_stream(stream)

        text = stream.result.text or ""
        text = _TAG_RE.sub(" ", text)
        text = " ".join(text.split())
        if self.config.lowercase_output:
            text = text.lower()

        logger.debug(
            "Decoded %s in %.2fs", " ".join(map(str, text.split()[:8]))[:40],
            time.perf_counter() - t0,
        )

        if not text:
            raise NoSpeechDetectedError(
                "The ASR model did not recognize any words "
                "(audio contained energy, but no understandable speech)."
            )
        return text

    def transcribe_file(self, path: str) -> str:
        """Load an audio file (any common format) and transcribe it."""
        from .audio_utils import load_audio

        samples, sr = load_audio(path)
        return self.transcribe(samples, sr)
