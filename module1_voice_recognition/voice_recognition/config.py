"""Configuration for Module 1 (dataclasses + JSON loading, no magic).

Three plain dataclasses describe everything tunable:

* :class:`STTConfig`          -- which ASR model files to load (sherpa-onnx)
* :class:`SpeakerIDConfig`    -- which speaker embedding model + similarity
                                 threshold + where the embedding DB lives
* :class:`AudioConfig`        -- resampling, VAD and quality-gate parameters

They are grouped in :class:`VoiceRecognitionConfig`. Every parameter has a
working default, so ``VoiceRecognition()`` with no arguments must work right
after the model download script has been executed. A JSON file can override
any subset of fields (see ``config.example.json`` and ``from_json``).

The environment variable ``HOMELLAMA_MODELS_DIR`` changes the default model
root directory for the whole package -- handy for CI, tests, and for keeping
multi-hundred-megabyte model files out of the repository folder.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Optional, Union

from .exceptions import ConfigError

#: Root folder that holds all pretrained models. Overridable via environment.
DEFAULT_MODEL_ROOT: str = os.environ.get("HOMELLAMA_MODELS_DIR", "models")

#: Supported sherpa-onnx model families for :class:`STTConfig.model_type`.
ASR_MODEL_TYPES = ("transducer", "paraformer", "sense_voice")


def _require_dataclass(cls, d: Dict[str, Any]) -> None:
    """Reject keys that are not fields of ``cls`` -- typos must not pass silently."""
    valid = {f.name for f in fields(cls)}
    unknown = set(d) - valid
    if unknown:
        raise ConfigError(
            f"Unknown config key(s) {sorted(unknown)} for {cls.__name__}; "
            f"valid keys are {sorted(valid)}"
        )


def _optional_config(config_cls, value):
    """Normalise ``None | instance | dict`` into a config instance."""
    if value is None:
        return config_cls()
    if isinstance(value, config_cls):
        return value
    if isinstance(value, dict):
        _require_dataclass(config_cls, value)
        return config_cls(**value)
    raise ConfigError(
        f"Expected None, a dict or a {config_cls.__name__} for configuration, "
        f"got {type(value).__name__}"
    )


# ---------------------------------------------------------------------------
# Speech-to-text
# ---------------------------------------------------------------------------

@dataclass
class STTConfig:
    """Where the offline ASR model lives and how it should decode.

    ``model_type`` selects the sherpa-onnx model family:

    * ``"transducer"``  -- zipformer transducer (default; English small model
      shipped by the download script; best accuracy/size trade-off for a
      student machine).
    * ``"paraformer"`` -- Alibaba Paraformer (the common *Chinese* choice).
    * ``"sense_voice"``-- SenseVoice, multilingual (zh/en/ja/ko/yue), the
      recommended single-model choice for commands that mix languages. This
      project uses the English transducer only.

    If the explicit path fields (``tokens``, ``encoder``, ...) are left at
    ``None`` they are auto-discovered inside ``model_dir`` (recursively, so
    the folder produced by extracting the release tarball works as-is).
    Set ``use_int8=True`` to prefer the smaller/faster int8 quantised files
    when the tarball ships both (accuracy drop is minor).
    """

    model_type: str = "transducer"  # one of ASR_MODEL_TYPES
    #: Directory that contains the model files (searched recursively).
    model_dir: str = os.path.join(DEFAULT_MODEL_ROOT, "asr")

    # Explicit file overrides (all optional; auto-discovered when None).
    tokens: Optional[str] = None
    encoder: Optional[str] = None      # transducer
    decoder: Optional[str] = None      # transducer
    joiner: Optional[str] = None       # transducer
    paraformer: Optional[str] = None   # paraformer (model file)
    model: Optional[str] = None        # sense_voice (model file)

    #: ONNX Runtime worker threads (1-2 is plenty on a laptop CPU).
    num_threads: int = 2
    #: "greedy_search" (fast, deterministic) or "modified_beam_search".
    decoding_method: str = "greedy_search"
    #: Prefer int8 ONNX files when present.
    use_int8: bool = False
    #: Models are trained at 16 kHz / 80-dim fbank features.
    sample_rate: int = 16000
    feature_dim: int = 80
    #: SenseVoice only: inverse text normalisation ("two" -> "2").
    use_itn: bool = True
    #: SenseVoice only: force a language ("", "en", "zh", ...).
    language: str = ""
    #: Lowercase the ASR output (zipformer emits UPPERCASE; the planner, LLaMA 3
    #: 8B, does not depend on case, and logs look tidier).
    lowercase_output: bool = True

    @classmethod
    def from_optional(
        cls, value: Union[None, "STTConfig", Dict[str, Any]]
    ) -> "STTConfig":
        cfg = _optional_config(cls, value)
        if cfg.model_type not in ASR_MODEL_TYPES:
            raise ConfigError(
                f"model_type must be one of {ASR_MODEL_TYPES}, got {cfg.model_type!r}"
            )
        return cfg


# ---------------------------------------------------------------------------
# Speaker identification
# ---------------------------------------------------------------------------

@dataclass
class SpeakerIDConfig:
    """Speaker embedding model, cosine-similarity threshold, embedding storage.

    The threshold is the single most important knob in the module. Cosine
    similarity for this ECAPA-TDNN model (192-dim, trained on VoxCeleb)
    empirically lands around:

    * same speaker, different utterance:  ~0.55 - 0.85
    * different speakers:                  ~0.05 - 0.45

    The default 0.55 sits between the two clouds and was validated on real
    recordings, but you SHOULD re-calibrate on your own speakers -- the
    ``SpeakerMatch.scores`` field and the README explain how.
    """

    #: HuggingFace repo id, or a local directory with hyperparams.yaml + ckpt.
    model_source: str = "speechbrain/spkrec-ecapa-voxceleb"
    #: Where the model is cached / should be downloaded (speechbrain savedir).
    model_dir: str = os.path.join(DEFAULT_MODEL_ROOT, "spkrec-ecapa-voxceleb")
    #: JSON file holding the enrolled voice embeddings (NEVER raw audio).
    db_path: str = os.path.join("voice_data", "speaker_db.json")

    #: Cosine similarity required to accept a speaker match.
    threshold: float = 0.55
    #: "cpu" or "cuda" -- embeddings on CPU are fast enough (~50 ms/clip).
    device: str = "cpu"

    #: Minimum detected *speech* duration accepted for one enrollment call.
    min_enroll_speech_seconds: float = 2.0
    #: Minimum speech for a trustworthy identification query (see
    #: TooShortForIdentificationError: shorter queries degrade to unknown).
    min_identify_speech_seconds: float = 0.8
    #: Keep at most this many embeddings per user; oldest are pruned first.
    max_embeddings_per_user: int = 10

    @classmethod
    def from_optional(
        cls, value: Union[None, "SpeakerIDConfig", Dict[str, Any]]
    ) -> "SpeakerIDConfig":
        cfg = _optional_config(cls, value)
        if not (0.0 < cfg.threshold < 1.0):
            raise ConfigError(
                f"threshold must be in (0, 1), got {cfg.threshold}"
            )
        return cfg


# ---------------------------------------------------------------------------
# Audio preprocessing / VAD / quality gates
# ---------------------------------------------------------------------------

@dataclass
class AudioConfig:
    """Resampling and energy-based VAD parameters (see audio_utils).

    Defaults are sensible for 16 kHz single-channel smart-home commands.
    If your deployment runs in a loud environment, either raise
    ``min_snr_db`` or set ``reject_noisy=False`` and handle noise downstream.
    """

    #: Everything is resampled to 16 kHz mono float32 before models see it.
    sample_rate: int = 16000
    #: VAD analysis frame length.
    frame_ms: int = 30
    #: Clips whose peak frame level is below this are treated as silence.
    silence_db: float = -50.0
    #: Minimum SNR proxy (p95 - p20 of frame energies) to accept the clip.
    min_snr_db: float = 8.0
    #: Reject too-noisy clips (raise TooNoisyError) or just warn?
    reject_noisy: bool = True
    #: Minimum detected speech for a valid *command* (enrollment has its own).
    min_speech_seconds: float = 0.3
    #: Drop leading/trailing silence before decoding (recommended).
    trim_silence: bool = True
    #: Padding kept around detected speech when trimming.
    trim_padding_seconds: float = 0.15
    #: Hard upper bound per clip -- protects against accidentally feeding an
    #: hour-long recording into a real-time system.
    max_duration_seconds: float = 30.0

    @classmethod
    def from_optional(
        cls, value: Union[None, "AudioConfig", Dict[str, Any]]
    ) -> "AudioConfig":
        return _optional_config(cls, value)


# ---------------------------------------------------------------------------
# Top-level container
# ---------------------------------------------------------------------------

@dataclass
class VoiceRecognitionConfig:
    """Aggregate configuration consumed by :class:`VoiceRecognition`."""

    stt: STTConfig = field(default_factory=STTConfig)
    speaker_id: SpeakerIDConfig = field(default_factory=SpeakerIDConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VoiceRecognitionConfig":
        _require_dataclass(cls, d)
        return cls(
            stt=STTConfig.from_optional(d.get("stt")),
            speaker_id=SpeakerIDConfig.from_optional(d.get("speaker_id")),
            audio=AudioConfig.from_optional(d.get("audio")),
        )

    @classmethod
    def from_json(cls, path: str) -> "VoiceRecognitionConfig":
        """Load from a JSON file (missing sections keep their defaults)."""
        with open(path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                raise ConfigError(f"Invalid JSON in {path}: {e}") from e
        if not isinstance(data, dict):
            raise ConfigError(f"Config root of {path} must be a JSON object")
        return cls.from_dict(data)
