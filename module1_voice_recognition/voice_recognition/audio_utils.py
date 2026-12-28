"""Audio I/O and signal processing (numpy only -- no torch / sherpa here).

This is the shared "ear" of the module. Both the ASR class and the speaker
class receive audio through :func:`prepare_audio`, which guarantees that
every model sees exactly the same thing:

    16 kHz, single-channel, float32 in [-1, 1], silence-trimmed

Pipeline of :func:`prepare_audio`::

    raw samples (any sample rate, mono or multi-channel)
      -> to_mono            (average channels)
      -> resample           (FFT band-limited, to AudioConfig.sample_rate)
      -> clip protection    (guard against |x| > 1)
      -> EnergyVad.analyze  (30 ms frames, adaptive threshold)
      -> trim silence      (leading/trailing only, optional)

Quality gates (:func:`validate_prepared`) then raise the typed errors that
the rest of the system can branch on:

    near-digital silence ................ NoSpeechDetectedError
    stationary noise, no speech ......... TooNoisyError (if reject_noisy)
    speech < min_speech_seconds ........ NoSpeechDetectedError

The VAD is deliberately energy-based, not a neural network:

+ zero extra model downloads, ~0.1 ms per clip, trivially unit-testable;
+ sufficient for single-user commands in a home environment;
+ a documented upgrade path exists (sherpa-onnx ships a Silero VAD), listed
  in the README, but we do not need it for the paper's core functionality.

Privacy: nothing in this file ever writes audio to disk. The only persistence
helper (:func:`save_wav`) is marked DEBUG and is not called anywhere in the
package.
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union

import numpy as np

from .config import AudioConfig
from .exceptions import (
    AudioInputError,
    NoSpeechDetectedError,
    TooNoisyError,
)

#: Input accepted by ``prepare_audio``: raw samples at some rate, or an
#: already-prepared object (idempotent -- pipeline passes one PreparedAudio
#: to both the ASR and the speaker model, analysing the audio exactly once).
AudioLike = Union[np.ndarray, "PreparedAudio"]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def to_mono(samples: np.ndarray) -> np.ndarray:
    """Collapse multi-channel audio (shape ``(n, channels)``) to mono."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1:
        raise AudioInputError(f"Expected 1-D audio, got shape {x.shape}")
    return x


def resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Band-limited resampling via FFT (correct anti-aliasing, zero deps).

    Equivalent in spirit to scipy's ``resample``: the spectrum is truncated
    at the new Nyquist frequency, so down-sampling cannot alias. For speech
    (narrowband by nature) this is indistinguishable from a polyphase FIR at
    a fraction of the code.
    """
    if orig_sr == target_sr:
        return np.asarray(samples, dtype=np.float32)
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0:
        raise AudioInputError("Cannot resample empty or non-1-D audio")
    n_out = max(1, int(round(len(x) * target_sr / orig_sr)))
    spec = np.fft.rfft(x)
    if n_out >= len(x):                       # up-sample: zero-pad spectrum
        out_spec = np.zeros(n_out // 2 + 1, dtype=complex)
        out_spec[: len(spec)] = spec
    else:                                     # down-sample: cut spectrum
        out_spec = spec[: n_out // 2 + 1]
    return np.fft.irfft(out_spec, n_out).astype(np.float32)


def load_audio(path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
    """Read any common audio file (WAV/FLAC/OGG/...) to mono float32.

    Uses ``soundfile`` (libsndfile) when available and falls back to the
    stdlib ``wave`` module for 16-bit PCM WAVs, so the core preprocessing
    path works even in a minimal environment. Returns ``(samples, sr)``
    where ``samples`` is float32 in [-1, 1] **at the file's original rate**
    -- resampling to the model rate is the caller's (prepare_audio's) job,
    because the config decides the target rate.

    Raises :class:`AudioInputError` for missing/unreadable files instead of
    letting libsndfile tracebacks leak to the caller.
    """
    try:
        import soundfile as sf  # optional dependency, normally installed

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = to_mono(data)
    except ImportError:
        mono, sr = _load_wav_stdlib(path)
    except Exception as e:  # libsndfile decode errors, missing file, ...
        raise AudioInputError(f"Could not read audio file {path!r}: {e}") from e

    if len(mono) == 0:
        raise AudioInputError(f"Audio file {path!r} contains no samples")
    if sr <= 0:
        raise AudioInputError(f"Audio file {path!r} has invalid sample rate {sr}")
    return mono, int(sr)


def _load_wav_stdlib(path: str) -> Tuple[np.ndarray, int]:
    """Stdlib fallback: only 16-bit PCM WAV, anything else -> clear error."""
    try:
        with wave.open(path, "rb") as w:
            n_ch = w.getnchannels()
            sr = w.getframerate()
            sw = w.getsampwidth()
            if sw != 2:
                raise AudioInputError(
                    f"{path!r}: only 16-bit PCM WAV is supported without "
                    f"soundfile (install it: pip install soundfile)"
                )
            raw = w.readframes(w.getnframes())
    except wave.Error as e:
        raise AudioInputError(f"Could not read WAV {path!r}: {e}") from e
    data = np.frombuffer(raw, dtype="<i2").reshape(-1, n_ch)
    return to_mono(data.astype(np.float32) / 32768.0), int(sr)


def save_wav(path: str, samples: np.ndarray, sample_rate: int = 16000) -> None:
    """DEBUG ONLY helper -- the package itself never stores raw audio."""
    import soundfile as sf

    sf.write(path, np.asarray(samples, dtype=np.float32), sample_rate)


def record_microphone(seconds: float, sample_rate: int = 16000) -> np.ndarray:
    """Record from the default microphone for ``seconds`` seconds.

    Kept in the core package (not just the demo) so that other integration
    layers can capture audio without importing the demo script.
    ``sounddevice``/PortAudio are optional installs; failures raise a typed
    :class:`AudioInputError` with actionable guidance.

    NOTE on the HomeLLaMA privacy requirement: the returned samples live in
    memory only. Nothing here writes audio to disk or sends it anywhere.
    """
    if seconds <= 0:
        raise AudioInputError(f"Recording duration must be > 0, got {seconds}")
    try:
        import sounddevice as sd
    except ImportError as e:
        raise AudioInputError(
            "sounddevice is not installed. For microphone input run: "
            "pip install sounddevice  (and install PortAudio: "
            "apt install libportaudio2 / brew install portaudio)"
        ) from e
    try:
        recording = sd.rec(
            int(seconds * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()
    except Exception as e:  # no device, no PortAudio backend, ...
        raise AudioInputError(f"Microphone recording failed: {e}") from e
    samples = np.asarray(recording, dtype=np.float32).squeeze()
    if samples.ndim != 1:
        raise AudioInputError("Unexpected microphone buffer shape")
    return samples


# ---------------------------------------------------------------------------
# Energy-based VAD
# ---------------------------------------------------------------------------

@dataclass
class VadResult:
    """What the VAD found in a clip (all levels in dBFS)."""

    frame_db: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Boolean mask, one entry per frame: speech / no speech.
    speech_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    #: Speech segments as (start_sec, end_sec), merged, sorted.
    segments: List[Tuple[float, float]] = field(default_factory=list)
    speech_seconds: float = 0.0
    noise_floor_db: float = 0.0
    peak_db: float = 0.0
    #: SNR proxy: p95(frame level) - p20(frame level). Speech over a quiet
    #: room yields ~20-40 dB; stationary noise ~0-5 dB.
    snr_db: float = 0.0
    duration_seconds: float = 0.0


class EnergyVad:
    """Frame-energy VAD with an adaptive (percentile-based) threshold.

    Why percentile-based? A fixed dB threshold breaks the moment a team
    member tests on a laptop with aggressive auto-gain. Instead we look at
    the clip's own energy distribution:

    * ``floor = p20`` -- where the room/silence sits;
    * ``peak  = p95`` -- where speech sits;
    * ``thr   = floor + max(6 dB, 0.25 * (peak - floor))``.

    ``snr_db = peak - floor`` doubles as the quality estimate used by the
    ``TooNoisyError`` gate.
    """

    MIN_THRESHOLD_OFFSET_DB = 6.0
    SPEECH_FRACTION_OF_RANGE = 0.25

    def __init__(self, frame_ms: int = 30):
        if frame_ms <= 0:
            raise ValueError("frame_ms must be positive")
        self.frame_ms = frame_ms

    # -- core -------------------------------------------------------------- #
    def analyze(self, samples: np.ndarray, sample_rate: int) -> VadResult:
        x = to_mono(samples)
        duration = len(x) / float(sample_rate)
        if len(x) == 0:
            return VadResult(duration_seconds=0.0)

        frame_len = max(1, int(round(sample_rate * self.frame_ms / 1000)))
        n_frames = math.ceil(len(x) / frame_len)
        pad = n_frames * frame_len - len(x)
        frames = np.pad(x, (0, pad)).reshape(n_frames, frame_len)

        rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1) + 1e-20)
        frame_db = 20.0 * np.log10(rms + 1e-10)

        floor_db = float(np.percentile(frame_db, 20))
        peak_db = float(np.percentile(frame_db, 95))
        snr_db = peak_db - floor_db

        threshold = floor_db + max(
            self.MIN_THRESHOLD_OFFSET_DB,
            self.SPEECH_FRACTION_OF_RANGE * snr_db,
        )
        mask = frame_db > threshold

        segments: List[Tuple[float, float]] = []
        idx = 0
        while idx < n_frames:
            if mask[idx]:
                start = idx
                while idx < n_frames and mask[idx]:
                    idx += 1
                segments.append(
                    (start * frame_len / sample_rate, idx * frame_len / sample_rate)
                )
            else:
                idx += 1

        return VadResult(
            frame_db=frame_db,
            speech_mask=mask,
            segments=segments,
            speech_seconds=float(mask.sum()) * frame_len / sample_rate,
            noise_floor_db=floor_db,
            peak_db=peak_db,
            snr_db=snr_db,
            duration_seconds=duration,
        )


# ---------------------------------------------------------------------------
# Preparation + validation (the functions other classes actually use)
# ---------------------------------------------------------------------------

@dataclass
class PreparedAudio:
    """Normalised audio ready for the models, plus the VAD diagnostics.

    ``samples`` is float32 mono at ``sample_rate`` (16 kHz by default),
    possibly silence-trimmed. ``original_duration`` refers to the clip
    before trimming; ``speech_seconds``/``snr_db`` come from the VAD.
    """

    samples: np.ndarray
    sample_rate: int
    original_duration_seconds: float
    speech_seconds: float
    snr_db: float
    segments: List[Tuple[float, float]] = field(default_factory=list)
    was_trimmed: bool = False

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / float(self.sample_rate)


def prepare_audio(
    audio: AudioLike,
    sample_rate: int = 16000,
    config: Optional[AudioConfig] = None,
) -> PreparedAudio:
    """Normalise *any* accepted audio input into model-ready form.

    Accepts:

    * a 1-D or 2-D numpy array (2-D = ``(n, channels)``) at ``sample_rate``;
    * a :class:`PreparedAudio` (returned unchanged -- idempotent).

    Raises :class:`AudioInputError` for empty input or clips longer than
    ``config.max_duration_seconds``. Speech *quality* validation is a
    separate step (:func:`validate_prepared`) so that callers can choose
    their own policy.
    """
    cfg = config or AudioConfig()
    if isinstance(audio, PreparedAudio):
        return audio

    x = to_mono(audio)  # raises AudioInputError for bad shapes
    if len(x) == 0:
        raise AudioInputError("Audio buffer is empty")

    if len(x) / sample_rate > cfg.max_duration_seconds:
        raise AudioInputError(
            f"Audio clip is {len(x)/sample_rate:.1f}s; the maximum is "
            f"{cfg.max_duration_seconds:.0f}s (see AudioConfig.max_duration_seconds)"
        )

    # Guard against clipped input files that decode outside [-1, 1].
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1.0:
        x = (x / peak * 0.999).astype(np.float32)

    if sample_rate != cfg.sample_rate:
        x = resample(x, sample_rate, cfg.sample_rate)
    x = np.ascontiguousarray(x, dtype=np.float32)

    vad = EnergyVad(cfg.frame_ms)
    result = vad.analyze(x, cfg.sample_rate)

    trimmed = x
    was_trimmed = False
    if cfg.trim_silence and result.segments:
        pad = int(cfg.trim_padding_seconds * cfg.sample_rate)
        start_s, end_s = result.segments[0][0], result.segments[-1][1]
        i0 = max(0, int(start_s * cfg.sample_rate) - pad)
        i1 = min(len(x), int(end_s * cfg.sample_rate) + pad)
        if i0 > 0 or i1 < len(x):
            trimmed = x[i0:i1]
            was_trimmed = True

    return PreparedAudio(
        samples=trimmed,
        sample_rate=cfg.sample_rate,
        original_duration_seconds=result.duration_seconds,
        speech_seconds=result.speech_seconds,
        snr_db=result.snr_db,
        segments=result.segments,
        was_trimmed=was_trimmed,
    )


# -- individual quality gates (composed differently by different callers) -- #

def gate_empty(prepared: PreparedAudio) -> None:
    """Buffer contains samples at all."""
    if len(prepared.samples) == 0:
        raise AudioInputError("Audio buffer is empty")


def gate_silence(prepared: PreparedAudio) -> None:
    """Reject near-digital silence (flat line recordings, dead mic)."""
    if prepared.speech_seconds == 0.0 and prepared.snr_db <= 0.0:
        raise NoSpeechDetectedError(
            "No speech detected: the recording is (near-)silent."
        )


def gate_noise(prepared: PreparedAudio, config: Optional[AudioConfig] = None) -> None:
    """Noise gate: reject clips whose speech barely stands above the noise."""
    cfg = config or AudioConfig()
    if prepared.snr_db < cfg.min_snr_db:
        msg = (
            f"Audio is too noisy or contains no clear speech: "
            f"estimated SNR {prepared.snr_db:.1f} dB < "
            f"required {cfg.min_snr_db:.1f} dB."
        )
        if cfg.reject_noisy:
            raise TooNoisyError(
                msg + " (set AudioConfig.reject_noisy=False to process "
                      "anyway, or re-record closer to the mic.)"
            )
        # not rejecting: caller chose to process noisy audio, continue


def gate_speech_amount(
    prepared: PreparedAudio,
    minimum_seconds: float,
    error_cls=NoSpeechDetectedError,
    purpose: str = "command",
) -> None:
    """Require at least ``minimum_seconds`` of detected speech.

    Callers pick both the minimum and the exception type, which is what
    makes the specific errors meaningful:

    * pipeline / STT -> NoSpeechDetectedError (a command needs >= 0.3 s)
    * enroll          -> SpeakerEnrollmentError (needs >= 2 s)
    * identify        -> TooShortForIdentificationError (needs >= 0.8 s,
      so short commands can still be transcribed with an unknown speaker)
    """
    if prepared.speech_seconds < minimum_seconds:
        raise error_cls(
            f"Only {prepared.speech_seconds:.2f}s of speech detected; "
            f"{purpose} needs at least {minimum_seconds:.2f}s."
        )


def validate_prepared(
    prepared: PreparedAudio, config: Optional[AudioConfig] = None
) -> None:
    """Full quality check for a *command* clip; raises the typed errors.

    Idempotent and cheap (pure numpy on cached diagnostics), so both the
    pipeline and the standalone classes can call it defensively.
    Enrollment and identification compose the same gates with their own
    speech-length minimums (see :func:`gate_speech_amount`).
    """
    cfg = config or AudioConfig()
    gate_empty(prepared)
    gate_silence(prepared)
    gate_noise(prepared, cfg)
    gate_speech_amount(prepared, cfg.min_speech_seconds, NoSpeechDetectedError, "command")
