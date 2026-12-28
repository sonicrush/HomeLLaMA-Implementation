"""Unit tests for audio_utils -- pure numpy, no models needed.

Run:  python -m pytest tests/test_audio_utils.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voice_recognition.audio_utils import (          # noqa: E402
    EnergyVad,
    PreparedAudio,
    prepare_audio,
    resample,
    to_mono,
    validate_prepared,
)
from voice_recognition.config import AudioConfig      # noqa: E402
from voice_recognition.exceptions import (           # noqa: E402
    AudioInputError,
    NoSpeechDetectedError,
    TooNoisyError,
)

SR = 16000
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Synthetic signal helpers
# ---------------------------------------------------------------------------

def sine(freq: float, seconds: float, sr: int = SR, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def speech_like(seconds: float = 2.0, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Bursty, amplitude-modulated noise: energetic 'syllables' with pauses.

    Mimics the energy profile of real speech for the energy VAD (obviously
    not its spectral content -- that is what the real-model tests are for).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    # syllable envelope: ~4 Hz on/off gate, like word rhythm
    gate = (np.sin(2 * np.pi * 4.0 * t) > -0.2).astype(np.float32)
    voice = rng.normal(0, 0.25, len(t)).astype(np.float32)
    return voice * gate


def dominant_freq(x: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(x))
    return float(np.argmax(spec) * sr / len(x))


# ---------------------------------------------------------------------------
# resample / mono
# ---------------------------------------------------------------------------

class TestResample:
    def test_identity_passthrough(self):
        x = sine(440, 1.0)
        out = resample(x, SR, SR)
        assert np.allclose(out, x)

    def test_preserves_tone_frequency(self):
        """The whole point of band-limited resampling: 44.1k -> 16k must not
        create aliases and must keep the tone at 440 Hz."""
        x = sine(440, 1.0, sr=44100)
        out = resample(x, 44100, SR)
        assert len(out) == SR
        assert abs(dominant_freq(out, SR) - 440) < 5

    def test_length_ratio(self):
        x = sine(300, 2.0, sr=24000)
        out = resample(x, 24000, SR)
        assert abs(len(out) - 2.0 * SR) <= 1

    def test_upsample(self):
        x = sine(200, 1.0, sr=SR)
        out = resample(x, SR, 48000)
        assert abs(len(out) - 48000) <= 1
        assert abs(dominant_freq(out, 48000) - 200) < 3

    def test_rejects_empty(self):
        with pytest.raises(AudioInputError):
            resample(np.zeros(0), SR, 8000)


class TestMono:
    def test_stereo_averaged(self):
        left = np.full(100, 0.5, dtype=np.float32)
        right = np.full(100, -0.5, dtype=np.float32)
        stereo = np.stack([left, right], axis=1)
        mono = to_mono(stereo)
        assert mono.shape == (100,)
        assert np.allclose(mono, 0.0)

    def test_bad_shape_rejected(self):
        with pytest.raises(AudioInputError):
            to_mono(np.zeros((4, 3, 2)))


# ---------------------------------------------------------------------------
# VAD + quality gates
# ---------------------------------------------------------------------------

class TestEnergyVad:
    def test_finds_two_bursts(self):
        sr = SR
        silence = np.zeros(int(0.4 * sr), dtype=np.float32)
        x = np.concatenate([speech_like(0.5, seed=1), silence,
                            speech_like(0.5, seed=2)])
        result = EnergyVad(30).analyze(x, sr)
        assert len(result.segments) >= 1
        assert result.speech_seconds > 0.5   # ~0.8s expected
        assert result.snr_db > 8             # clearly speech-like dynamics

    def test_digital_silence(self):
        x = np.zeros(SR, dtype=np.float32)
        result = EnergyVad(30).analyze(x, SR)
        assert result.speech_seconds == 0.0
        assert result.snr_db == 0.0          # floor == peak == very quiet

    def test_stationary_noise_low_dynamic(self):
        """White noise has almost no p95-p20 range -> SNR proxy is tiny."""
        x = RNG.normal(0, 0.1, 3 * SR).astype(np.float32)
        result = EnergyVad(30).analyze(x, SR)
        assert result.snr_db < 5.0


class TestValidatePrepared:
    CFG = AudioConfig()

    def prepared(self, x, sr=SR):
        return prepare_audio(x, sr, AudioConfig(trim_silence=False))

    def test_silence_raises_no_speech(self):
        with pytest.raises(NoSpeechDetectedError):
            validate_prepared(self.prepared(np.zeros(2 * SR, dtype=np.float32)), self.CFG)

    def test_white_noise_raises_too_noisy(self):
        with pytest.raises(TooNoisyError):
            validate_prepared(self.prepared(RNG.normal(0, 0.1, 3 * SR).astype(np.float32)), self.CFG)

    def test_noise_allowed_when_reject_disabled(self):
        """reject_noisy=False skips the noise gate -- but pure noise still
        contains no speech, so it fails the speech-amount gate instead."""
        cfg = AudioConfig(reject_noisy=False)
        prep = self.prepared(RNG.normal(0, 0.1, 3 * SR).astype(np.float32))
        with pytest.raises(NoSpeechDetectedError):
            validate_prepared(prep, cfg)
        # ...while a *speech-in-noise* clip with reject disabled is processed:
        x = speech_like(2.0) + RNG.normal(0, 0.05, 2 * SR).astype(np.float32)
        validate_prepared(self.prepared(x), cfg)          # must not raise

    def test_too_little_speech_raises(self):
        # 0.1s of speech embedded in silence -> enough SNR, not enough speech
        x = np.concatenate([np.zeros(int(0.5 * SR)), speech_like(0.1),
                            np.zeros(int(0.5 * SR))]).astype(np.float32)
        prep = prepare_audio(x, SR, AudioConfig(trim_silence=False))
        with pytest.raises(NoSpeechDetectedError):
            validate_prepared(prep, self.CFG)

    def test_good_speech_passes(self):
        validate_prepared(self.prepared(speech_like(2.0)), self.CFG)

    def test_empty_buffer(self):
        with pytest.raises(AudioInputError):
            prepare_audio(np.zeros(0), SR, self.CFG)


class TestPrepareAudio:
    def test_trims_leading_trailing_silence(self):
        cfg = AudioConfig(trim_silence=True, trim_padding_seconds=0.1)
        speech = speech_like(1.0)
        x = np.concatenate([np.zeros(int(0.5 * SR)), speech,
                            np.zeros(int(0.5 * SR))]).astype(np.float32)
        prep = prepare_audio(x, SR, cfg)
        assert prep.was_trimmed
        assert prep.duration_seconds < 1.5     # 1.0 speech + 2*0.1 padding (+margin)
        assert prep.original_duration_seconds == 2.0
        # no trim -> full clip kept
        prep2 = prepare_audio(x, SR, AudioConfig(trim_silence=False))
        assert not prep2.was_trimmed and prep2.duration_seconds == 2.0

    def test_resamples_to_target(self):
        x = sine(440, 1.0, sr=44100)
        prep = prepare_audio(x, 44100, AudioConfig())
        assert prep.sample_rate == SR
        assert abs(len(prep.samples) - SR) <= 1

    def test_stereo_input_accepted(self):
        x = np.stack([speech_like(1.0)] * 2, axis=1)
        prep = prepare_audio(x, SR, AudioConfig())
        assert prep.samples.ndim == 1

    def test_accepts_prepared_passthrough(self):
        prep = prepare_audio(speech_like(1.0), SR, AudioConfig())
        again = prepare_audio(prep, SR, AudioConfig())
        assert again is prep

    def test_too_long_clip_rejected(self):
        cfg = AudioConfig(max_duration_seconds=1.0)
        with pytest.raises(AudioInputError):
            prepare_audio(speech_like(3.0), SR, cfg)

    def test_clipped_audio_guarded(self):
        x = speech_like(1.0) * 5.0            # decodes beyond [-1, 1]
        prep = prepare_audio(x, SR, AudioConfig(trim_silence=False))
        assert float(np.max(np.abs(prep.samples))) <= 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
