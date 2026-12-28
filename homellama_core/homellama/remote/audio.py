"""The phone page sends each recording as a small WAV file (16-bit, mono, usually 16 kHz).
This turns it into the float samples at 16 kHz that Module 1 takes. Nothing is written to disk."""
import io
import wave

import numpy as np

RATE = 16000
MAX_SECONDS = 15
MIN_SECONDS = 0.3
MAX_BYTES = 2 * 1024 * 1024


def wav_to_samples(data, rate=RATE):
    """WAV bytes -> float32 samples at `rate`. ValueError for anything that isn't a short clip."""
    if not data:
        raise ValueError("The recording was empty. Try again.")
    if len(data) > MAX_BYTES:
        raise ValueError(f"That recording is too long ({MAX_SECONDS} seconds at most).")
    try:
        with wave.open(io.BytesIO(data)) as w:
            channels, width, src_rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except (wave.Error, EOFError) as e:
        raise ValueError(f"The recording couldn't be read ({e}).") from None
    if width != 2 or channels not in (1, 2) or not 8000 <= src_rate <= 96000:
        raise ValueError("The recording must be 16-bit mono or stereo sound.")
    x = np.frombuffer(raw[: len(raw) // (2 * channels) * 2 * channels], dtype="<i2").astype(np.float32) / 32768.0
    if channels == 2:
        x = x.reshape(-1, 2).mean(axis=1)
    seconds = len(x) / src_rate
    if seconds > MAX_SECONDS + 0.5:
        raise ValueError(f"That recording is too long ({MAX_SECONDS} seconds at most).")
    if seconds < MIN_SECONDS:
        raise ValueError("That recording was too short. Hold on a moment longer.")
    if src_rate != rate:
        t_out = np.arange(int(round(seconds * rate))) / rate
        x = np.interp(t_out, np.arange(len(x)) / src_rate, x).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def samples_to_wav(x, rate=RATE):
    """float samples -> 16-bit mono WAV bytes (for tests and the pretend phone)."""
    pcm = (np.clip(np.asarray(x, dtype=np.float32), -1, 1) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()
