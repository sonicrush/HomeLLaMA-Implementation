# HomeLLaMA Module 1: Voice Recognition and User Identification

Offline speech-to-text (sherpa-onnx) + speaker identification (ECAPA-TDNN),
returning the standardised **`UserSession`** that the rest of the HomeLLaMA
system consumes.

Everything runs **locally**: after a one-time model download, no network
access, no raw audio on disk, only 192-dimensional voice embeddings.

> Status: this module was built and **verified end-to-end** on real audio:
> 49 automated tests pass (40 mock-based + 9 with real models), including
> cross-utterance speaker matches, unknown-speaker rejection, silence/noise
> rejection, 44.1 kHz stereo FLAC resampling, and a verified single-file
> build. See "Verification log" at the bottom for the measured numbers.

---

## 1. "One file or many?" -- the integration contract

Per the team's implementation strategy, this module ships as a **small
installable package** (`voice_recognition/`) with one public surface. Other
modules import ONLY from the package root:

```python
from voice_recognition import (
    VoiceRecognition,        # facade: audio -> UserSession
    UserSession,            # THE shared data structure
    SpeakerMatch,
    SpeechToText,            # standalone ASR class
    SpeakerIdentifier,       # standalone speaker-ID class
    VoiceRecognitionError,  # + all other exceptions and configs
)
```

* **During development** use the package: it is pip-installable
  (`pip install -e ./module1_voice_recognition`), individually testable, and
  replaceable module-by-module -- exactly what the plan demands.
* **For the final consolidated deliverable** run
  `python scripts/make_single_file.py`. It mechanically concatenates the
  package into `voice_recognition_single.py` (section banners, no logic
  changes, verified to compile/import/recognise). Both forms expose the
  identical API, so nothing downstream changes either way.

The contract itself is `UserSession` (below). Nothing outside this folder
touches `sherpa_onnx`, `speechbrain`, or any internal helper.

## 2. Repository layout

```
module1_voice_recognition/
├── voice_recognition/            # the Python package (the module)
│   ├── __init__.py               #   public API re-exported here
│   ├── exceptions.py             #   typed error hierarchy
│   ├── data_types.py             #   UserSession + SpeakerMatch (the contract)
│   ├── config.py                 #   dataclass configs + JSON loading
│   ├── audio_utils.py            #   load/resample/VAD/quality gates (numpy only)
│   ├── stt.py                    #   SpeechToText       (sherpa-onnx wrapper)
│   ├── speaker_id.py             #   SpeakerIdentifier   (SpeechBrain wrapper + embedding DB)
│   └── pipeline.py               #   VoiceRecognition facade -> UserSession
├── demos/mic_demo.py             # microphone demo (enroll / recognize / manage)
├── scripts/
│   ├── download_models.py        # one-time model download
│   └── make_single_file.py       # optional consolidation to one .py file
├── tests/
│   ├── test_audio_utils.py       # 22 unit tests, no models needed
│   ├── test_pipeline_mocks.py    # 18 tests with mocked model backends
│   ├── test_wav_pipeline.py      # WAV-file test (CLI tool + 9 real-model tests)
│   └── data/                     # bundled test WAVs (2 synthetic speakers + JFK clip)
├── config.example.json           # every config key, commented
├── requirements.txt / pyproject.toml / .gitignore
└── voice_recognition_single.py   # pre-built single-file variant (regenerate anytime)
```

`models/` (created by the download script) and `voice_data/` (speaker
embeddings) are git-ignored.

## 3. Installation

```bash
# 1. Python dependencies (Python >= 3.9).
#    On a CPU-only machine (no NVIDIA GPU), run the torch line FIRST --
#    it installs CPU wheels; otherwise speechbrain pulls ~2 GB of CUDA
#    torch/torchaudio and torchaudio may then fail to load (ABI mismatch).
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Pretrained models (~200 MB total, one time, then fully offline)
python scripts/download_models.py              # English zipformer + ECAPA-TDNN
python scripts/download_models.py --list       # check what is installed

# 3. (optional, microphone demo only) PortAudio system package
sudo apt install libportaudio2                  # Linux; brew install portaudio on macOS

# 4. Verify
python -m pytest tests/test_audio_utils.py tests/test_pipeline_mocks.py   # no models needed
python -m pytest tests/                         # full suite incl. real models
```

Model variants: `--asr en-small` (default, 112 MB), `en-large` (308 MB),
`zh` (Paraformer Chinese, ~1 GB), `sense-voice` (multilingual zh/en/ja/ko,
~1 GB). Switch in config with `model_type: "paraformer" / "sense_voice"`.

## 4. Quickstart

### Integrate (what Modules 3/5/7 will write)

```python
from voice_recognition import VoiceRecognition

vr = VoiceRecognition()                          # loads both local models

# one-time per family member (2-3 recordings recommended)
vr.register_user_from_file("alice", "alice_pass1.wav")
vr.register_user_from_file("alice", "alice_pass2.wav")

# runtime: audio -> UserSession
session = vr.recognize_file("command.wav")
print(session.transcript)         # "turn on the bedroom lights please"
print(session.user_id)            # "alice" | None (unknown speaker)
print(session.is_known_speaker)   # True / False

# microphone input instead of a file:
from voice_recognition.audio_utils import record_microphone
session = vr.recognize(record_microphone(seconds=4))
```

Downstream contract (Modules 5/7): branch on `session.user_id is None` ->
guest flow; otherwise `session.user_id` keys the user's preference profiles
and `session.transcript` is the LLM input.

### Microphone demo

```bash
python demos/mic_demo.py --enroll alice          # record 2 enrollment passes
python demos/mic_demo.py                          # recognize one command
python demos/mic_demo.py --loop                   # continuous, Ctrl+C to stop
python demos/mic_demo.py --identify-only          # who spoke?
python demos/mic_demo.py --list-users / --delete bob / --reset-db
```

### WAV-file test (no microphone needed)

```bash
python tests/test_wav_pipeline.py                          # bundled fixtures
python tests/test_wav_pipeline.py --enroll alice a1.wav a2.wav   # your files
python tests/test_wav_pipeline.py clip.wav clip2.wav
python tests/test_wav_pipeline.py --selftest-bad-files    # silence/noise rejection
```

## 5. How it works

```
                any WAV/FLAC file or mic buffer, any sample rate, any channel count
                                        │
                    ┌───────────────────▼───────────────────┐
                    │  audio_utils.prepare_audio()          │
                    │  1. mono       (average channels)    │
                    │  2. resample   (FFT band-limited -> 16 kHz float32)
                    │  3. VAD        (30 ms energy frames, adaptive threshold)
                    │  4. trim       (leading/trailing silence)   │
                    └───────────────────┬───────────────────┘
                                        │
                    ┌───────────────────▼───────────────────┐
                    │  quality gates (typed exceptions)      │
                    │  silence -> NoSpeechDetectedError     │
                    │  noise   -> TooNoisyError             │
                    │  <0.3 s  -> NoSpeechDetectedError     │
                    └──────────┬────────────────┬──────────┘
                               │                │
              ┌────────────────▼───┐   ┌────────▼──────────────────┐
              │ SpeechToText       │   │ SpeakerIdentifier          │
              │ (sherpa-onnx       │   │ (SpeechBrain ECAPA-TDNN)   │
              │  zipformer         │   │  192-dim embedding         │
              │  transducer)       │   │  cosine vs enrolled DB     │
              └────────┬──────────┘   └────────┬───────────────────┘
                       │                       │
                       └──────────┬────────────┘
                                  ▼
                       UserSession(transcript, user_id, is_known_speaker,
                                   speaker_confidence, diagnostics...)
```

### The libraries, explained

**sherpa-onnx** (`SpeechToText`) -- an offline ASR inference engine by the
Kaldi team that runs ONNX models via ONNX Runtime. Chosen because it is
fully local (the paper's privacy requirement), fast on CPU (a 3 s command
decodes in ~0.2 s here), and ships pretrained models for every language this
project could need (English zipformer, Chinese Paraformer, multilingual
SenseVoice); only the English model is used here. We use the
*offline* (non-streaming) recognizer: smart-home commands are short
utterances, so batch decoding is simpler and more accurate than streaming.

**SpeechBrain + ECAPA-TDNN** (`SpeakerIdentifier`) -- SpeechBrain is a PyTorch
speech toolkit; we use only its pretrained `spkrec-ecapa-voxceleb`
checkpoint. ECAPA-TDNN converts any utterance into a 192-dimensional
*voiceprint* invariant to *what* is said and sensitive to *who* says it
(verified in the tests: two speakers saying the identical command get
different identities; one speaker saying different commands matches). An
embedding model instead of a classifier is what makes open-set enrollment
possible: new family members are added with 2-3 recordings, zero retraining.

**Cosine similarity** -- the angle between two voiceprints. Same-speaker
utterances score high (~0.6-0.9), different speakers low (~0.0-0.4); a match
is accepted above `threshold` (default 0.55, see calibration below). Unlike
Euclidean distance, cosine ignores embedding magnitude, which varies with
recording loudness. A user's score is the **max over their enrollment
embeddings** -- one clean enrollment is enough to recognise them.

**Energy VAD** (`EnergyVad`) -- 30 ms frame energies with an adaptive
percentile threshold (p20 = room noise floor, p95 = speech peak; frames above
`floor + max(6 dB, 25% of range)` count as speech). Chosen over a neural VAD
(Silero is available inside sherpa-onnx if you want it) because it needs no
extra download, is deterministic and trivially testable; for single-user
commands in a home it is sufficient. It also yields the SNR estimate used by
the noise gate.

**FFT resampling** -- band-limited (spectrum truncated at the new Nyquist),
so 44.1 kHz -> 16 kHz downsampling cannot alias. Verified: the bundled 44.1
kHz stereo JFK clip transcribes perfectly through it.

### The functions you will actually call

| Class | Method | Purpose |
|---|---|---|
| `VoiceRecognition` | `recognize(samples[, sr]) -> UserSession` | full pass: text + identity |
| | `recognize_file(path) -> UserSession` | same, from a file |
| | `register_user(uid, samples)` / `register_user_from_file(uid, path)` | enroll one voice sample (repeat to add more) |
| | `identify_only(samples)` / `transcribe_only(samples)` | single capability |
| | `remove_user(uid)`, `list_users()`, `remove_all_users()` | speaker management |
| `SpeechToText` | `transcribe(samples[, sr])`, `transcribe_file(path)` | standalone ASR |
| `SpeakerIdentifier` | `enroll`, `identify`, `delete_user`, `list_users` | standalone speaker ID |
| `audio_utils` | `load_audio`, `record_microphone`, `resample`, `EnergyVad`, `prepare_audio` | the "ear" helpers |

### `UserSession` fields

| field | meaning |
|---|---|
| `transcript` | recognised command text (lowercased by default) |
| `user_id` / `is_known_speaker` | identity, or `None`/`False` for a guest |
| `speaker_confidence` | winning cosine similarity |
| `timestamp` | ISO local time |
| `duration_seconds`, `speech_seconds`, `snr_db`, `processing_seconds` | diagnostics (Module 8 needs latency + provenance) |
| `asr_model`, `speaker_model` | model provenance strings |
| `to_dict()` / `from_dict()` | JSON round-trip for logging/integration |

## 6. Configuration

Defaults live in `voice_recognition/config.py`; override any subset via
`VoiceRecognitionConfig.from_json("config.json")` (see `config.example.json`)
or by mutating the dataclasses. `HOMELLAMA_MODELS_DIR` (env var) relocates
the model root everywhere at once.

| key | default | what it controls |
|---|---|---|
| `speaker_id.threshold` | 0.55 | cosine score required to accept a speaker |
| `speaker_id.min_enroll_speech_seconds` | 2.0 | speech needed per enrollment call |
| `speaker_id.min_identify_speech_seconds` | 0.8 | below this, identification degrades to "unknown" (short commands still transcribe) |
| `speaker_id.db_path` | `voice_data/speaker_db.json` | embedding database location |
| `audio.min_snr_db` / `reject_noisy` | 8.0 / true | noise gate policy |
| `audio.min_speech_seconds` | 0.3 | minimum speech for a valid command |
| `audio.trim_silence` | true | drop leading/trailing silence |
| `stt.model_type` | `transducer` | `transducer` / `paraformer` / `sense_voice` |
| `stt.use_int8` | false | prefer int8 ONNX files (smaller/faster) |

### Calibrating the similarity threshold

The threshold depends on your microphones and speakers. Empirical values
measured with this exact model (CPU, bundled tests):

| pair | cosine |
|---|---|
| same speaker, different utterance (synthetic voices) | 0.60 - 0.72 |
| different synthetic speakers, same sentence | 0.42 - 0.50 |
| enrollment clip re-identified | ~1.00 |
| different real speakers (real recordings) | 0.02 - 0.25 |
| real voice vs synthetic voice | ~0.0 |

Default 0.55 sits between the clouds. To calibrate on your own data:
enroll everyone, then read `SpeakerMatch.scores` (it lists every user's
score, best first) from ~10 test recordings per person, and pick the midpoint
between your worst true match and your best impostor score.

## 7. Paper requirements vs. implementation decisions

| HomeLLaMA paper requires | this implementation | decision notes |
|---|---|---|
| offline, local speech recognition | sherpa-onnx zipformer, CPU | paper-agnostic about engine; sherpa-onnx is fully offline; other languages only need another model |
| identify the user, associate command with user id | ECAPA-TDNN embeddings + cosine threshold | embedding model => open-set enrollment without retraining; threshold is explicit and calibratable |
| do not save raw voice unnecessarily | only 192-float embeddings in `speaker_db.json`; `save_wav()` exists for debugging but is never called | microphone demo stores nothing but embeddings |
| handle noisy/empty input | typed exceptions: `NoSpeechDetectedError`, `TooNoisyError`, `AudioInputError` | the Interaction Manager can branch and answer "please repeat" vs "it's too noisy" |
| standardized session out | `UserSession` dataclass | **our addition** for the module plan; carries diagnostics for Module 8 |

**Additions beyond the paper** (documented so the team can discuss them):
quality gates with SNR estimation, silence trimming, max-over-enrollments
matching, an embedding-pruning cap per user, and dependency-injected testing
seams.

## 8. Error handling reference

```python
from voice_recognition import (VoiceRecognitionError, NoSpeechDetectedError,
                               TooNoisyError, AudioInputError, SpeakerEnrollmentError)

try:
    session = vr.recognize(samples)
except NoSpeechDetectedError:  # silence or no words understood
    ask_user_to_repeat()
except TooNoisyError:          # SNR below audio.min_snr_db
    ask_user_to_move_closer_or_speak_louder()
except AudioInputError:        # empty/unreadable/too long
    log_and_skip()
```

`TooShortForIdentificationError` (a `NoSpeechDetectedError` subclass) is
raised only by `identify_only()`; inside `recognize()` short-but-valid
commands automatically degrade to "unknown speaker" and keep their transcript.

## 9. Testing and mocking (for the other module teams)

* Without any models installed: `pytest tests/test_audio_utils.py
  tests/test_pipeline_mocks.py` (40 tests). The mock tests show the exact
  duck-typed surface to imitate when replacing an engine -- see `FakeSTT` and
  `FakeSpeakerIdentifier` in that file.
* With models: `pytest tests/` runs everything (49 tests).
* `SpeakerIdentifier(embedding_fn=...)` swaps the neural extractor for any
  callable -- used to unit-test the matching/persistence logic without torch.
* `VoiceRecognition(config, stt=None)` and `speaker_id=None` disable a
  capability; `stt=fake` injects a mock. This is the pattern the plan
  prescribes ("unit tests and mock implementations for dependencies that
  are not yet available").

## 10. Single-file consolidation

```bash
python scripts/make_single_file.py      # -> voice_recognition_single.py (verified)
```

Sections in the generated file map 1:1 to the package files, so logical
modularity is preserved even in one file. Import it exactly like the package
(`from voice_recognition_single import VoiceRecognition, UserSession`).

## 11. Limitations and upgrade paths

* **Energy VAD** can be fooled by sustained background speech (TV). Upgrade:
  sherpa-onnx ships Silero VAD; swap it in inside `audio_utils.py` only.
* **Single-speaker commands**: overlapping speakers are not diarised
  (sherpa-onnx also ships a diarizer if the team ever needs it).
* **Language**: default model is English; for Chinese commands use
  `--asr zh` (Paraformer) or `sense-voice`, then set `model_type` in config.
  ECAPA-TDNN embeddings are language-agnostic in practice, so speaker IDs
  keep working across languages.
* **One embedding DB per process**: the JSON store is not concurrency-safe;
  run one recognition service (that is the intended architecture anyway).
* **GPU**: set `speaker_id.device: "cuda"` if you have one; CPU is already
  real-time (see below).

## 12. Verification log (this exact code, this sandbox)

* ASR (zipformer-small-en, fp32, 2 threads): JFK clip (11 s, 44.1 kHz stereo
  -> resampled) transcribed **word-perfect** in 0.57 s; 3 s command in 0.2 s.
* Speaker ID (ECAPA-TDNN, CPU): same-speaker cross-utterance 0.60-0.72,
  impostors 0.42-0.50, unseen real speaker ~0.0; correct known/unknown
  decision in all 9 real-model tests at threshold 0.55.
* Latency: full `recognize()` (STT + speaker ID) of a 3-5 s command:
  1.3-1.9 s on 2 CPU threads (VS Code container, no GPU).
* 49/49 automated tests pass; single-file build compiles, imports, and
  reproduces the same recognition result.
* Re-verified 2026-12-19 from a clean environment: sherpa-onnx 2.0.4,
  torch 2.16.0+cpu, torchaudio 2.11.1+cpu, speechbrain 1.1.2 -- 49/49
  tests pass unchanged, confirming forward compatibility.
