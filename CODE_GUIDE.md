# Code guide: where each part of the term paper is implemented

Paths are relative to the repository root. `hc/` stands for `homellama_core/homellama/`.

In code comments, "the paper" means the original HomeLLaMA paper (Huang et al., arXiv 2507.08878),
whose section numbers differ from ours; "term paper" means our report in `docs/`. The main source
files name the term-paper section they implement in their first docstring.

## Data and training (paper Sections IV-B and V-A)

| Paper | What | Where |
|---|---|---|
| IV-B 1–4 | Final dataset: 10,408 examples, 74 device types | `dataset/HomeLLaMA_Training_Dataset_Final.jsonl`, lineage in `dataset/README.md` |
| IV-B 5, V-A | LoRA training on the 4-bit model (rank 8, q/v of the last 8 layers, 1,000 iterations) | `training/config.yaml`; test loss: `training/eval_config.yaml` |
| IV-B 5 | Train / validation / test split (9,367 / 520 / 521) | `training/data/` |

## The four-step inference (paper Section IV-B 6)

| Step | What | Where |
|---|---|---|
| — | Whole flow for one command | `hc/slm/planner.py` → `Planner.plan()` |
| 1 | Adapter names the device types | `hc/slm/model.py` (model + adapter), `hc/slm/prompts.py` and `hc/slm/step1_system.txt` (the training system prompt), `hc/slm/parsing.py` → `parse_set()` |
| 2 | Code matches the types to this home | `hc/devices/registry.py` → `match_devices()`; the home: `hc/devices/home.json` |
| 3 | Adapter off, base model writes JSON actions with the user's profile | `hc/slm/planner.py` (step-3 call), `hc/slm/prompts.py`, `hc/slm/parsing.py` → `parse_actions()` |
| 4 | Rule checks: device, action, value ranges, guest limits | `hc/devices/checks.py` → `validate()`, `enforce_guest()` |
| — | Running an accepted plan through Home Assistant | `hc/devices/controller.py`, `hc/devices/home_assistant.py` |

## Voice and speaker identification (paper Sections IV-C and V-B)

| What | Where |
|---|---|
| One recording → transcript + user (the Module 1 entry point) | `module1_voice_recognition/voice_recognition/pipeline.py` |
| Quality gates (speech length, SNR) and resampling | `module1_voice_recognition/voice_recognition/audio_utils.py` |
| Offline speech recognition (sherpa-onnx Zipformer) | `module1_voice_recognition/voice_recognition/stt.py` |
| ECAPA-TDNN embeddings, enrolment, cosine matching | `module1_voice_recognition/voice_recognition/speaker_id.py` |
| Threshold used by the assistant (0.30) and why | `hc/config.py` → `VOICE_THRESHOLD` |
| Voice-bound approval ("yes, I confirm that" from the person who asked) | `hc/ui/service.py` (Mac page), `hc/remote/hub.py` (phone page), phrase in `hc/ui/speech.py` |

## Interaction, profiles and PrivShield (paper Sections IV-D and IV-E)

| What | Where |
|---|---|
| Accept / advice / reject state machine (Module 5) | `module5_interaction_manager/interaction_manager/state_machine.py`, `interaction_manager.py` |
| Connecting Modules 1 and 5 to the rest | `hc/integration/` (`module5.py`, `voice.py`, `assistant.py`) |
| Per-user profiles, the guest, learning from accepted plans | `hc/preferences/store.py` |
| PrivShield: rewrite and remove personal details | `hc/privshield/disguise.py` → `rewrite()`, `scrub()` |
| PrivShield: decoys, normalisation, random IDs, recovery | `hc/privshield/disguise.py` → `decoys()`, `tidy()`, `mixture()`; `hc/privshield/shield.py` → `PrivShield` |
| Decoy pool (1,000 rewritten training commands) | `hc/privshield/decoys.txt`, built by `hc/privshield/build_decoys.py` |
| Cloud client (GLM-4.7-Flash through Z.ai) | `hc/privshield/cloud.py` |

## Hardware (paper Section V-C)

| What | Where |
|---|---|
| ESP32 firmware | `firmware/esp32/` |
| Home Assistant MQTT entities and broker configuration | `hc/esp_demo/homeassistant/homellama_esp.yaml`, `hc/esp_demo/mosquitto/mosquitto.conf` |
| Pretend board for testing without hardware | `hc/esp_demo/fake_esp.py` |

## Evaluation (paper Section VI)

The code numbers its experiments RQ1–RQ5; the paper numbers its questions Q1–Q5 in a different order.

| Paper | Code | What | Where |
|---|---|---|---|
| Q1 (VI-B) | RQ1 | Device selection on 521 held-out commands | `hc/evaluation/experiments.py` → `run_devices()`, systems in `hc/evaluation/systems.py`; results `evaluation/results/devices_test/` |
| Q2 (VI-C) | RQ5 | PrivShield attack, personal details, utility | `hc/evaluation/experiments.py` → `run_privacy()`, `run_pii()`, `run_utility()`; `hc/evaluation/style_attack.py`; results `privacy/`, `privacy_v1/`, `pii/`, `utility/` |
| Q3 (VI-D) | RQ4 | Time and memory | measured inside RQ1 and RQ3; results `devices_test/`, `system/` |
| Q4 (VI-E) | RQ2 | Checkpoints and temperature | `hc/evaluation/experiments.py` → `run_sensitivity()`; results `sensitivity/` |
| Q5 (VI-F) | RQ3 | Plans in the complete assistant (72 cases) | `hc/evaluation/experiments.py` → `run_system()`, scoring in `hc/evaluation/scoring.py`; results `system/` |

* **DRS** (device relevance score): `hc/evaluation/device_eval.py` → `score_example()`.
* **Statistics** (bootstrap intervals, Wilson intervals, Wilcoxon, McNemar, Holm), in plain Python:
  `hc/evaluation/stats.py`.
* **Running everything:** `homellama_core/EVALUATION.md`; results explained test by test in
  `homellama_core/HomeLLaMA_Evaluation.ipynb` (reads `evaluation/results/`).

## Tests (paper Section V-D)

`homellama_core/tests/` (187), `module1_voice_recognition/tests/` (49) and
`module5_interaction_manager/tests/` (93). Run each folder with `python -m pytest -q`.
