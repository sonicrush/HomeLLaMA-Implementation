# Practical Implementation of HomeLLaMA

A privacy-preserving, personalised smart-home assistant, trained and run on one laptop
(MacBook Pro, Apple M4, 16 GB). Term work for **CSE-315 Seminar & PBL on CSE**, Egypt-Japan
University of Science and Technology (E-JUST).

It reimplements the design of *HomeLLaMA* (Huang, Shen, Ma and Zheng, arXiv 2507.08878): a
fine-tuned small language model picks the devices a spoken command concerns, the assistant turns
that into checked device actions for the person speaking, and a cloud model is consulted only
when the user rejects a plan and agrees, through PrivShield.

## What is in this repository

| Folder | What it holds |
|---|---|
| [`homellama_core/`](homellama_core/) | Main package (v0.12.4): planner (M3), device controller (M4), PrivShield (M6), user profiles (M7), evaluation suite (M8), the Mac page, the phone page and the ESP32 demo setup |
| [`module1_voice_recognition/`](module1_voice_recognition/) | M1: offline speech recognition (sherpa-onnx) and speaker identification (ECAPA-TDNN) |
| [`module5_interaction_manager/`](module5_interaction_manager/) | M5: accept / advice / reject cycle and interaction records |
| [`training/`](training/) | M3 training: MLX-LM LoRA configuration, the 9,367 / 520 / 521 split, the trained adapter |
| [`dataset/`](dataset/) | M2: the final training dataset (10,408 examples) |
| [`firmware/esp32/`](firmware/esp32/) | Arduino firmware for the ESP32 board with five LEDs |
| [`evaluation/`](evaluation/) | Raw evaluation outputs behind the results in the term paper |
| [`docs/`](docs/) | Term paper (DOCX and PDF) and presentation slides |

[CODE_GUIDE.md](CODE_GUIDE.md) maps each section of the term paper to the files and functions that
implement it.

## How a command is handled

1. **Voice (M1):** the recording is transcribed offline and matched against enrolled voiceprints
   (cosine ≥ 0.30 → that user; otherwise the guest).
2. **Step 1 (M3):** the LoRA adapter names the device types, e.g. `{smart light}`.
3. **Step 2 (M4):** code matches those types to this home's devices (`home.json`).
4. **Step 3 (M3):** the same base model, adapter off, writes JSON actions using the speaker's profile (M7).
5. **Step 4 (M4):** code checks every action (ranges, guest limits; unlocking and the garage need
   "yes, I confirm that" from the same voice).
6. **Accept / advice / reject (M5):** accepted plans go to Home Assistant, which drives the
   ESP32 over MQTT. After a rejection and with consent, PrivShield (M6) asks GLM-4.7-Flash.

## Quick start (macOS, Apple silicon)

Requirements: Python 3.11+, Docker Desktop (Home Assistant and the Mosquitto broker), and about
6.5 GB of free memory for the model.

The scripts expect the repository at `~/Projects/HomeLLaMA`:

```bash
git clone <this repository's URL> ~/Projects/HomeLLaMA
cd ~/Projects/HomeLLaMA
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchaudio                                   # needed by speaker ID (M1)
pip install -r module1_voice_recognition/requirements.txt
pip install -e ./module1_voice_recognition -e ./module5_interaction_manager -e "./homellama_core[mlx]"
pip install "mlx-lm[train]"                                     # only to retrain the adapter
python module1_voice_recognition/scripts/download_models.py   # speech models, about 200 MB
```

Put the trained adapter in `training/adapters/` (see [training/README.md](training/README.md)),
then start the assistant:

```bash
cd homellama_core
python -m homellama --ui                 # Mac page, dry run (no real device is switched)
./start_demo.sh                          # full demo: Docker, ESP board, phone page
```

Detailed guides: [homellama_core/README.md](homellama_core/README.md) (modules and options),
[ESP_DEMO.md](homellama_core/ESP_DEMO.md) (Home Assistant, MQTT and the board),
[REMOTE.md](homellama_core/REMOTE.md) (phone page), [EVALUATION.md](homellama_core/EVALUATION.md)
(running the evaluation).

PrivShield needs a Z.ai API key in `~/.homellama/zai_key` (see the main README). Keys and tokens
are read from files outside the repository and must never be committed.

## Tests

```bash
cd homellama_core && python -m pytest -q             # 187 tests
cd module1_voice_recognition && python -m pytest -q  # 49 tests (9 need the downloaded models)
cd module5_interaction_manager && python -m pytest -q  # 93 tests
```

## Main results (details in the term paper)

| Measure | Result |
|---|---|
| Device Relevance Score, 521 held-out commands | **0.433** (95% CI 0.380–0.485); untrained −0.198, five-shot −0.104, GLM-4.7-Flash −0.432 |
| Everyday commands planned correctly (complete assistant) | 43 / 44 |
| Multi-user cases | 18 / 18 (10 / 18 without profiles) |
| Corrections | 9 / 10 |
| Median time per command / peak model memory | 2.33 s / 6.5 GB |
| PrivShield attack success, 9 decoys | 15% (chance 10%, Holm p = 0.653); 0 of 350 planted personal details leaked |

The original paper's DevFinder benchmark is not public, so these scores are set beside the
paper's, not ranked against them.

## Limitations

Labels are AI-assisted and not human-verified; the test set comes from the same distribution as
the training data; speaker identification is not authentication (replayed speech is not stopped);
the MQTT broker accepts anonymous local connections, which suits a demo but not a real home.

## Licences and data

* The base model is Meta Llama 3 8B Instruct (4-bit MLX conversion), used under the Meta Llama 3
  Community License; the LoRA adapter in `training/adapters/` is a derivative of it.
  Built with Meta Llama 3.
* The dataset revises the public release of the HomeLLaMA authors; about 92% of its commands come
  from that release. Check its terms before making this repository public.
* AI assistance: as stated in the term paper, AI assistants were used for data preparation
  (Section IV-B), during software development and in preparing the paper.

## Team

Hussain Mohammed Hussain · Michael Emad Mikhail · Mazen Mohammed Marey · Zakaria Mohammed Zakaria ·
Omar Mohammed · Mohanned Maher · Ahmed El Sayed Rawy
