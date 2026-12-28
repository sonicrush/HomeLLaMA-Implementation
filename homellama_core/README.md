# HomeLLaMA (Modules 3, 4, 6, 7, 8)

A local, private smart-home assistant: a spoken or typed command goes in, checked device
actions come out, per user. Everything runs on the Mac; nothing is sent to the cloud.

| Folder | Module | What it does |
|---|---|---|
| `homellama/slm/` | 3. Fine-tuned local SLM | LLaMA 3 8B (4-bit, MLX) + LoRA adapter, the prompts, and the planner: command → actions |
| `homellama/devices/` | 4. Device registry & controller | `home.json`, matching device types to devices, checking actions, guest rules, Home Assistant |
| `homellama/privshield/` | 6. PrivShield | Optional cloud help after you reject a plan: your command, without personal details, hidden among made-up ones |
| `homellama/preferences/` | 7. User preference learning | One profile per user plus the guest: preferences and learned choices |
| `homellama/evaluation/` | 8. Evaluation & benchmarking | The evaluation suite (RQ1-RQ5, see EVALUATION.md), the DevFinder-style benchmark, statistics, test cases |
| `homellama/integration/` | — | Connects the separate Module 1 (voice) and Module 5 (interaction manager) packages |
| `homellama/app.py` | — | Wires our modules together; the model is loaded once |
| `homellama/cli.py` | — | The terminal program (`python -m homellama`) |
| `homellama/ui/` | — | The app page (`python -m homellama --ui`) |

Module 1 (voice recognition and speaker ID) and Module 5 (interaction manager) are
separate packages, installed in the same environment. Everything that touches them
is in `homellama/integration/`, so an update to either one only concerns that folder (and
only if its interface changes). Module 2 (the training dataset, revised with GLM-5.3 and ChatGPT) is finished, offline work; see `../dataset/`.

How the modules meet:

* **Module 1 → Module 5:** a spoken command becomes a `UserSession` (transcript + `user_id`, or
  `None` for an unknown voice, which means the guest).
* **Module 5 → Module 3:** `PlanBridge.generate_plan(command, advice, user_id)` runs our planner
  and returns an `ActionPlan`.
* **Module 5 → Module 4:** after you accept, `ControllerBridge.execute_plan(plan)` checks the plan
  again (the guest rules included) and runs it.
* **Module 5 → Module 6:** after you reject a plan and allow it, `PrivShield.consult_cloud(command, advice)`
  returns the cloud's suggestion, and Module 5 asks Module 3 to plan again with it as advice.
* **Module 5 → Module 7:** each accepted plan is recorded in `interaction_data/`; `learn_from_record`
  saves it to that user's profile, so the next similar command repeats it.
* Questions and "remember that ..." skip the approval loop: they change no device.

Profiles (Module 7):

* **The guest** (any unrecognised voice) is a blank, read-only profile. Guests can use the home
  (except unlocking doors and opening the garage), but nothing they say or accept is saved.
* **A registered user** starts as a copy of that blank profile and fills it in: preferences they
  state ("remember that ..."), and plans they accept, including their corrections.
* **One-time offers:** when a plan had to use a generic default because the user has no personal
  setting for it yet (e.g. "play some music" with no favourite playlist), the assistant asks once
  whether to save one. Enter skips it for good. The list of offers is in
  `homellama/preferences/offers.py`; a generic-default plan is not learned as a habit.

How one command is handled:

1. **Step 1 (Module 3):** the fine-tuned adapter names the device types, e.g. `{smart light}`.
2. **Step 2 (Module 4):** code matches those types to this home's devices, plus any device the command names.
3. **Step 3 (Module 3):** the same model, adapter off, writes JSON actions. It sees the user's preferences and past choices (Module 7).
4. **Step 4 (Module 4):** code checks every action. Guests can't unlock doors or open the garage; unlocking and the garage need confirmation.
5. **Step 5 (Module 4):** a dry run prints the actions; `--execute` sends them to Home Assistant.

## Cloud help: PrivShield (Module 6)

When a plan isn't good enough, say "use the cloud" (or press Use the cloud, or type `cloud` in the
terminal). Saying it is the go-ahead, so it is sent straight away, with nothing read out. As in the
paper (section IV-C2):

1. **Rewrite:** the local model rewrites your command without names, places or filler, and folds in
   your corrections. Code also removes registered names, emails, phone numbers and user ids.
2. **Decoys:** N commands from unrelated situations hide yours (default 9, so yours is 1 of 10; the
   paper tested 2, 4, 9 and 19 and found more decoys give more privacy at more cost). The local model
   writes 2 fresh ones; the rest come from `privshield/decoys.txt` (1,000 commands, numbers changed
   each time), which is instant. `--live-decoys 0` takes all of them from the file.
3. **Query:** all of them get random IDs and are shuffled. Only this Mac knows which one is yours.
   The page keeps the exact lines under "What was sent" (closed by default).
4. **Cloud:** the cloud model plans every line. It never sees a profile, a device or a user id.
5. **Recover:** the plan for your ID becomes advice, and the local model writes the new plan with
   this home's own devices. Each consultation is logged locally in `logs/privshield.jsonl`.

Set it up once (the key goes in a file, never in a chat or the code):

    mkdir -p ~/.homellama
    # copy your key from z.ai (API Keys), then:
    pbpaste > ~/.homellama/zai_key && chmod 600 ~/.homellama/zai_key

Then `--cloud auto` (the default) uses Z.ai GLM-4.7-Flash. Other choices: `--cloud gemini` (key in
`~/.homellama/gemini_key`; `--cloud-model` for another model name), `--cloud simulated` (canned
answers, no internet: for practising the demo) and `--cloud off`. `--decoys N` sets the number of
made-up commands (2 to 9 on the page). The page's Settings can switch both while it runs.

## Evaluation (Module 8)

The full protocol, following the HomeLLaMA paper's evaluation, is in [EVALUATION.md](EVALUATION.md).
In short, from the training folder:

    python -m homellama.evaluation.devfinder build      # 100 commands for two people to label
    python -m homellama.evaluation.suite all            # every experiment, about 3 hours
    jupyter notebook ../homellama_core/HomeLLaMA_Evaluation.ipynb   # the results, explained test by test

## Start the whole demo with one click

`start_demo.sh` starts everything after the Mac was turned off: Docker (Home Assistant and the MQTT
broker), Tailscale Funnel for the phone link, keeps the Mac awake, then runs
`python -m homellama --ui --remote --execute --home esp` from the training folder. The Mac page opens in
the browser, and the phone link with its QR code is there, under **Phones**. Ctrl+C stops it and closes
the Funnel link; Docker keeps running.

Once, so it can be double-clicked from the Desktop:

    cd ~/Projects/HomeLLaMA/homellama_core
    chmod +x start_demo.sh "Start HomeLLaMA.command"
    xattr -c start_demo.sh "Start HomeLLaMA.command"
    cp "Start HomeLLaMA.command" ~/Desktop/

Then double-click **Start HomeLLaMA** on the Desktop; it opens in Terminal. Options, for a run from
Terminal: `--dry-run` (switch nothing), `--no-esp` (the usual demo devices), `--pretend-esp` (also run
the pretend ESP), `--no-phones` (no phone page or Funnel), and `-- <options>` passed to HomeLLaMA as they
are, for example `./start_demo.sh -- --cloud off`. The folder and container names are at the top of the
script.

## Install (once, with the training folder's .venv active)

    pip install -e ~/Projects/HomeLLaMA/homellama_core

`-e` means Python uses these files where they are, so edits take effect without reinstalling.

## Run (from the training folder, which holds adapters/, profiles/, results/, logs/)

    python -m homellama                                   chat as the guest, dry run (through Module 5)
    python -m homellama --user user_1                     chat as user_1
    python -m homellama --voice                           speak; Module 1 says who is speaking
    python -m homellama --execute --voice                 speak and control Home Assistant
    python -m homellama --simple                          the built-in chat, without Module 5
    python -m homellama --ui                              the app page (opens in your browser)
    python -m homellama --ui --execute                    the app page, controlling Home Assistant
    python -m homellama --test commands --name dry_v7     the 44 test commands
    python -m homellama --test users --name users_v4      the 18 multi-user tests
    python -m homellama --test corrections --name corr_v1 10 corrections to a plan ("actually, 30%")
    python -m homellama --check-ha                        compare home.json with Home Assistant
    python -m homellama.evaluation.device_eval --adapter adapters/0001000_adapters.safetensors --name finetuned_1000
    python -m homellama.evaluation.compare

In the chat: Enter or `y` runs the plan, typing anything else is a correction, `n` rejects it
(cloud help stays off until PrivShield exists), `c` cancels. With `--voice`, press Enter on an
empty line and speak. Voices are enrolled with Module 1's own demo, inside its folder
(`python demos/mic_demo.py --enroll user_1`); the assistant reads the same voiceprints.
A voice is recognised from a match of 0.30 (Module 1's own default is 0.55); change it with
`--voice-threshold`, or for good in `homellama/config.py` (`VOICE_THRESHOLD`).

## The app page (`--ui`)

`python -m homellama --ui` loads everything once and opens `http://127.0.0.1:8765`, which only
this computer can reach. The conversation is on the left: press the microphone and speak, or
type and press Enter. Each plan waits for **Run it**, **Reject** or **Cancel**, and typing while
a plan is open sends a correction. Unlocking and the garage ask once more before they run.

**Hands-free:** after a spoken command the home says what it will do and asks one question
("I'll turn off the kitchen lights. Are you satisfied with this result?"), then listens for the
answer by itself. "Yes" runs it, "no" or "cancel" cancels it, "use the cloud" asks the cloud, and
anything else is a correction. Unlocking and the garage get one more question ("Are you sure?").
Module 1 needs about 0.8 s of speech to recognise a voice, so a short answer like "yes" counts as
the answer of the person who was asked; for unlocking and the garage the home asks for a longer
yes ("yes, I confirm that"), which it can recognise. Typed commands stay silent. The sentences are
in `homellama/ui/speech.py`, the answer words in `homellama/integration/replies.py`.

The household panel on the right adds and removes people, records their voice samples (Module 1)
and edits their preferences: favourite playlist, usual AC temperature and reading light, anything
else to remember, and the plans the home has learned for them. Settings has the voice match
needed and the recording length. The page is `homellama/ui/static/index.html`; what it can do is
`homellama/ui/service.py`; the preference fields are listed in `homellama/preferences/fields.py`.

Options: `--port 8770`, `--no-voice`, `--no-browser`, plus everything the chat takes (`--execute`).

## Tests (no model needed; about 2 seconds)

    cd ~/Projects/HomeLLaMA/homellama_core
    python -m pytest

Tests that need Module 5 are skipped when it isn't installed.
`tests/test_replay.py` replays real model answers recorded on the Mac through the code and
checks that every decision comes out the same, so the code can be changed safely. When the
prompts change, that test is skipped until new answers are recorded (see the file).

## ESP32 LED demo

Five devices as LEDs on an ESP32, through MQTT: setup, the pretend ESP and the firmware's topic contract are in [ESP_DEMO.md](ESP_DEMO.md). Run the app with `--home esp` to use them.

## Phone page (testing from other phones)

`python -m homellama --ui --remote --execute --home esp` also starts a phone page on port 8766. Teammates open
one secret link (`python -m homellama.remote link`), set up their voice once by reading three sentences, then
talk or type. Who is speaking always comes from the voice on the Mac, and nothing about the person is kept on the
phone. The page is shared with Tailscale Funnel; the steps are in [REMOTE.md](REMOTE.md).
