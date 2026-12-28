"""Default settings. Paths without a folder are relative to where you run the program
(the training folder, which holds adapters/, data/, profiles/, results/ and logs/)."""
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL = "mlx-community/Meta-Llama-3-8B-Instruct-4bit"
DEFAULT_ADAPTER = "adapters/0001000_adapters.safetensors"
DEFAULT_HOME = PACKAGE_DIR / "devices" / "home.json"
# --home esp: the ESP32 LED demo (five LEDs through MQTT in place of their demo twins; ESP_DEMO.md)
ESP_HOME = PACKAGE_DIR / "devices" / "home_esp.json"
HOME_SHORTCUTS = {"esp": ESP_HOME, "demo": DEFAULT_HOME}
CASES_DIR = PACKAGE_DIR / "evaluation" / "cases"
STEP1_PROMPT_FILE = PACKAGE_DIR / "slm" / "step1_system.txt"

PROFILES_DIR = Path("profiles")
RESULTS_DIR = Path("results")
LOG_FILE = Path("logs") / "interactions.jsonl"
HA_URL = "http://localhost:8123"
TOKEN_FILE = "~/.homellama/ha_token"

# How alike a voice must be to an enrolled voiceprint (cosine similarity, -1 to 1) for Module 1
# to say who is speaking; below it, the speaker is the guest. Module 1's own default is 0.55,
# tuned on synthetic test voices. Measured on the Mac: a different real voice (tests/data/jfk.flac)
# scored under 0.1 against our enrolled voice, so 0.30 still leaves a wide margin.
VOICE_THRESHOLD = 0.30

# Module 5 refuses to run an identical plan again within this many seconds (its duplicate guard,
# against double taps). Its own default is 30 s, and it compares plans whoever asks, so in a demo
# the guest's "play" would block user_1's "play" for half a minute. 3 s still stops double accepts.
DUPLICATE_WINDOW_SECONDS = 3

# Module 6 (PrivShield): which cloud model to ask after you reject a plan and say it may go out.
# "auto" uses Z.ai if its key file exists, then Gemini, else cloud help stays off. Keys live in
# files in CLOUD_KEY_DIR (zai_key, gemini_key), readable only by you; they are never printed.
CLOUD_PROVIDER = "auto"
CLOUD_KEY_DIR = "~/.homellama"
# How many made-up commands hide the real one in the query. The paper tested 2, 4, 9 and 19 and
# names no best value: privacy grows with more, and so do time and cost. 9 = the real one is 1 of 10.
DECOYS = 9
# How many of those the local model writes fresh each time (two model calls each, a few seconds); the rest
# come from the decoy pool instantly. 0 = all from the pool: fastest, and in our evaluation the hardest to
# tell apart from the real command.
DECOYS_LIVE = 0
# The decoy pool: training-set commands rewritten once by the local model, exactly as a user's command is,
# so the decoys read like the real one. Built by `python -m homellama.privshield.build_decoys` (about
# 15 min, once) or by the evaluation suite. Until it exists, privshield/decoys.txt is used, which a style
# check can tell apart from real commands.
DECOY_POOL = "~/.homellama/decoys_rewritten.txt"
PRIVSHIELD_LOG = Path("logs") / "privshield.jsonl"

# The phone page (python -m homellama --ui --remote): its own port, so Tailscale Funnel can share it
# without sharing the Mac page and its settings. Only a link with the secret in REMOTE_KEY_FILE opens it.
PHONE_PORT = 8766
REMOTE_KEY_FILE = "~/.homellama/remote_key"
# Someone already set up on the Mac can add phone samples to their own voice only after
# `python -m homellama.remote allow-voice NAME` on the Mac, which writes this file for a few minutes.
PHONE_VOICE_ALLOW_FILE = "~/.homellama/phone_voice_allow.json"
# A typed command uses the voice of whoever last spoke on that page, for this long; after that it's the guest.
TYPED_AS_SPEAKER_SECONDS = 300
