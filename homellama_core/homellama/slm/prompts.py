"""Module 3: the prompts. Step 1 uses the training system prompt (step1_system.txt);

Term paper: Section IV-B 6 (steps 1 and 3).

step 3 uses the rules and few-shot examples below, plus each command's device list."""
import hashlib
import json
import re
import sys
from pathlib import Path

from ..config import STEP1_PROMPT_FILE
from ..preferences import preference_text

STEP3_SYSTEM = """You control the devices in a smart home. You get a user command and a list of devices, each with the actions it allows. Reply with a JSON list of actions and nothing else.

Rules:
- Use only device ids and actions from the device list of the current command. Never use ids from earlier examples.
- Write each action as {"device": "<id>", "action": "<action>"}. Add "value" only when the action shows a range, choices or (name) in brackets.
- Use only the devices the command needs. If the command names a room or a device, use only those.
- "All" or "every" means every matching device in the list. "Except" means leave those devices out.
- Type "instruction": do what the user asks with the matching actions. Never use "get_state".
- Type "question": use only "get_state", for the devices the question is about.
- For a scene or mood ("movie time", "party"), start the main device for it, and adjust listed lights or blinds to suit.
- For relative requests ("a bit warmer", "dimmer"), change the current value shown after "now".
- If this user's past choices include the same command, repeat that choice exactly. Otherwise follow this user's preferences when they fit the command. What the command itself says always comes first.
- If no device in the list can do what the command asks, reply []."""

_EX_HALL = "- light.hall | Hall light | hall | now: brightness 80% | actions: turn_on, turn_off, set_brightness(1-100%), get_state"
_EX_HALL_NONE = "- light.hall | Hall light | hall | actions: turn_on, turn_off, set_brightness(1-100%), get_state"
_EX_OFFICE = "- light.office | Office light | office | now: brightness 60% | actions: turn_on, turn_off, set_brightness(1-100%), get_state"
_EX_KITCHEN = "- light.kitchen | Kitchen light | kitchen | actions: turn_on, turn_off, set_brightness(1-100%), get_state"
_EX_BLINDS = "- cover.office_window | Office blinds | office | actions: open, close, set_position(0-100% open), get_state"
_EX_HALL_SPEAKER = "- media_player.hall_speaker | Hall speaker | hall | now: volume 30% | actions: turn_on, turn_off, play, pause, set_volume(0-100%), play_playlist(name), get_state"
_EX_THERMO = "- climate.main | Thermostat | whole home | now: set to 20°C, room 19°C | actions: turn_on, turn_off, set_temperature(16-30°C), set_mode(cool/heat/auto/off), get_state"
_EX_LOCK = "- lock.back_door | Back door lock | back door | actions: lock, unlock, get_state"

INSTRUCTION = "instruction"
QUESTION = "question"
PREFERENCE = "preference"


def _ex(command, kind, devices, profile=""):
    head = f"Command: {command}\nType: {kind}\n"
    if profile:
        head += profile + "\n"
    return head + "Devices:\n" + "\n".join(devices)


FEW_SHOT = [
    (_ex("Turn off the hall light and close the office blinds.", INSTRUCTION, [_EX_HALL_NONE, _EX_OFFICE, _EX_BLINDS]),
     '[{"device": "light.hall", "action": "turn_off"}, {"device": "cover.office_window", "action": "close"}]'),
    (_ex("Lights on in the kitchen", INSTRUCTION, [_EX_HALL, _EX_KITCHEN]),
     '[{"device": "light.kitchen", "action": "turn_on"}]'),
    (_ex("Make it a little warmer.", INSTRUCTION, [_EX_THERMO]),
     '[{"device": "climate.main", "action": "set_temperature", "value": 22}]'),
    (_ex("Is the back door locked?", QUESTION, [_EX_LOCK, _EX_HALL]),
     '[{"device": "lock.back_door", "action": "get_state"}]'),
    (_ex("Are the office blinds open?", QUESTION, [_EX_BLINDS, _EX_OFFICE]),
     '[{"device": "cover.office_window", "action": "get_state"}]'),
    (_ex("Turn off all the lights except the office.", INSTRUCTION, [_EX_HALL, _EX_OFFICE, _EX_KITCHEN]),
     '[{"device": "light.hall", "action": "turn_off"}, {"device": "light.kitchen", "action": "turn_off"}]'),
    (_ex("Party time in the hall!", INSTRUCTION, [_EX_HALL_NONE, _EX_HALL_SPEAKER]),
     '[{"device": "media_player.hall_speaker", "action": "play"}, {"device": "media_player.hall_speaker", "action": "set_volume", "value": 70}, {"device": "light.hall", "action": "turn_on"}]'),
    (_ex("Play some music.", INSTRUCTION, [_EX_HALL_SPEAKER, _EX_HALL],
         "This user's preferences:\n- My favourite playlist is Rainy Day Piano\n- I usually wake up at 7"),
     '[{"device": "media_player.hall_speaker", "action": "play_playlist", "value": "Rainy Day Piano"}]'),
    (_ex("Get the office ready for work", INSTRUCTION, [_EX_OFFICE, _EX_BLINDS],
         "This user's past choices for similar commands:\n"
         '- "Get the office ready for work" -> [{"device": "light.office", "action": "set_brightness", "value": 90}, {"device": "cover.office_window", "action": "open"}]'),
     '[{"device": "light.office", "action": "set_brightness", "value": 90}, {"device": "cover.office_window", "action": "open"}]'),
    (_ex("Feed the dog.", INSTRUCTION, [_EX_HALL]), "[]"),
]


_QUESTION_STARTS = ("is ", "are ", "was ", "were ", "what", "which", "how ", "how's", "does ", "do ",
                    "did ", "has ", "have ", "can you tell", "tell me", "check ", "whether", "any ")


def command_kind(command):
    """Preference, question or instruction, decided by code so the model doesn't have to guess."""
    if preference_text(command):
        return PREFERENCE
    c = command.strip().lower()
    if c.endswith("?"):
        return QUESTION
    c = re.sub(r"^(hey|hi|ok|okay|yo|please|so|um|uh)\b[,!\s]*", "", c)
    return QUESTION if c.startswith(_QUESTION_STARTS) else INSTRUCTION


def numeric_state(text):
    """Keep only the numbers ("brightness 71%", "set to 21°C") from a state description.

    On/off, open/closed and locked/unlocked words are left out on purpose: when the model
    saw them it skipped actions it thought were already done, or checked instead of acting.
    """
    parts = [p.strip() for p in (text or "").split(",")]
    return ", ".join(p for p in parts if re.search(r"\d", p) and not p.startswith("media"))


def step3_fixed_messages():
    msgs = [{"role": "system", "content": STEP3_SYSTEM}]
    for user, assistant in FEW_SHOT:
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": assistant})
    return msgs


def correction_section(previous, corrections):
    """What the model sees when the user corrects a plan: the plan it gave, then the correction,
    and which one wins. Only re-plans use this, so ordinary commands keep their exact prompt."""
    plan = json.dumps([{k: a[k] for k in ("device", "action", "value") if k in a} for a in previous])
    cloud = [c for c in corrections if c.startswith(CLOUD_PREFIX)]
    user = [c for c in corrections if not c.startswith(CLOUD_PREFIX)]
    parts = [f"Previous plan: {plan}"]
    if len(user) == 1:
        parts.append(f"The user's correction: {user[0]}")
    elif user:
        parts.append("The user's corrections, oldest first:\n" + "\n".join(
            f"{i}. {c}" for i, c in enumerate(user, 1)))
    if cloud:
        idea = re.sub(r"^" + CLOUD_PREFIX + r"[^:]*:\s*", "", cloud[-1])
        parts.append("The user rejected the previous plan and asked a larger cloud model, which doesn't "
                     f"know this home's devices. Its suggestion: {idea}")
    if user:
        parts.append("Write the plan again with the correction applied. The correction comes before the command, "
                     "the previous plan, preferences and past choices: wherever they disagree, follow the correction. "
                     "Keep the parts of the previous plan that the correction doesn't change. "
                     '"It" and "them" mean the devices in the previous plan.')
    if cloud:
        parts.append("Use the cloud suggestion where it fits: carry out what it describes with the devices "
                     "listed above, and leave out anything no listed device can do."
                     + ("" if user else " The command itself still comes first."))
    return "\n".join(parts)


# PrivShield (Module 6) hands back the cloud's idea as advice that starts with this, so the
# planner can tell it apart from the user's own corrections.
CLOUD_PREFIX = "Cloud suggestion"


SAME_PLAN_NOTE = ("That is the same as the previous plan, but the user asked for a change: {correction}. "
                  "Reply with only the corrected JSON list.")


def step3_user_message(home, command, matched, states, advice=None, kind=None, profile="",
                       previous=None, corrections=None):
    kind = kind or command_kind(command)
    lines = []
    for m in matched:
        dev = home.devices[m["id"]]
        acts = ", ".join(home.describe_action_option(dev["id"], a) for a in dev["actions"])
        now = numeric_state(states.get(dev["id"], ""))
        now_part = f" | now: {now}" if now else ""
        lines.append(f"- {dev['id']} | {dev['name']} | {dev['room']}{now_part} | actions: {acts}")
    msg = f"Command: {command}\nType: {kind}\n"
    if profile:
        msg += profile + "\n"
    msg += "Devices:\n" + "\n".join(lines)
    if previous is not None and corrections:
        msg += "\n" + correction_section(previous, corrections)
    elif advice:
        msg += f"\nUser's correction to the previous plan: {advice}"
    return msg


RETRY_NOTE = ("Your last answer was not a JSON list. Reply with only the JSON list of actions, "
              "using the device ids listed above.")


def load_step1_system_prompt(data_dir=None):
    """The system prompt the adapter was trained with. By default the copy in this package;
    with data_dir, read it from that folder's train.jsonl instead (as before)."""
    if data_dir is None:
        return STEP1_PROMPT_FILE.read_text(encoding="utf-8")
    path = Path(data_dir) / "train.jsonl"
    if not path.exists():
        sys.exit(f"Missing {path}.")
    with open(path, encoding="utf-8") as f:
        first = json.loads(f.readline())
    return first["messages"][0]["content"]


def prompt_fingerprint(messages):
    """Short hash of fixed prompt messages: changes whenever the prompt text changes."""
    raw = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]
