"""What the home says out loud. The page reads these sentences with the Mac's own voices.

Kept short so the demo doesn't wait on speech: what will run, then one question.
"""
import re

QUESTION = "Are you satisfied with this result?"
# For a plan that unlocks a door or opens the garage: the one approval, long enough to recognise the voice.
APPROVE_PHRASE = "yes, I confirm that"
VOICE_QUESTION = f"To approve it, say: {APPROVE_PHRASE}."
NOT_CAUGHT = "Sorry, I didn't catch that. " + QUESTION
WAITING = "OK, I'll wait."

_VERBS = {"turn_on": "turn on", "turn_off": "turn off", "open": "open", "close": "close", "lock": "lock",
          "unlock": "unlock", "play": "start", "pause": "pause", "get_state": "check"}


def device_name(home, device_id):
    name = home.devices.get(device_id, {}).get("name", device_id)
    name = re.sub(r"\s*\(.*?\)", "", name).replace(" / ", " and ")
    return name[0].lower() + name[1:] if name[:2] != name[:2].upper() else name   # keep "AC", "TV"


def spoken_action(home, act):
    """{"device": "light.bed_light", "action": "set_brightness", "value": 30} -> "set the bed light to 30 percent"."""
    name, a, v = device_name(home, act["device"]), act["action"], act.get("value")
    if a in _VERBS:
        return f"{_VERBS[a]} the {name}"
    if a == "play_playlist":
        return f"play {v} on the {name}"
    unit = {"set_brightness": " percent", "set_volume": " percent", "set_speed": " percent",
            "set_position": " percent open", "set_temperature": " degrees", "set_humidity": " percent humidity",
            "set_mode": " mode"}.get(a, "")
    what = {"set_volume": f"the {name} volume", "set_speed": f"the {name} speed"}.get(a, f"the {name}")
    return f"set {what} to {v}{unit}"


def join(parts):
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def question(actions):
    """What the home asks after a plan: the usual question, or the voice approval for a risky step."""
    return VOICE_QUESTION if any(a.get("confirm") for a in actions) else QUESTION


def plan(home, actions, user=None, revision=0):
    steps = join([spoken_action(home, a) for a in actions])
    return f"{'OK, now I' if revision else 'I'}'ll {steps}. {question(actions)}"


def unchanged(home, actions):
    steps = join([spoken_action(home, a) for a in actions])
    return f"It's still the same: I'll {steps}. {question(actions)}"


CLOUD_NOT_SET = "Cloud help isn't set up."


def confirm(home, actions):
    risky = join([spoken_action(home, a) for a in actions if a.get("confirm")])
    return f"This will {risky}. Are you sure?"


# Module 1 can only tell voices apart from about a second of speech; a bare "yes" is shorter.
CONFIRM_LONGER = f"I need a longer answer to recognise your voice. Say: {APPROVE_PHRASE}."
VOICE_ONLY = f"This needs your voice. Say out loud: {APPROVE_PHRASE}."


def done(home, results, dry_run):
    answered = [r for r in results if r["status"] == "answered"]
    if answered:
        return " ".join(f"The {device_name(home, r['device_id'])} is {state(r['detail'])}." for r in answered)
    skipped = [r for r in results if r["status"] == "skipped"]
    failed = [r for r in results if r["status"] == "error"]
    if failed:
        return "Something went wrong, so not everything ran."
    text = "Done."
    if skipped:
        text += " The steps that needed confirmation were skipped."
    return text


def state(detail):
    """'locked (demo state)' -> 'locked'; 'cool, set to 21°C, room 22°C' -> 'cool, set to 21 degrees, ...'."""
    d = re.sub(r"\s*\(demo state\)", "", str(detail))
    return d.replace("°C", " degrees").replace("%", " percent")


def nothing(note, problems):
    if any(p.startswith("blocked for guests") for p in problems or []):
        return "Sorry, guests can't do that. Only registered users can unlock doors or open the garage."
    return note or "I couldn't find anything to do for that."


def offer(prompt):
    if "playlist" in prompt.lower():
        return "Would you like to save a favourite playlist? Say its name, or no."
    return prompt


OFFER_NAME = "What's the playlist called? Say its name, or no."
CANCELLED = "OK, cancelled."
