"""Fixed commands that code answers itself, skipping the model (steps 1 and 3). Step 4 still checks
the actions, and the plan still goes through the usual approval ("are you satisfied?").

esp_off: "turn off all esp demo devices" switches off every device on the ESP demo board: the lights
and the fan turn off, and the lock locks (its LED goes dark). Also "switch off the ESP", "turn off all
demo devices", "ESP off", "power down the board". Only in a home with ESP devices (--home esp).
"""
import re

_SPELLED = re.compile(r"\b([a-z])[\s.]+(?=[a-z]\b)")      # "e s p", "e.s.p" -> "esp"
_OFF = re.compile(r"\b(?:off|down)\b")
_TARGET = re.compile(r"\b(?:esp|esps|esp32|demo devices?|demo board|the board|board devices|"
                     r"all (?:the |of the )?leds?|the leds)\b")


def esp_off(home, command):
    """The actions that switch off every ESP demo device when the command asks for that, else None."""
    board = sorted((d["esp_led"], i) for i, d in home.devices.items() if d.get("esp_led"))
    if not board or not isinstance(command, str):
        return None
    text = _SPELLED.sub(r"\1", command.lower())
    text = " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())
    if not (_OFF.search(text) and _TARGET.search(text)):
        return None
    actions = []
    for _, dev_id in board:
        can = home.devices[dev_id]["actions"]
        for action in ("turn_off", "lock", "close"):
            if action in can:
                actions.append({"device": dev_id, "action": action})
                break
    return actions or None
