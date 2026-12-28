"""Module 4: step 4, checking every planned action against home.json, and the guest rules.

Term paper: Section IV-B 6, step 4.
"""
import re


def _number(v):
    if isinstance(v, bool):
        raise ValueError
    if isinstance(v, (int, float)):
        x = float(v)
    else:
        m = re.search(r"-?\d+(?:\.\d+)?", str(v))
        if m is None:
            raise ValueError
        x = float(m.group(0))
    return int(x) if x.is_integer() else round(x, 2)


ACTION_SYNONYMS = {
    "on": "turn_on", "switch_on": "turn_on", "power_on": "turn_on",
    "off": "turn_off", "switch_off": "turn_off", "power_off": "turn_off",
    "open_cover": "open", "close_cover": "close", "set_cover_position": "set_position",
    "brightness": "set_brightness", "dim": "set_brightness", "volume": "set_volume",
    "set_volume_level": "set_volume", "volume_set": "set_volume", "set_percentage": "set_speed",
    "set_hvac_mode": "set_mode", "temperature": "set_temperature", "humidity": "set_humidity",
    "lock_door": "lock", "unlock_door": "unlock", "media_play": "play", "media_pause": "pause",
    "status": "get_state", "state": "get_state", "check": "get_state", "check_state": "get_state",
}


def _words(text):
    """'esp_kitchen_lights' -> {'esp', 'kitchen', 'light'} (plural s dropped)."""
    out = set()
    for w in re.split(r"[^a-z0-9]+", text.lower()):
        if w:
            out.add(w[:-1] if len(w) > 3 and w.endswith("s") else w)
    return out


def _resolve_device(home, allowed_ids, dev_id):
    """Accept a device's name in place of its id, or an id the model wrote slightly wrong, when exactly
    one device of this command's list fits. The model sometimes shortens an id it hasn't seen before
    (light.kitchen_light for light.esp_kitchen_light) or copies the shape of an example (light.kitchen):
    every word of what it wrote must appear in that device's id or name, and the domain must match."""
    if dev_id in home.devices or not isinstance(dev_id, str):
        return dev_id
    pool = list(allowed_ids) if allowed_ids is not None else list(home.devices)
    text = dev_id.strip().lower()
    hits = [i for i in pool if i in home.devices and home.devices[i]["name"].lower() == text]
    if len(hits) == 1:
        return hits[0]
    domain, _, rest = text.partition(".")
    want = _words(rest)
    if not want:
        return dev_id
    hits = [i for i in pool if i in home.devices and i.split(".", 1)[0] == domain
            and want <= _words(i.split(".", 1)[1]) | _words(home.devices[i]["name"])]
    return hits[0] if len(hits) == 1 else dev_id


# "turn_on" with a value means the matching set_ action ({"action": "turn_on", "value": 50} on a light)
VALUE_UPGRADES = {("light", "turn_on"): "set_brightness", ("fan", "turn_on"): "set_speed",
                  ("cover", "open"): "set_position", ("climate", "turn_on"): "set_temperature",
                  ("humidifier", "turn_on"): "set_humidity"}


def validate(home, allowed_ids, actions):
    ok, problems, seen = [], [], set()
    for a in actions:
        if not isinstance(a, dict):
            problems.append(f"not an action: {a!r}")
            continue
        dev_id = _resolve_device(home, allowed_ids, a.get("device"))
        act = a.get("action")
        if isinstance(act, str):
            act = act.strip().lower().replace(" ", "_")
            act = ACTION_SYNONYMS.get(act, act)
        if dev_id not in home.devices:
            problems.append(f"unknown device {dev_id!r}")
            continue
        if allowed_ids is not None and dev_id not in allowed_ids:
            problems.append(f"{dev_id} was not in the device list for this command")
            continue
        dev = home.devices[dev_id]
        if act not in dev["actions"]:
            problems.append(f"{dev_id} can't {act!r}")
            continue
        sp = home.spec(dev_id, act)
        upgrade = VALUE_UPGRADES.get((dev["domain"], act))
        if "field" not in sp and a.get("value") is not None and upgrade in dev["actions"]:
            act, sp = upgrade, home.spec(dev_id, upgrade)
        out = {"device": dev_id, "action": act}
        if "field" in sp:
            value = a.get("value")
            if sp.get("text"):
                if not isinstance(value, str) or not value.strip() or len(value) > 100:
                    problems.append(f"{dev_id} {act}: needs a name, got {value!r}")
                    continue
                out["value"] = value.strip()
            elif "choices" in sp:
                if str(value).lower() not in sp["choices"]:
                    problems.append(f"{dev_id} {act}: {value!r} is not one of {sp['choices']}")
                    continue
                out["value"] = str(value).lower()
            else:
                try:
                    num = _number(value)
                except (TypeError, ValueError):
                    problems.append(f"{dev_id} {act}: needs a number, got {value!r}")
                    continue
                if not (sp["min"] <= num <= sp["max"]):
                    problems.append(f"{dev_id} {act}: {num} is outside {sp['min']}-{sp['max']}")
                    continue
                out["value"] = num
        key = (out["device"], out["action"], out.get("value"))
        if key in seen:
            continue
        seen.add(key)
        out["confirm"] = act in dev["confirm"]
        ok.append(out)
    return ok, problems


def enforce_guest(home, actions, is_guest):
    """Guests (unrecognised voices) can't unlock doors or open the garage."""
    if not is_guest:
        return actions, []
    kept, problems = [], []
    for a in actions:
        dev = home.devices[a["device"]]
        if a["action"] in dev["guest_blocked"]:
            problems.append(f"blocked for guests: {dev['name']} {a['action']} (only registered users can do this)")
        else:
            kept.append(a)
    return kept, problems
