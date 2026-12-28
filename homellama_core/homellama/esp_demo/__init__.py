"""The ESP32 LED demo: five HomeLLaMA devices that are LEDs on an ESP32, reached through MQTT.

Term paper: Section V-C (ESP32 hardware prototype, Fig. 7).

    HomeLLaMA --REST--> Home Assistant --MQTT--> Mosquitto broker <--Wi-Fi--> ESP32 + 5 LEDs

DEVICES below is the one list everything is made from, so the parts can't drift apart:
  * the Home Assistant MQTT entities   ha_package_yaml()  -> esp_demo/homeassistant/homellama_esp.yaml
  * HomeLLaMA's demo home              esp_home()         -> devices/home_esp.json (run with --home esp)
  * the topic contract for the ESP     contract_markdown() (in ESP_DEMO.md)
  * the pretend ESP                    fake_esp.py, which behaves exactly like the board should

Each device has its own topics under homellama/esp1/<key>/. Home Assistant publishes commands to
the .../set topics; the ESP sets its LED and answers on the .../state topics (retained), so Home
Assistant always shows what the LEDs really do. The ESP also keeps homellama/esp1/availability at
"online" (its MQTT last will sets "offline"), so Home Assistant shows the devices as unavailable
when the board is off.
"""
import copy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "homellama/esp1"
AVAILABILITY = f"{BASE}/availability"
ONLINE, OFFLINE = "online", "offline"

DEVICES = [
    {"key": "living_room_light", "kind": "light", "entity": "light.esp_living_room_light",
     "ha_name": "ESP living room light", "name": "Living room lights", "led": 1,
     "replaces": ["light.ceiling_lights", "light.living_room_rgbww_lights"],
     "led_meaning": "brightness = the light's brightness, off when the light is off"},
    {"key": "bedroom_light", "kind": "light", "entity": "light.esp_bedroom_light",
     "ha_name": "ESP bedroom light", "name": "Bedroom light", "led": 2, "replaces": ["light.bed_light"],
     "led_meaning": "brightness = the light's brightness, off when the light is off"},
    {"key": "kitchen_light", "kind": "light", "entity": "light.esp_kitchen_light",
     "ha_name": "ESP kitchen light", "name": "Kitchen lights", "led": 3, "replaces": ["light.kitchen_lights"],
     "led_meaning": "brightness = the light's brightness, off when the light is off"},
    {"key": "living_room_fan", "kind": "fan", "entity": "fan.esp_living_room_fan",
     "ha_name": "ESP living room fan", "name": "Living room fan", "led": 4, "replaces": ["fan.living_room_fan"],
     "led_meaning": "brightness = the fan's speed, off when the fan is off"},
    {"key": "front_door", "kind": "lock", "entity": "lock.esp_front_door",
     "ha_name": "ESP front door", "name": "Front door lock", "led": 5, "replaces": ["lock.front_door"],
     "led_meaning": "on while UNLOCKED, off while LOCKED"},
]

# What each kind sends and answers. Levels are whole percentages, 0-100.
KINDS = {
    "light": {"commands": {"set": "ON or OFF", "brightness/set": "0-100 (0 means off)"},
              "states": {"state": "ON or OFF", "brightness/state": "0-100 (last level, kept while off)"},
              "start": {"state": "OFF", "level": 100}},
    "fan": {"commands": {"set": "ON or OFF", "speed/set": "0-100 (0 means off)"},
            "states": {"state": "ON or OFF", "speed/state": "0-100 (last speed, kept while off)"},
            "start": {"state": "OFF", "level": 100}},
    "lock": {"commands": {"set": "LOCK or UNLOCK"}, "states": {"state": "LOCKED or UNLOCKED"},
             "start": {"state": "LOCKED"}},
}


def topic(dev, leaf):
    return f"{BASE}/{dev['key']}/{leaf}"


def level_leaf(dev):
    return {"light": "brightness", "fan": "speed"}.get(dev["kind"])


def ha_package_yaml():
    """Home Assistant package: MQTT light/fan/lock entities for the five LEDs."""
    out = ["# HomeLLaMA ESP32 LED demo: made by `python -m homellama.esp_demo yaml`; do not edit by hand,",
           "# change DEVICES in homellama/esp_demo/__init__.py and regenerate. Topics: see ESP_DEMO.md.",
           "mqtt:"]
    for kind in ("light", "fan", "lock"):
        devs = [d for d in DEVICES if d["kind"] == kind]
        if not devs:
            continue
        out.append(f"  {kind}:")
        for d in devs:
            out += [f'    - name: "{d["ha_name"]}"',
                    f'      unique_id: "homellama_esp1_{d["key"]}"',
                    f'      command_topic: "{topic(d, "set")}"',
                    f'      state_topic: "{topic(d, "state")}"',
                    f'      availability_topic: "{AVAILABILITY}"',
                    f'      payload_available: "{ONLINE}"',
                    f'      payload_not_available: "{OFFLINE}"',
                    "      qos: 1"]
            if kind == "light":
                out += [f'      brightness_command_topic: "{topic(d, "brightness/set")}"',
                        f'      brightness_state_topic: "{topic(d, "brightness/state")}"',
                        "      brightness_scale: 100",
                        '      payload_on: "ON"',
                        '      payload_off: "OFF"']
            elif kind == "fan":
                out += [f'      percentage_command_topic: "{topic(d, "speed/set")}"',
                        f'      percentage_state_topic: "{topic(d, "speed/state")}"',
                        "      speed_range_min: 1",
                        "      speed_range_max: 100",
                        '      payload_on: "ON"',
                        '      payload_off: "OFF"']
            else:
                out += ['      payload_lock: "LOCK"',
                        '      payload_unlock: "UNLOCK"',
                        '      state_locked: "LOCKED"',
                        '      state_unlocked: "UNLOCKED"']
    return "\n".join(out) + "\n"


def esp_home(base):
    """HomeLLaMA's demo home: the normal demo home with the five ESP devices in place of the
    demo devices they stand for (so "the kitchen lights" means the LED, not a twin). Each ESP
    device keeps the categories, aliases and safety rules of what it replaces."""
    home = copy.deepcopy(base)
    by_id = {d["id"]: d for d in home["devices"]}
    replaced = {r for dev in DEVICES for r in dev["replaces"]}
    new = []
    for d in home["devices"]:
        dev = next((e for e in DEVICES if e["replaces"][0] == d["id"]), None)
        if dev is None:
            if d["id"] not in replaced:
                new.append(d)
            continue
        entry = copy.deepcopy(d)
        aliases = list(entry.get("aliases", []))
        for other in dev["replaces"][1:]:
            for a in by_id[other].get("aliases", []):
                if a not in aliases:
                    aliases.append(a)
        entry.update(id=dev["entity"], name=dev["name"], aliases=aliases,
                     demo_state="locked" if dev["kind"] == "lock" else "off",
                     esp_led=dev["led"])
        new.append(entry)
    home["devices"] = new
    home["name"] = "ESP demo home: 5 LEDs on an ESP32 (through MQTT) + Home Assistant's demo devices"
    return home


def contract_markdown():
    """The topic table for the ESP firmware."""
    rows = ["| LED | Device (Home Assistant entity) | Command topics (HA -> ESP) | State topics (ESP -> HA, retained) | LED shows |",
            "|---|---|---|---|---|"]
    for d in DEVICES:
        k = KINDS[d["kind"]]
        cmds = "<br>".join(f"`{topic(d, leaf)}`: {what}" for leaf, what in k["commands"].items())
        sts = "<br>".join(f"`{topic(d, leaf)}`: {what}" for leaf, what in k["states"].items())
        rows.append(f"| {d['led']} | {d['name']} (`{d['entity']}`) | {cmds} | {sts} | {d['led_meaning']} |")
    return "\n".join(rows)


class FakeBoard:
    """What the ESP must do, as plain logic (no network): handle(topic, payload) returns the
    (topic, payload) messages to publish, all retained. fake_esp.py wires it to MQTT; the real
    firmware should behave the same way."""

    def __init__(self):
        self.state = {d["key"]: dict(KINDS[d["kind"]]["start"]) for d in DEVICES}

    def boot(self):
        """Messages to publish right after connecting: online + every device's state."""
        msgs = [(AVAILABILITY, ONLINE)]
        for d in DEVICES:
            msgs += self._report(d)
        return msgs

    def subscriptions(self):
        return [f"{BASE}/+/set", f"{BASE}/+/+/set"]

    def _report(self, d):
        s = self.state[d["key"]]
        msgs = [(topic(d, "state"), s["state"])]
        if level_leaf(d):
            msgs.append((topic(d, f"{level_leaf(d)}/state"), str(s["level"])))
        return msgs

    def handle(self, t, payload):
        payload = payload.strip()
        for d in DEVICES:
            s = self.state[d["key"]]
            if t == topic(d, "set"):
                p = payload.upper()
                if d["kind"] == "lock" and p in ("LOCK", "UNLOCK"):
                    s["state"] = "LOCKED" if p == "LOCK" else "UNLOCKED"
                elif d["kind"] != "lock" and p in ("ON", "OFF"):
                    s["state"] = p
                else:
                    return []                                   # unknown payload: ignore
                return self._report(d)
            if level_leaf(d) and t == topic(d, f"{level_leaf(d)}/set"):
                try:
                    n = max(0, min(100, round(float(payload))))
                except ValueError:
                    return []
                if n == 0:
                    s["state"] = "OFF"
                else:
                    s["state"], s["level"] = "ON", n
                return self._report(d)
        return []

    def led_duty(self, key):
        """How bright the LED is, 0-100 %."""
        d = next(e for e in DEVICES if e["key"] == key)
        s = self.state[key]
        if d["kind"] == "lock":
            return 100 if s["state"] == "UNLOCKED" else 0
        return s["level"] if s["state"] == "ON" else 0


def write_generated(root=None):
    """Regenerate the Home Assistant package and devices/home_esp.json from DEVICES."""
    root = Path(root) if root else HERE.parent
    (HERE / "homeassistant").mkdir(exist_ok=True)
    (HERE / "homeassistant" / "homellama_esp.yaml").write_text(ha_package_yaml(), encoding="utf-8")
    base = json.loads((root / "devices" / "home.json").read_text(encoding="utf-8"))
    (root / "devices" / "home_esp.json").write_text(json.dumps(esp_home(base), indent=2, ensure_ascii=False) + "\n",
                                                    encoding="utf-8")
