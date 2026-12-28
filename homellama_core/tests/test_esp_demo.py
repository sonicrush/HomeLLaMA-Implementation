"""The ESP32 LED demo: generated files stay in step with DEVICES, the demo home keeps the safety
rules, and the pretend board follows the topic contract."""
import json

from homellama.config import DEFAULT_HOME, ESP_HOME, HOME_SHORTCUTS
from homellama.devices import Home
from homellama.devices.checks import enforce_guest, validate
from homellama.devices.controller import service_call
from homellama.esp_demo import (AVAILABILITY, DEVICES, HERE, KINDS, ONLINE, FakeBoard, contract_markdown, esp_home,
                                ha_package_yaml, topic)


def test_generated_files_match_the_device_list():
    assert (HERE / "homeassistant" / "homellama_esp.yaml").read_text() == ha_package_yaml()
    base = json.loads(DEFAULT_HOME.read_text())
    assert json.loads(ESP_HOME.read_text()) == esp_home(base)


def test_the_demo_home_swaps_in_the_leds_and_keeps_the_rules():
    home = Home(ESP_HOME)
    esp = {i: d for i, d in home.devices.items() if d.get("esp_led")}
    assert sorted(d["esp_led"] for d in esp.values()) == [1, 2, 3, 4, 5]
    replaced = {r for d in DEVICES for r in d["replaces"]}
    assert not replaced & set(home.devices)                       # no twin named "kitchen lights"
    assert len({d["name"].lower() for d in home.devices.values()}) == len(home.devices)
    lock = home.devices["lock.esp_front_door"]
    assert "unlock" in lock["confirm"] and "unlock" in lock["guest_blocked"]
    assert "cover.garage_door" in home.devices and "lock.kitchen_door" in home.devices
    assert HOME_SHORTCUTS["esp"] == ESP_HOME


def test_homellama_actions_become_the_right_service_calls():
    home = Home(ESP_HOME)
    acts = [{"device": "light.esp_living_room_light", "action": "set_brightness", "value": 60},
            {"device": "fan.esp_living_room_fan", "action": "set_speed", "value": 40},
            {"device": "lock.esp_front_door", "action": "unlock"}]
    ok, problems = validate(home, set(home.devices), acts)[:2]
    assert problems == [] and len(ok) == 3
    assert [a.get("confirm") for a in ok] == [False, False, True]
    assert service_call(home, ok[0]) == ("light.turn_on", {"entity_id": "light.esp_living_room_light", "brightness_pct": 60})
    assert service_call(home, ok[1]) == ("fan.set_percentage", {"entity_id": "fan.esp_living_room_fan", "percentage": 40})
    allowed, blocked = enforce_guest(home, ok, True)
    assert [a["device"] for a in allowed] == ["light.esp_living_room_light", "fan.esp_living_room_fan"] and blocked


def test_the_board_follows_the_contract():
    b = FakeBoard()
    boot = dict(b.boot())
    assert boot[AVAILABILITY] == ONLINE and boot[topic(DEVICES[0], "state")] == "OFF"
    assert boot[topic(DEVICES[4], "state")] == "LOCKED"
    light, fan, lock = DEVICES[0], DEVICES[3], DEVICES[4]
    assert dict(b.handle(topic(light, "brightness/set"), "60")) == {topic(light, "state"): "ON", topic(light, "brightness/state"): "60"}
    assert b.led_duty(light["key"]) == 60
    assert dict(b.handle(topic(light, "set"), "OFF"))[topic(light, "state")] == "OFF" and b.led_duty(light["key"]) == 0
    assert dict(b.handle(topic(light, "set"), "ON"))[topic(light, "brightness/state")] == "60"      # remembers its level
    assert dict(b.handle(topic(light, "brightness/set"), "0"))[topic(light, "state")] == "OFF"
    assert dict(b.handle(topic(fan, "speed/set"), "40")) == {topic(fan, "state"): "ON", topic(fan, "speed/state"): "40"}
    assert dict(b.handle(topic(lock, "set"), "UNLOCK")) == {topic(lock, "state"): "UNLOCKED"} and b.led_duty(lock["key"]) == 100
    assert b.handle(topic(lock, "set"), "OPEN") == [] and b.handle(topic(light, "brightness/set"), "bright") == []
    assert b.handle("homellama/esp1/garage/set", "ON") == []


def test_every_command_topic_is_covered_by_the_subscriptions():
    subs = FakeBoard().subscriptions()

    def matches(pattern, t):
        p, s = pattern.split("/"), t.split("/")
        return len(p) == len(s) and all(a in ("+", b) for a, b in zip(p, s))

    for d in DEVICES:
        for leaf in KINDS[d["kind"]]["commands"]:
            assert any(matches(p, topic(d, leaf)) for p in subs), topic(d, leaf)
    table = contract_markdown()
    assert all(d["entity"] in table and f"| {d['led']} |" in table for d in DEVICES)


# --- ids the model writes slightly wrong (seen on the phone page with a new profile) -------------
def test_near_miss_ids_resolve_to_the_one_listed_device():
    from homellama.devices import Home
    from homellama.devices.checks import validate
    home = Home(ESP_HOME)
    listed = ["light.esp_kitchen_light", "light.esp_living_room_light", "lock.esp_front_door"]
    for wrong in ("light.kitchen_light", "light.kitchen", "light.kitchen_lights", "light.esp_kitchen", "Kitchen lights"):
        ok, problems = validate(home, listed, [{"device": wrong, "action": "turn_on"}])
        assert ok == [{"device": "light.esp_kitchen_light", "action": "turn_on", "confirm": False}], wrong
        assert problems == []
    ok, problems = validate(home, listed, [{"device": "light.living_room", "action": "turn_off"}])
    assert ok[0]["device"] == "light.esp_living_room_light"
    ok, problems = validate(home, listed, [{"device": "lock.front_door", "action": "unlock"}])
    assert ok[0]["device"] == "lock.esp_front_door" and ok[0]["confirm"] is True


def test_near_miss_ids_are_not_guessed_when_unclear():
    from homellama.devices import Home
    from homellama.devices.checks import validate
    home = Home(ESP_HOME)
    listed = ["light.esp_kitchen_light", "light.esp_living_room_light"]
    for wrong in ("light.bedroom", "light.light", "switch.kitchen_light", "light."):
        ok, problems = validate(home, listed, [{"device": wrong, "action": "turn_on"}])
        assert ok == [] and problems == [f"unknown device {wrong!r}"], wrong
    ok, problems = validate(home, ["light.esp_kitchen_light"], [{"device": "light.esp_bedroom_light", "action": "turn_on"}])
    assert ok == [] and "was not in the device list" in problems[0]     # a real device, but not for this command


def test_phone_style_command_with_a_new_profile_plans_the_esp_light(tmp_path):
    from fakes import FakeStage
    from homellama.app import HomeLLaMA
    from homellama.devices import Home
    from homellama.preferences import PreferenceStore
    prefs = PreferenceStore(tmp_path / "profiles")
    prefs.create("teammate")
    step1 = FakeStage({"kitchen": "{smart light}"})
    step3 = FakeStage({"Command: turn on the kitchen lights": '[{"device": "light.kitchen_light", "action": "turn_on"}]'})
    app = HomeLLaMA(Home(ESP_HOME), step1, step3, prefs=prefs)
    r = app.plan("turn on the kitchen lights", "teammate")
    assert r["actions"] == [{"device": "light.esp_kitchen_light", "action": "turn_on", "confirm": False}]
    assert r["problems"] == []


# --- the "turn off all esp demo devices" shortcut ---------------------------------------------
class NoModel:
    def __call__(self, *a, **k):
        raise AssertionError("the shortcut must not call the model")


def test_esp_off_phrases():
    from homellama.slm.shortcuts import esp_off
    home = Home(ESP_HOME)
    want = [("light.esp_living_room_light", "turn_off"), ("light.esp_bedroom_light", "turn_off"),
            ("light.esp_kitchen_light", "turn_off"), ("fan.esp_living_room_fan", "turn_off"),
            ("lock.esp_front_door", "lock")]
    for said in ("turn off all esp demo devices", "Turn off all ESP demo devices.", "TURN OFF ALL E S P DEMO DEVICES",
                 "switch off the esp", "turn off all the demo devices", "ESP off", "power down the board",
                 "turn all the LEDs off", "please turn off every device on the e.s.p. board"):
        acts = esp_off(home, said)
        assert acts is not None and [(a["device"], a["action"]) for a in acts] == want, said
    for said in ("turn off the kitchen lights", "turn on all esp demo devices", "turn off all the lights",
                 "what is the esp", "dim the board"):
        assert esp_off(home, said) is None, said
    assert esp_off(Home(DEFAULT_HOME), "turn off all esp demo devices") is None      # no ESP in this home


def test_esp_off_plans_without_the_model_and_is_not_learned(tmp_path):
    from homellama.app import HomeLLaMA
    from homellama.preferences import PreferenceStore
    prefs = PreferenceStore(tmp_path / "profiles")
    prefs.create("teammate")
    app = HomeLLaMA(Home(ESP_HOME), NoModel(), NoModel(), prefs=prefs)
    r = app.plan("turn off all esp demo devices", "teammate")
    assert r["shortcut"] == "esp_off" and r["problems"] == [] and len(r["actions"]) == 5
    assert all(a["confirm"] is False for a in r["actions"])
    assert app.planner.learn(r) is None and prefs.similar_examples("teammate", "turn off all esp demo devices") == []
    guest = app.plan("turn off all esp demo devices", None)                     # locking is fine for guests
    assert len(guest["actions"]) == 5 and guest["problems"] == []
