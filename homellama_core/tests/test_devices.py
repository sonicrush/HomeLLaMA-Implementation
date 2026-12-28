"""Module 4: matching (step 2), checks (step 4), guest rules, service calls, Home Assistant client."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fakes import FakeStage
from homellama.app import HomeLLaMA
from homellama.devices import (HomeAssistant, check_ha, describe_state, enforce_guest, match_devices,
                               service_call, validate)
from homellama.preferences import PreferenceStore
from homellama.slm import load_step1_system_prompt, parse_set


def test_categories_come_from_the_training_vocabulary(home):
    vocab = parse_set(load_step1_system_prompt())
    bad = {c for d in home.devices.values() for c in d["categories"] if c not in vocab}
    assert len(home.devices) == 18 and not bad


def test_step2_matching(home):
    ids = [x["id"] for x in match_devices(home, {"smart light"}, "turn off the kitchen lights")]
    assert "light.kitchen_lights" in ids and all(i.startswith("light.") for i in ids), ids
    m = match_devices(home, set(), "Preheat the oven to 200 degrees")
    assert [x["id"] for x in m] == ["climate.hvac"] and m[0]["why"] == ["named"]
    assert {"media_player.lounge_room"} <= {x["id"] for x in match_devices(home, {"smart tv"}, "movie time")}
    assert match_devices(home, {"smart oven"}, "start charging my electric car") == []


def test_devices_named_in_a_correction_are_matched(home):
    m = match_devices(home, {"smart light"}, "Make the living room cozy",
                      "only the lamp at 30% and close the living room blinds")
    assert "cover.living_room_window" in [x["id"] for x in m]
    assert "cover.living_room_window" not in [x["id"] for x in match_devices(home, {"smart light"}, "Make the living room cozy")]


def test_step4_checks(home):
    allowed = {"climate.hvac", "light.bed_light", "media_player.living_room", "lock.kitchen_door", "cover.kitchen_window"}
    ok, probs = validate(home, allowed, [
        {"device": "climate.hvac", "action": "set_temperature", "value": "22°C"},
        {"device": "climate.hvac", "action": "set_temperature", "value": 200},
        {"device": "climate.hvac", "action": "set_mode", "value": "COOL"},
        {"device": "climate.hvac", "action": "set_mode", "value": "turbo"},
        {"device": "light.bed_light", "action": "set_brightness", "value": "30%"},
        {"device": "light.bed_light", "action": "set_brightness", "value": "30"},
        {"device": "light.bed_light", "action": "explode"},
        {"device": "light.kitchen_lights", "action": "turn_on"},
        {"device": "light.nowhere", "action": "turn_on"},
        {"device": "media_player.living_room", "action": "set_volume", "value": 40},
        {"device": "lock.kitchen_door", "action": "unlock", "value": 5},
        {"device": "cover.kitchen_window", "action": "set_position", "value": 50},
        "turn everything off",
    ])
    assert [(o["device"], o["action"], o.get("value")) for o in ok] == [
        ("climate.hvac", "set_temperature", 22), ("climate.hvac", "set_mode", "cool"),
        ("light.bed_light", "set_brightness", 30), ("media_player.living_room", "set_volume", 40),
        ("lock.kitchen_door", "unlock", None)]
    assert ok[-1]["confirm"] is True and ok[0]["confirm"] is False
    assert len(probs) == 7
    ok, probs = validate(home, allowed, [{"device": "Bed light", "action": "Turn Off"},
                                         {"device": "AC / heating", "action": "set_hvac_mode", "value": "heat"}])
    assert [(o["device"], o["action"]) for o in ok] == [("light.bed_light", "turn_off"), ("climate.hvac", "set_mode")]


def test_a_value_on_an_action_without_one_upgrades_it(home):
    ok, _ = validate(home, {"light.kitchen_lights", "cover.living_room_window", "cover.kitchen_window"}, [
        {"device": "light.kitchen_lights", "action": "turn_on", "value": 50},
        {"device": "cover.living_room_window", "action": "open", "value": 30},
        {"device": "cover.kitchen_window", "action": "open", "value": 30}])
    assert [(o["device"], o["action"], o.get("value")) for o in ok] == [
        ("light.kitchen_lights", "set_brightness", 50), ("cover.living_room_window", "set_position", 30),
        ("cover.kitchen_window", "open", None)]


def test_playlists(home):
    assert home.describe_action_option("media_player.living_room", "play_playlist") == "play_playlist(name)"
    assert "play_playlist" not in home.devices["media_player.kitchen"]["actions"]
    ok, probs = validate(home, {"media_player.living_room"}, [
        {"device": "media_player.living_room", "action": "play_playlist", "value": " Lo-fi Beats "},
        {"device": "media_player.living_room", "action": "play_playlist", "value": 5}])
    assert ok[0]["value"] == "Lo-fi Beats" and len(probs) == 1
    assert home.describe_planned(ok[0]) == 'Living room speaker -> play playlist "Lo-fi Beats"'


def test_guest_rules(home):
    kept, blocked = enforce_guest(home, [{"device": "lock.kitchen_door", "action": "unlock"},
                                         {"device": "lock.front_door", "action": "lock"},
                                         {"device": "cover.garage_door", "action": "open"},
                                         {"device": "cover.garage_door", "action": "close"}], True)
    assert [(k["device"], k["action"]) for k in kept] == [("lock.front_door", "lock"), ("cover.garage_door", "close")]
    assert len(blocked) == 2
    assert enforce_guest(home, [{"device": "lock.kitchen_door", "action": "unlock"}], False)[0]


def test_service_calls(home):
    assert service_call(home, {"device": "media_player.living_room", "action": "set_volume", "value": 40}) == \
        ("media_player.volume_set", {"entity_id": "media_player.living_room", "volume_level": 0.4})
    assert service_call(home, {"device": "light.bed_light", "action": "set_brightness", "value": 30}) == \
        ("light.turn_on", {"entity_id": "light.bed_light", "brightness_pct": 30})
    assert service_call(home, {"device": "cover.garage_door", "action": "close"}) == \
        ("cover.close_cover", {"entity_id": "cover.garage_door"})
    assert service_call(home, {"device": "lock.front_door", "action": "get_state"}) is None
    assert service_call(home, {"device": "media_player.living_room", "action": "play_playlist", "value": "Lo-fi Beats"}) == \
        ("media_player.play_media", {"entity_id": "media_player.living_room", "media_content_id": "Lo-fi Beats",
                                     "media_content_type": "playlist"})


# --- Home Assistant client against a small fake server --------------------------------
TOKEN = "test-token-123"
STATES = {
    "light.kitchen_lights": {"entity_id": "light.kitchen_lights", "state": "on", "attributes": {"brightness": 180}},
    "climate.hvac": {"entity_id": "climate.hvac", "state": "cool", "attributes": {"temperature": 21, "current_temperature": 22}},
    "media_player.living_room": {"entity_id": "media_player.living_room", "state": "playing", "attributes": {"volume_level": 1.0}},
    "lock.front_door": {"entity_id": "lock.front_door", "state": "locked", "attributes": {}},
}


@pytest.fixture
def fake_ha():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _auth(self):
            if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                self._send(401, {"message": "unauthorized"})
                return False
            return True

        def do_GET(self):
            if not self._auth():
                return
            if self.path == "/api/":
                return self._send(200, {"message": "API running."})
            if self.path == "/api/states":
                return self._send(200, list(STATES.values()))
            if self.path.startswith("/api/states/"):
                eid = self.path.split("/")[-1]
                return self._send(200, STATES[eid]) if eid in STATES else self._send(404, {"message": "not found"})
            self._send(404, {})

        def do_POST(self):
            if not self._auth():
                return
            n = int(self.headers.get("Content-Length", 0))
            calls.append((self.path, json.loads(self.rfile.read(n) or b"{}")))
            self._send(200, [])

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", calls
    srv.shutdown()


def test_home_assistant_client(home, fake_ha, tmp_path, capsys):
    url, calls = fake_ha
    ha = HomeAssistant(url, TOKEN)
    assert ha.ping()["message"] == "API running."
    assert describe_state("light", ha.state("light.kitchen_lights")) == "on, brightness 71%"
    assert describe_state("climate", ha.state("climate.hvac")) == "cool, set to 21°C, room 22°C"
    assert describe_state("media_player", ha.state("media_player.living_room")) == "playing, volume 100%"

    step1 = FakeStage({"AC to 22": "{smart climate control}"})
    step3 = FakeStage({"Command: Set the AC to 22": 'Sure: [{"device": "climate.hvac", "action": "set_temperature", "value": 22}]'})
    live = HomeLLaMA(home, step1, step3, ha=ha, prefs=PreferenceStore(tmp_path / "profiles"))
    r = live.plan("Set the AC to 22 degrees")
    assert "now: set to 21°C, room 22°C" in step3.calls[-1]
    assert live.execute(r["actions"], allow_confirm=True)[0]["status"] == "done"
    assert calls[-1] == ("/api/services/climate/set_temperature", {"entity_id": "climate.hvac", "temperature": 22})
    res = live.execute([{"device": "lock.front_door", "action": "get_state", "confirm": False}], allow_confirm=True)
    assert res[0]["status"] == "answered" and res[0]["detail"] == "locked"

    with pytest.raises(RuntimeError) as err:
        HomeAssistant(url, "wrong").ping()
    assert "401" in str(err.value) and "wrong" not in str(err.value)
    check_ha(home, ha)
    assert "MISSING" in capsys.readouterr().out
