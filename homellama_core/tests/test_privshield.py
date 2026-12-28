"""Module 6: PrivShield's steps, with a stand-in local model and a fake cloud (no network)."""
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fakes import FakeStage
from homellama.privshield import (CloudError, OpenAICompatibleCloud, PrivShield, SimulatedCloud, cloud_options,
                                  decoys, leaks, make_cloud, parse_reply, rewrite, rule_rewrite, scrub,
                                  user_corrections)
from homellama.privshield.disguise import load_decoys, vary
from homellama.slm.prompts import CLOUD_PREFIX

NAMES = ["Mariam", "user_1"]


class RecordingCloud(SimulatedCloud):
    """Simulated cloud that keeps every query it receives."""

    def __init__(self, reply=None):
        self.queries, self.reply = [], reply

    def ask(self, system, user):
        self.queries.append((system, user))
        return self.reply(user) if self.reply else SimulatedCloud.ask(self, system, user)


def test_scrub_and_leaks():
    t = "Hey, this is Mariam, call 012 3456 7890 or mm@example.com and set the AC to 22 for user_1"
    clean = scrub(t, NAMES)
    assert "Mariam" not in clean and "3456" not in clean and "@" not in clean and "user_1" not in clean
    assert "AC to 22" in clean and leaks(clean, NAMES) == []
    assert leaks("Mariam's lamp", NAMES) == ["Mariam"]
    assert scrub("set lights to 20 30 percent") == "set lights to 20 30 percent"   # short numbers stay


def test_rewrite_uses_the_local_model_then_checks_it():
    stage = FakeStage({"Command:": "Rewritten command: Make the living room cozy for Mariam"})
    text, by = rewrite(stage, "Umm could you make the living room cozy for Mariam please", ["lamp only"], NAMES)
    assert by == "local model" and text == "Make the living room cozy for"
    assert "Corrections, oldest first:\n- lamp only" in stage.calls[0]
    assert "Mariam" not in stage.calls[0]                   # names never even reach the local prompt


def test_rewrite_falls_back_to_rules():
    bad = FakeStage({"Command:": '[{"device": "x"}]'})
    text, by = rewrite(bad, "Please turn off the bedroom lights", ["actually set them to 30%"])
    assert by == "rules" and text == "Turn off the bedroom lights, but set them to 30%"
    assert rule_rewrite("um can you open the blinds") == "Open the blinds"
    assert rewrite(None, "Open the blinds")[1] == "rules"


def test_decoys_come_from_the_model_and_are_topped_up():
    stage = FakeStage({"Situations": "1. Start the coffee machine at seven\n2. Turn off the bedroom lights\n"
                                     "- Water the tomatoes in the garden\nMariam wants the TV on\nok"})
    got, from_model = decoys(stage, "Turn off the bedroom lights", 4, NAMES, random.Random(1), live=2)
    assert from_model == 2 and len(got) == 4
    assert got[:2] == ["Start the coffee machine at seven", "Water the tomatoes in the garden"]
    assert all("bedroom lights" not in g and "Mariam" not in g for g in got)
    assert len(set(got)) == 4
    assert len(decoys(None, "Open the blinds", 9, rng=random.Random(2))[0]) == 9


def test_most_decoys_come_from_the_ready_made_file():
    pool = load_decoys()
    assert len(pool) >= 900 and len(set(pool)) == len(pool)
    assert all(3 <= len(c.split()) <= 20 and not c.endswith(".") and "{" not in c for c in pool)
    stage = FakeStage({"Situations": "Start the coffee machine at seven\nWater the tomatoes in the garden\nextra line"})
    got, from_model = decoys(stage, "Make the living room cozy", 9, rng=random.Random(3), live=2)
    assert from_model == 2 and len(got) == 9 and len(stage.calls) == 1
    assert "Situations:\n1. " in stage.calls[0] and "\n3. " not in stage.calls[0]     # asks for 2 only
    got, from_model = decoys(stage, "Make the living room cozy", 9, rng=random.Random(3), live=0)
    assert from_model == 0 and len(got) == 9 and len(stage.calls) == 1                # no model call at all
    rng = random.Random(4)
    assert {vary("Set the thermostat to 21 degrees", rng) for _ in range(20)} != {"Set the thermostat to 21 degrees"}
    assert vary("Preheat the oven to 180 degrees", random.Random(1)).endswith("0 degrees")


def test_parse_reply_json_and_lines():
    ids = {"482", "117", "903"}
    assert parse_reply('```json\n{"482": "Lights on.", "117": "Blinds open.", "999": "x"}\n```', ids) == \
        {"482": "Lights on.", "117": "Blinds open."}
    assert parse_reply('{"[903]": ["Fan on", "AC 22"]}', ids) == {"903": "Fan on; AC 22"}
    assert parse_reply("[482] Turn on the lamp\n117: Close the blinds\n", ids) == \
        {"482": "Turn on the lamp", "117": "Close the blinds"}
    assert parse_reply("no idea", ids) == {}


def test_user_corrections_skip_cloud_and_system_notes():
    advice = ["lamp only", f"{CLOUD_PREFIX} (from X): do Y",
              "User declined cloud assistance; produce your best local plan.", " "]
    assert user_corrections(advice) == ["lamp only"]


def make_shield(cloud=None, n=4, seed=7):
    rew = FakeStage({"Command:": "Make the living room cozy"})
    dec = FakeStage({"Situations": "Start the coffee machine at seven\nWater the tomatoes in the garden\n"
                                   "Turn the porch light on for a delivery\nSet the nursery heater to 24 degrees"})
    return PrivShield(cloud or RecordingCloud(), rew, dec, n_decoys=n, private_terms=lambda: NAMES,
                      rng=random.Random(seed)), rew, dec


def test_the_cloud_sees_only_the_shuffled_disguised_commands(tmp_path):
    cloud = RecordingCloud()
    shield, rew, dec = make_shield(cloud)
    shield.log_path = tmp_path / "privshield.jsonl"
    d = shield.prepare("Mariam wants the living room cozy", ["only the lamp"])
    assert len(d.lines) == 5 and len({i for i, _ in d.lines}) == 5
    assert dict(d.lines)[d.real_id] == "Make the living room cozy"
    assert [v["yours"] for v in d.view()["lines"]].count(True) == 1
    assert cloud.queries == []                                   # prepare sends nothing
    advice = shield.consult_cloud("Mariam wants the living room cozy", ["only the lamp"])
    system, sent = cloud.queries[0]
    assert sent == d.query() and "Mariam" not in sent and "user_1" not in sent and "only the lamp" not in sent
    assert "light." not in sent and "profile" not in sent.lower()    # no device ids, no profile
    assert advice.startswith(f"{CLOUD_PREFIX} (from Simulated cloud (offline), via PrivShield): ")
    assert "lamp" in advice.lower() and len(rew.calls) == 1 and len(dec.calls) == 0   # decoys all from the pool
    row = json.loads(shield.log_path.read_text())
    assert row["real_id"] == d.real_id and row["suggestion"] in advice and row["answered"] == 5
    assert shield.last["disguise"]["rewritten"] == "Make the living room cozy"


def test_ids_and_order_change_each_time():
    shield, _, _ = make_shield(seed=None)
    shield.rng = random.SystemRandom()
    seen = {tuple(shield.prepare("Make the living room cozy").lines) for _ in range(6)}
    assert len(seen) > 1


def test_a_missing_answer_or_offline_cloud_is_an_error():
    shield, _, _ = make_shield(RecordingCloud(reply=lambda q: '{"1": "x"}'))
    with pytest.raises(CloudError, match="no plan for our command"):
        shield.consult_cloud("Make the living room cozy")
    assert shield.prepared is None
    off = PrivShield(None)
    assert not off.available and "off" in off.status()
    with pytest.raises(CloudError):
        off.consult_cloud("x")


def test_a_leak_stops_the_query(monkeypatch):
    # scrubbing removes known names first; this last check is for anything that slips past it
    from homellama.privshield import shield as shield_mod
    monkeypatch.setattr(shield_mod, "rewrite", lambda *a: ("Open the blinds for Mariam", "local model"))
    cloud = RecordingCloud()
    shield, _, _ = make_shield(cloud)
    with pytest.raises(CloudError, match="nothing was sent"):
        shield.consult_cloud("Open the blinds")
    assert cloud.queries == []


# --- the real client, against a fake server on this computer --------------------------------------

class FakeAPI(BaseHTTPRequestHandler):
    seen = []
    status = 200

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeAPI.seen.append({"auth": self.headers.get("Authorization"), "body": body, "path": self.path})
        if FakeAPI.status != 200:
            self.send_response(FakeAPI.status)
            self.end_headers()
            return
        ids = [line[1:4] for line in body["messages"][1]["content"].splitlines() if line.startswith("[")]
        answer = "<think>hmm</think>" + json.dumps({i: f"plan {i}" for i in ids})
        out = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def api(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), FakeAPI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    FakeAPI.seen, FakeAPI.status = [], 200
    (tmp_path / "zai_key").write_text("secret-key\n")
    # plain HTTP is accepted only for this computer's own address, i.e. this fake server
    yield OpenAICompatibleCloud("zai", key_dir=tmp_path, timeout=5,
                                base_url=f"http://127.0.0.1:{server.server_port}/v4")
    server.shutdown()


def test_the_client_sends_the_key_and_reads_the_answer(api):
    reply = api.ask("system text", "Commands:\n[123] Open the blinds\n[456] Fan on")
    assert json.loads(reply) == {"123": "plan 123", "456": "plan 456"}       # thinking removed
    sent = FakeAPI.seen[0]
    assert sent["auth"] == "Bearer secret-key" and sent["path"] == "/v4/chat/completions"
    assert sent["body"]["model"] == "glm-4.7-flash" and sent["body"]["thinking"] == {"type": "disabled"}


def test_client_errors_are_plain_and_keyless(api):
    FakeAPI.status = 401
    with pytest.raises(CloudError) as e:
        api.ask("s", "u")
    assert "HTTP 401: check the key" in str(e.value) and "secret" not in str(e.value)
    api.key_file.unlink()
    assert not api.available and "no key yet" in api.status()
    with pytest.raises(CloudError, match="no API key"):
        api.ask("s", "u")


def test_make_cloud_and_options(tmp_path):
    assert make_cloud("off", key_dir=tmp_path) is None and make_cloud("auto", key_dir=tmp_path) is None
    assert make_cloud("simulated").available
    (tmp_path / "gemini_key").write_text("SECRETKEY123")
    c = make_cloud("auto", key_dir=tmp_path)
    assert c.name == "gemini" and c.model == "gemini-flash-latest" and c.available
    assert make_cloud("zai", "glm-4.5-flash", key_dir=tmp_path).label == "Z.ai GLM-4.7-Flash (glm-4.5-flash)"
    with pytest.raises(ValueError):
        make_cloud("chatgpt")
    opts = {o["name"]: o for o in cloud_options(tmp_path)}
    assert opts["gemini"]["ready"] and not opts["zai"]["ready"] and "SECRETKEY123" not in json.dumps(opts)
    c = make_cloud("gemini", key_dir=tmp_path)
    c.base_url = "https://evil.example.com/v1"
    with pytest.raises(CloudError, match="refusing to send the key"):
        c.ask("s", "u")
