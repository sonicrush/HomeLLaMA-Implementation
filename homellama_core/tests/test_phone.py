"""The phone page's server, called over HTTP like a phone would: the secret link, one conversation per
open page, voice setup, typed commands, and the voice-only yes for risky actions. A stand-in model and
Module 1, the team's real Module 5 (skipped when interaction_manager isn't installed)."""
import http.client
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("interaction_manager")

from fakes import FakeStage  # noqa: E402
from homellama.app import HomeLLaMA  # noqa: E402
from homellama.devices import Home  # noqa: E402
from homellama.config import ESP_HOME  # noqa: E402
from homellama.integration.assistant import LinkedAssistant  # noqa: E402
from homellama.integration.voice import VoiceInput  # noqa: E402
from homellama.preferences import PreferenceStore  # noqa: E402
from homellama.remote import AccessKey, Limiter, PhoneServer, RemoteHub, SETUP_SENTENCES, led_level  # noqa: E402
from homellama.remote.audio import samples_to_wav, wav_to_samples  # noqa: E402
from homellama.remote.hub import SAY_YES  # noqa: E402
from homellama.ui.server import Worker  # noqa: E402

CHAT_A, CHAT_B = "a" * 32, "b" * 32
CLIP = samples_to_wav(np.zeros(16000, dtype=np.float32) + 0.01)


class FakeRecognizer:
    def __init__(self):
        self.prints, self.queue, self.enrolled_clips = {}, [], []
        self.config = SimpleNamespace(speaker_id=SimpleNamespace(threshold=0.30, min_identify_speech_seconds=0.8))

    def recognize(self, samples, sr):
        assert sr == 16000 and samples.dtype == np.float32
        return self.queue.pop(0)

    def list_users(self):
        return sorted(self.prints)

    def register_user(self, user_id, samples, sr):
        self.enrolled_clips.append(len(samples))
        self.prints[user_id] = self.prints.get(user_id, 0) + 1
        return {"num_embeddings": self.prints[user_id], "speech_seconds": 3.0}

    def remove_user(self, user_id):
        return self.prints.pop(user_id, None) is not None


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def phone(home, tmp_path):
    step1 = FakeStage({"kitchen": "{smart light}", "back door": "{smart lock}", "music": "{smart speaker}"})
    step3 = FakeStage({
        "Command: Turn off the kitchen lights": '[{"device": "light.kitchen_lights", "action": "turn_off"}]',
        "Command: Turn on the kitchen lights": '[{"device": "light.kitchen_lights", "action": "turn_on"}]',
        "Command: Unlock the back door": '[{"device": "lock.kitchen_door", "action": "unlock"}]'})
    prefs = PreferenceStore(tmp_path / "profiles")
    prefs.create("user_1")
    app = HomeLLaMA(home, step1, step3, prefs=prefs)
    rec = FakeRecognizer()
    rec.prints["user_1"] = 3
    voice = VoiceInput(rec, record=lambda s, sr: pytest.fail("the phone page never records on the Mac"),
                       seconds=5, threshold=0.30)

    def make_linked():
        return LinkedAssistant.build(app, log_path=tmp_path / "log.jsonl", records_path=str(tmp_path / "rec.jsonl"),
                                     terminal=False, manager_config={"prevent_duplicate_execution": False})

    clock = Clock()
    key = AccessKey(tmp_path / "remote_key")
    server = PhoneServer(Worker(), access=key, port=0).start()
    wall = [5000.0]
    server.ready(RemoteHub(app, voice, "", "dry run", make_linked, clock=clock, allow_file=tmp_path / "allow.json",
                           wall=lambda: wall[0]))
    port = server.httpd.server_address[1]

    def raw(method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        r = conn.getresponse()
        data = r.read()
        conn.close()
        return r.status, dict(r.getheaders()), data

    cookie = f"homellama_access={key.cookie_value()}"

    def call(method, path, body=None, chat=CHAT_A, expect=200, wav=None):
        headers = {"Cookie": cookie, "X-Chat": chat}
        data = None
        if wav is not None:
            headers["Content-Type"], data = "audio/wav", wav
        elif body is not None:
            headers["Content-Type"], data = "application/json", json.dumps(body)
        code, _, out = raw(method, path, data, headers)
        assert code == expect, (path, code, out[:300])
        return json.loads(out)

    def spoken(text, user="user_1", chat=CHAT_A, score=0.8, expect=200, speech=2.0):
        known = user != "guest"
        rec.queue.append(SimpleNamespace(transcript=text, user_id=user if known else None, is_known_speaker=known,
                                         speaker_confidence=score if known else 0.1, speech_seconds=speech))
        return call("POST", "/api/voice", wav=CLIP, chat=chat, expect=expect)

    yield SimpleNamespace(raw=raw, call=call, spoken=spoken, app=app, rec=rec, key=key, clock=clock,
                          server=server, prefs=prefs, wall=wall, allow=tmp_path / "allow.json")
    server.stop()


# --- the secret link ------------------------------------------------------------------------
def test_without_the_link_nothing_opens(phone):
    for path in ("/", "/phone.js", "/?k=wrong-secret-value"):
        code, headers, body = phone.raw("GET", path)
        assert code == 401 and b"needs its link" in body and b"HomeLLaMA" in body
        assert headers["Referrer-Policy"] == "no-referrer"
    code, _, body = phone.raw("GET", "/api/status", headers={"X-Chat": CHAT_A})
    assert code == 401 and b"expired" in body


def test_the_link_swaps_the_secret_for_a_cookie(phone):
    code, headers, _ = phone.raw("GET", f"/?k={phone.key.secret}")
    assert code == 303 and headers["Location"] == "/"
    cookie = headers["Set-Cookie"]
    assert phone.key.secret not in cookie and phone.key.cookie_value() in cookie
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and "Secure" not in cookie   # plain http on this Mac
    code, headers, _ = phone.raw("GET", f"/?k={phone.key.secret}", headers={"Host": "my-mac.tail1234.ts.net"})
    assert "Secure" in headers["Set-Cookie"]                                              # through Funnel
    jar = {"Cookie": cookie.split(";")[0]}
    code, headers, body = phone.raw("GET", "/", headers=jar)
    assert code == 200 and b'src="/phone.js"' in body
    assert "script-src 'self'" in headers["Content-Security-Policy"] and headers["X-Frame-Options"] == "DENY"
    assert phone.raw("GET", "/phone.js", headers=jar)[0] == 200


def test_too_many_wrong_secrets_lock_the_link_but_not_phones_already_in(phone):
    for _ in range(10):
        assert phone.raw("GET", "/?k=not-the-secret-at-all")[0] == 401
    assert phone.raw("GET", f"/?k={phone.key.secret}")[0] == 429
    assert phone.call("GET", "/api/status")["ready"] is True


def test_a_new_link_shuts_out_old_phones(phone, tmp_path):
    old = phone.key.cookie_value()
    phone.key.new()
    code, _, _ = phone.raw("GET", "/api/status", headers={"Cookie": f"homellama_access={old}", "X-Chat": CHAT_A})
    assert code == 401
    assert (tmp_path / "remote_key").stat().st_mode & 0o777 == 0o600


def test_limiter_forgets_after_its_window():
    t = [0.0]
    lim = Limiter(max_bad=2, window=60, clock=lambda: t[0])
    lim.failed(), lim.failed()
    assert lim.blocked()
    t[0] = 61
    assert not lim.blocked()


# --- talking -------------------------------------------------------------------------------
def test_status_and_a_spoken_command(phone):
    s = phone.call("GET", "/api/status")
    assert s["ready"] and s["voice"] and s["setup_sentences"] == SETUP_SENTENCES and s["typing_as"] == "guest"
    r = phone.spoken("TURN OFF THE KITCHEN LIGHTS")
    assert r["expects"] == "decision" and r["heard"]["user"] == "user_1" and r["typing_as"] == "user_1"
    assert r["say"] == "I'll turn off the kitchen lights. Are you satisfied with this result?"
    r = phone.call("POST", "/api/decide", {"decision": "accept"})
    assert r["state"] == "done" and r["results"][0]["status"] == "dry run"


def test_typing_uses_the_last_voice_for_a_while_then_the_guest(phone):
    r = phone.call("POST", "/api/text", {"text": "Turn on the kitchen lights"})
    assert r["user"] == "guest" and r["heard"]["typed"]
    phone.call("POST", "/api/decide", {"decision": "cancel"})
    phone.spoken("Turn off the kitchen lights")
    phone.call("POST", "/api/decide", {"decision": "cancel"})
    r = phone.call("POST", "/api/text", {"text": "Turn on the kitchen lights"})
    assert r["user"] == "user_1"
    phone.call("POST", "/api/decide", {"decision": "cancel"})
    phone.clock.t += 301
    r = phone.call("POST", "/api/text", {"text": "Turn on the kitchen lights"})
    assert r["user"] == "guest"


def test_an_unknown_voice_resets_who_is_typing(phone):
    phone.spoken("Turn off the kitchen lights")
    phone.call("POST", "/api/decide", {"decision": "cancel"})
    r = phone.spoken("Turn on the kitchen lights", user="guest")
    assert r["typing_as"] == "guest" and r["new_voice"] is True and r["user"] == "guest"


def test_two_phones_keep_their_own_conversations(phone):
    a = phone.spoken("Turn off the kitchen lights", chat=CHAT_A)
    b = phone.call("POST", "/api/text", {"text": "Turn on the kitchen lights"}, chat=CHAT_B)
    assert a["expects"] == b["expects"] == "decision"
    r = phone.call("POST", "/api/decide", {"decision": "accept"}, chat=CHAT_A)
    assert r["state"] == "done" and r["results"][0]["text"].endswith("turn off")
    r = phone.call("POST", "/api/decide", {"decision": "accept"}, chat=CHAT_B)
    assert r["state"] == "done" and r["results"][0]["text"].endswith("turn on")


def test_a_typed_correction_and_yes(phone):
    phone.spoken("Turn off the kitchen lights")
    r = phone.call("POST", "/api/text", {"text": "yes please"})
    assert r["state"] == "done"


def test_unlocking_needs_a_spoken_yes_from_the_same_person(phone):
    r = phone.spoken("Unlock the back door")
    assert r["expects"] == "decision" and r["say"].endswith("To approve it, say: yes, I confirm that.")
    assert phone.call("POST", "/api/decide", {"decision": "accept"}, expect=400)["error"] == SAY_YES   # a tap can't
    r = phone.call("POST", "/api/text", {"text": "yes"})                                                 # nor typing
    assert r["state"] == "awaiting" and r["expects"] == "decision" and "voice" in r["say"]
    r = phone.spoken("yes, I confirm that", user="user_2")
    assert r["state"] == "cancelled" and "Only user_1" in r["say"]

    phone.spoken("Unlock the back door")
    r = phone.spoken("yes, I confirm that")                  # the one approval runs it
    assert r["state"] == "done" and r["results"][0]["status"] == "dry run"


def test_a_guest_cant_unlock_from_the_phone(phone):
    r = phone.spoken("Unlock the back door", user="guest")
    assert r["state"] == "nothing" and r["plan"] is None and "guests can't" in r["say"]


def test_preferences_change_by_voice(phone):
    r = phone.spoken("Change my usual AC temperature to 24 degrees")
    assert r["state"] == "saved" and r["say"] == "Saved: I like the AC at 24 degrees"
    r = phone.spoken("change my favourite playlist to Jazz Classics")
    assert r["state"] == "saved"
    texts = [p["text"] for p in phone.prefs.load("user_1")["preferences"]]
    assert texts == ["I like the AC at 24 degrees", "My favourite playlist is Jazz Classics"]
    r = phone.call("POST", "/api/text", {"text": "My favourite playlist is Lo-fi"}, chat=CHAT_B)
    assert r["state"] == "refused"                       # typed on a phone nobody has spoken on: the guest


# --- setting up a new person ---------------------------------------------------------------
def test_setup_a_new_person_with_three_sentences(phone):
    r = phone.call("POST", "/api/setup/name", {"name": "  Omar   Ali "})
    assert r == {"name": "Omar_Ali", "done": 0, "needed": 3, "sentence": SETUP_SENTENCES[0]}
    assert not phone.prefs.exists("Omar_Ali")             # nothing is made until the voice is recorded
    for i in range(1, 4):
        r = phone.call("POST", "/api/setup/voice", wav=CLIP)
        assert r["done"] == i and r["finished"] == (i == 3)
    assert r["typing_as"] == "Omar_Ali" and "Omar Ali" in r["say"]
    assert phone.prefs.exists("Omar_Ali") and phone.rec.prints["Omar_Ali"] == 3
    assert phone.rec.enrolled_clips == [16000, 16000, 16000]
    r = phone.call("POST", "/api/text", {"text": "Turn on the kitchen lights"})
    assert r["user"] == "Omar_Ali"


def test_setup_cant_take_someone_elses_name(phone):
    for name in ("user_1", "USER_1", "guest"):
        assert "already set up" in phone.call("POST", "/api/setup/name", {"name": name}, expect=400)["error"]
    assert "English letters" in phone.call("POST", "/api/setup/name", {"name": "عمر"}, expect=400)["error"]
    assert phone.call("POST", "/api/setup/voice", wav=CLIP, chat=CHAT_B, expect=400)["error"].startswith("Start by")
    phone.call("POST", "/api/setup/name", {"name": "Nour"}, chat=CHAT_A)
    phone.call("POST", "/api/setup/name", {"name": "Nour"}, chat=CHAT_B)
    phone.call("POST", "/api/setup/voice", wav=CLIP, chat=CHAT_A)
    r = phone.call("POST", "/api/setup/voice", wav=CLIP, chat=CHAT_B, expect=400)
    assert "another phone" in r["error"] and phone.rec.prints["Nour"] == 1


def test_someone_set_up_on_the_mac_adds_phone_samples_only_when_allowed(phone):
    err = phone.call("POST", "/api/setup/name", {"name": "user_1"}, expect=400)["error"]
    assert "already set up" in err and "Add voice from a phone" in err
    phone.allow.write_text(json.dumps({"name": "USER_1", "until": 5600}))
    r = phone.call("POST", "/api/setup/name", {"name": "user_1"})
    assert r["adding"] is True and r["name"] == "user_1"
    for _ in range(3):
        r = phone.call("POST", "/api/setup/voice", wav=CLIP)
    assert r["finished"] and phone.rec.prints["user_1"] == 6 and not phone.allow.exists()    # it works once
    assert "already set up" in phone.call("POST", "/api/setup/name", {"name": "user_1"}, chat=CHAT_B, expect=400)["error"]
    phone.allow.write_text(json.dumps({"name": "user_1", "until": 4000}))                     # expired
    assert "already set up" in phone.call("POST", "/api/setup/name", {"name": "user_1"}, chat=CHAT_B, expect=400)["error"]


def test_allow_voice_command_writes_a_private_file(tmp_path, monkeypatch, capsys):
    import time
    from homellama.remote import __main__ as cli
    monkeypatch.setattr(cli, "PHONE_VOICE_ALLOW_FILE", str(tmp_path / "allow.json"))
    cli.main(["allow-voice", "Omar", "--minutes", "5"])
    data = json.loads((tmp_path / "allow.json").read_text())
    assert data["name"] == "Omar" and 290 < data["until"] - time.time() <= 300
    assert (tmp_path / "allow.json").stat().st_mode & 0o777 == 0o600
    assert "Omar" in capsys.readouterr().out


def test_link_command_shows_the_secret_link(tmp_path, monkeypatch, capsys):
    from homellama.remote import __main__ as cli
    monkeypatch.setattr(cli, "AccessKey", lambda: AccessKey(tmp_path / "k"))
    monkeypatch.setattr(cli, "funnel_address", lambda: "https://my-mac.tail1234.ts.net")
    cli.main(["link"])
    secret = (tmp_path / "k").read_text().strip()
    assert f"https://my-mac.tail1234.ts.net/?k={secret}" in capsys.readouterr().out
    cli.main(["new-link"])
    assert (tmp_path / "k").read_text().strip() != secret
    monkeypatch.setattr(cli, "funnel_address", lambda: None)
    cli.main(["link"])
    assert "http://127.0.0.1:8766/?k=" in capsys.readouterr().out


# --- recordings ----------------------------------------------------------------------------
def test_bad_recordings_are_refused(phone):
    assert "couldn't be read" in phone.call("POST", "/api/voice", wav=b"not a wav", expect=400)["error"]
    short = samples_to_wav(np.zeros(1000, dtype=np.float32))
    assert "too short" in phone.call("POST", "/api/voice", wav=short, expect=400)["error"]
    conn = http.client.HTTPConnection("127.0.0.1", phone.server.httpd.server_address[1], timeout=10)
    conn.putrequest("POST", "/api/voice")              # says 3 MB is coming: refused before it is read
    for k, v in {"Cookie": f"homellama_access={phone.key.cookie_value()}", "X-Chat": CHAT_A,
                 "Content-Type": "audio/wav", "Content-Length": str(3 * 1024 * 1024)}.items():
        conn.putheader(k, v)
    conn.endheaders()
    assert conn.getresponse().status == 413
    conn.close()
    assert phone.call("GET", "/api/status", chat="short", expect=400)["error"] == "Reload the page."


def test_wav_from_a_phone_is_resampled():
    t = np.arange(48000) / 48000
    tone = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    x = wav_to_samples(samples_to_wav(tone, rate=48000))
    assert x.dtype == np.float32 and len(x) == 16000 and 0.45 < np.abs(x).max() < 0.55


# --- the board -----------------------------------------------------------------------------
def test_led_levels():
    assert led_level("on, brightness 60%") == 60
    assert led_level("on") == 100 and led_level("off") == 0
    assert led_level("on, speed 40%") == 40
    assert led_level("unlocked") == 100 and led_level("locked") == 0
    assert led_level("unavailable") is None and led_level("") is None


def test_the_board_shows_the_esp_devices(tmp_path):
    app = HomeLLaMA(Home(ESP_HOME), FakeStage({}), FakeStage({}), prefs=PreferenceStore(tmp_path / "p"))
    hub = RemoteHub(app, None, "Voice is off.", "dry run", make_linked=lambda: None)
    out = hub.devices()
    assert out["board"] is True and out["live"] is False
    assert [d["led"] for d in out["devices"]] == [1, 2, 3, 4, 5]
    assert out["devices"][4]["id"] == "lock.esp_front_door"
