"""The app page's server, called over HTTP like the page does: a stand-in model and microphone,
the team's real Module 5. Skipped when interaction_manager isn't installed."""
import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

pytest.importorskip("interaction_manager")

from fakes import FakeStage  # noqa: E402
from homellama.app import HomeLLaMA  # noqa: E402
from homellama.integration.assistant import LinkedAssistant  # noqa: E402
from homellama.integration.voice import VoiceInput  # noqa: E402
from homellama.preferences import PreferenceStore  # noqa: E402
from homellama.ui.server import UIServer  # noqa: E402
from homellama.ui.service import CLOUD_OFF, UIService  # noqa: E402


class FakeRecognizer:
    """Module 1 stand-in: hears whatever is queued, keeps voiceprints in a dict."""

    def __init__(self):
        self.prints, self.queue = {}, []
        self.config = SimpleNamespace(speaker_id=SimpleNamespace(threshold=0.30))

    def recognize(self, samples, sr):
        return self.queue.pop(0)

    def list_users(self):
        return sorted(self.prints)

    def register_user(self, user_id, samples, sr):
        self.prints[user_id] = self.prints.get(user_id, 0) + 1
        return {"num_embeddings": self.prints[user_id], "speech_seconds": 3.2}

    def remove_user(self, user_id):
        return self.prints.pop(user_id, None) is not None


@pytest.fixture
def ui(home, tmp_path):
    step1 = FakeStage({"kitchen": "{smart light}", "back door": "{smart lock}", "front door": "{smart lock}",
                       "music": "{smart speaker}"})
    step3 = FakeStage({
        "The user's correction: dim them to 30%":
            '[{"device": "light.kitchen_lights", "action": "set_brightness", "value": 30}]',
        "Command: Turn off the kitchen lights": '[{"device": "light.kitchen_lights", "action": "turn_off"}]',
        "Command: Unlock the back door": '[{"device": "lock.kitchen_door", "action": "unlock"}]',
        "Command: Is the front door locked?": '[{"device": "lock.front_door", "action": "get_state"}]',
        "My favourite playlist is Lo-fi Beats": '[{"device": "media_player.living_room", "action": "play_playlist", "value": "Lo-fi Beats"}]',
        "Command: Play some music": '[{"device": "media_player.living_room", "action": "play"}]'})
    app = HomeLLaMA(home, step1, step3, prefs=PreferenceStore(tmp_path / "profiles"))
    linked = LinkedAssistant.build(app, log_path=tmp_path / "log.jsonl", records_path=str(tmp_path / "records.jsonl"),
                                   terminal=False, manager_config={"prevent_duplicate_execution": False})
    rec = FakeRecognizer()
    voice = VoiceInput(rec, record=lambda seconds, sr: [0.0], seconds=5, threshold=0.30)
    server = UIServer(port=0).start()
    server.load(lambda: UIService(app, linked, voice, "", "dry run")).result()

    def call(method, path, body=None, expect=200):
        req = urllib.request.Request(server.url + path, method=method,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"} if body is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                code, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, raw = e.code, e.read()
        assert code == expect, (path, code, raw[:300])
        return raw if path == "/" else json.loads(raw)

    yield SimpleNamespace(call=call, app=app, rec=rec, step3=step3, tmp=tmp_path)
    server.stop()


def test_page_and_status(ui):
    assert b"HomeLLaMA" in ui.call("GET", "/") and b"Typing as" in ui.call("GET", "/")
    assert ui.call("GET", "/api/status")["ready"] is True
    s = ui.call("GET", "/api/settings")
    assert s["mode"] == "dry run" and s["voice"] and s["threshold"] == 0.30


def test_adding_and_removing_people(ui):
    assert ui.call("POST", "/api/people", {"name": "user_1"})["name"] == "user_1"
    assert [p["name"] for p in ui.call("GET", "/api/people")["people"]] == ["user_1"]
    assert "already exists" in ui.call("POST", "/api/people", {"name": "user_1"}, expect=400)["error"]
    assert "reserved" in ui.call("POST", "/api/people", {"name": "guest"}, expect=400)["error"]
    assert "letters" in ui.call("POST", "/api/people", {"name": "a b"}, expect=400)["error"]
    r = ui.call("POST", "/api/people/user_1/voice")
    assert r["samples"] == 1 and ui.call("POST", "/api/people/user_1/voice")["samples"] == 2
    assert ui.call("GET", "/api/people")["people"][0]["voice"] is True
    assert ui.call("DELETE", "/api/people/user_1")["voice_removed"] is True
    assert ui.call("GET", "/api/people")["people"] == [] and ui.rec.prints == {}
    assert "read-only" in ui.call("DELETE", "/api/people/guest", expect=400)["error"]


def test_run_a_plan_and_learn_it(ui):
    r = ui.call("POST", "/api/command", {"text": "Turn off the kitchen lights", "user": "user_1"})
    assert r["state"] == "awaiting" and r["plan"]["actions"][0]["text"] == "Kitchen lights -> turn off"
    r = ui.call("POST", "/api/decide", {"decision": "accept"})
    assert r["state"] == "done" and r["learned"] and r["results"][0]["status"] == "dry run"
    assert r["results"][0]["device"] == "Kitchen lights" and any("recorded" in n for n in r["notices"])
    p = ui.call("GET", "/api/people/user_1")
    assert p["learned"][0]["command"] == "Turn off the kitchen lights" and p["learned"][0]["plan"] == "Kitchen lights -> turn off"
    assert "no plan waiting" in ui.call("POST", "/api/decide", {"decision": "accept"}, expect=400)["error"]
    ui.call("DELETE", "/api/people/user_1/learned/1")
    assert ui.call("GET", "/api/people/user_1")["learned"] == []


def test_correct_reject_and_cancel(ui):
    ui.call("POST", "/api/command", {"text": "Turn off the kitchen lights", "user": "user_1"})
    r = ui.call("POST", "/api/decide", {"decision": "correct", "text": "dim them to 30%"})
    assert r["state"] == "awaiting" and r["plan"]["revision"] == 1
    assert r["plan"]["actions"][0]["text"] == "Kitchen lights -> set brightness to 30%"
    r = ui.call("POST", "/api/decide", {"decision": "reject"})
    assert r["state"] == "awaiting" and r["message"] == CLOUD_OFF
    r = ui.call("POST", "/api/decide", {"decision": "cancel"})
    assert r["state"] == "cancelled" and r["results"] == []


def test_guests_and_confirmations(ui):
    r = ui.call("POST", "/api/command", {"text": "Unlock the back door", "user": "guest"})
    assert r["state"] == "nothing" and any("blocked for guests" in p for p in r["problems"])
    r = ui.call("POST", "/api/command", {"text": "Unlock the back door", "user": "user_1"})
    assert r["plan"]["actions"][0]["confirm"] and "unlock the back door lock" in r["plan"]["actions"][0]["warning"]
    r = ui.call("POST", "/api/decide", {"decision": "accept", "confirmed": False})
    assert r["results"][0]["status"] == "skipped"
    ui.call("POST", "/api/command", {"text": "Unlock the back door", "user": "user_1"})
    r = ui.call("POST", "/api/decide", {"decision": "accept", "confirmed": True})
    assert r["results"][0]["status"] == "dry run"
    r = ui.call("POST", "/api/command", {"text": "Remember that I like it warm", "user": "guest"})
    assert r["state"] == "refused" and "Enroll your voice" in r["message"]


def test_questions_answer_at_once_and_new_commands_replace_open_plans(ui):
    ui.call("POST", "/api/command", {"text": "Turn off the kitchen lights", "user": "user_1"})
    r = ui.call("POST", "/api/command", {"text": "Is the front door locked?", "user": "user_1"})
    assert r["state"] == "answered" and r["results"][0]["device"] == "Front door lock"
    assert "no plan waiting" in ui.call("POST", "/api/decide", {"decision": "accept"}, expect=400)["error"]


def test_favourite_playlist_offer_and_fields(ui):
    ui.call("POST", "/api/people", {"name": "user_1"})
    ui.call("POST", "/api/command", {"text": "Play some music in the living room", "user": "user_1"})
    r = ui.call("POST", "/api/decide", {"decision": "accept"})
    assert r["offer"]["name"] == "favourite playlist" and "Add a favourite playlist" in r["offer"]["prompt"]
    r = ui.call("POST", "/api/offer", {"user": "user_1", "name": "favourite playlist", "answer": "Lo-fi Beats"})
    assert r["saved"]
    fields = {f["key"]: f for f in ui.call("GET", "/api/people/user_1")["fields"]}
    assert fields["playlist"]["value"] == "Lo-fi Beats" and fields["ac"]["value"] == ""
    ui.call("POST", "/api/command", {"text": "Play some music in the living room", "user": "user_1"})
    assert ui.call("POST", "/api/decide", {"decision": "accept"})["results"][0]["text"] == \
        'Living room speaker -> play playlist "Lo-fi Beats"'

    assert ui.call("PUT", "/api/people/user_1/fields/ac", {"value": "22"})["saved"] == "I like the AC at 22 degrees"
    assert "between 16 and 30" in ui.call("PUT", "/api/people/user_1/fields/ac", {"value": "50"}, expect=400)["error"]
    assert ui.call("PUT", "/api/people/user_1/fields/playlist", {"value": "Jazz Classics"})["saved"] == \
        "My favourite playlist is Jazz Classics"
    texts = [p["text"] for p in ui.app.prefs.load("user_1")["preferences"]]
    assert texts == ["I like the AC at 22 degrees", "My favourite playlist is Jazz Classics"]   # replaced, not added
    assert ui.call("PUT", "/api/people/user_1/fields/ac", {"value": ""})["saved"] is None
    ui.call("POST", "/api/people/user_1/preferences", {"text": "i like the kitchen lights at 50%"})
    other = ui.call("GET", "/api/people/user_1")["other"]
    assert other == [{"n": 2, "text": "I like the kitchen lights at 50%"}]
    ui.call("DELETE", "/api/people/user_1/preferences/2")
    assert ui.call("GET", "/api/people/user_1")["other"] == []
    assert "read-only" in ui.call("PUT", "/api/people/guest/fields/ac", {"value": "22"}, expect=400)["error"]


def test_speaking_through_the_page(ui):
    ui.rec.queue.append(SimpleNamespace(transcript="Turn off the kitchen lights", user_id="user_2",
                                        is_known_speaker=True, speaker_confidence=0.81))
    r = ui.call("POST", "/api/listen")
    assert r["heard"] == {"transcript": "Turn off the kitchen lights", "recognised": True, "user": "user_2",
                          "score": 0.81, "needs": 0.30, "answering": None, "too_short": False}
    assert r["state"] == "awaiting" and r["user"] == "user_2" and r["expects"] == "decision"
    ui.rec.queue.append(SimpleNamespace(transcript="  ", user_id=None, is_known_speaker=False, speaker_confidence=0.1))
    r = ui.call("POST", "/api/listen")                       # an empty answer to the open plan: asked again
    assert r["state"] == "missed" and r["expects"] == "decision" and "didn't catch" in r["say"]
    ui.call("POST", "/api/decide", {"decision": "cancel"})
    ui.rec.queue.append(SimpleNamespace(transcript="  ", user_id=None, is_known_speaker=False, speaker_confidence=0.1))
    assert ui.call("POST", "/api/listen")["state"] == "nothing"   # nothing open: just not understood


def test_settings(ui):
    assert ui.call("POST", "/api/settings", {"threshold": 0.4})["threshold"] == 0.4
    assert ui.rec.config.speaker_id.threshold == 0.4                  # Module 1 uses the new cut-off
    assert ui.call("POST", "/api/settings", {"seconds": 6})["seconds"] == 6
    assert "between" in ui.call("POST", "/api/settings", {"threshold": 2}, expect=400)["error"]
    assert ui.call("GET", "/api/nowhere", expect=404)["error"] == "Not found."



# --- a whole spoken conversation ---------------------------------------------------------
def spoken(ui, text, user="user_1", score=0.8):
    known = user != "guest"
    ui.rec.queue.append(SimpleNamespace(transcript=text, user_id=user if known else None,
                                        is_known_speaker=known, speaker_confidence=score if known else 0.12))
    return ui.call("POST", "/api/listen")


def test_say_yes_to_run_it(ui):
    r = spoken(ui, "TURN OFF THE KITCHEN LIGHTS")
    assert r["expects"] == "decision"
    assert r["say"] == "I'll turn off the kitchen lights. Are you satisfied with this result?"
    r = spoken(ui, "yes please")
    assert r["state"] == "done" and r["say"] == "Done." and r["expects"] is None
    assert r["heard"]["answering"] == "decision"


def test_say_a_correction_then_no(ui):
    spoken(ui, "Turn off the kitchen lights")
    r = spoken(ui, "no dim them to 30%")
    assert r["state"] == "awaiting" and r["plan"]["revision"] == 1
    assert r["say"] == "OK, now I'll set the kitchen lights to 30 percent. Are you satisfied with this result?"
    r = spoken(ui, "never mind")
    assert r["state"] == "cancelled" and r["say"] == "OK, cancelled." and r["expects"] is None


def test_correcting_by_voice_changes_the_plan(ui):
    # the reported case: "turn off the bedroom lights", then "actually set them to 30%"
    ui.step3.answers = {
        "The user's correction: Actually set them to 30%":    # speech text comes capitalised
            '[{"device": "light.bed_light", "action": "set_brightness", "value": 30}]',
        "Command: Turn off the bedroom lights": '[{"device": "light.bed_light", "action": "turn_off"}]',
        **ui.step3.answers}
    spoken(ui, "Turn off the bedroom lights")
    r = spoken(ui, "actually set them to 30%")
    assert r["say"].startswith("OK, now I'll set the bed light to 30 percent."), r["say"]
    assert 'Previous plan: [{"device": "light.bed_light", "action": "turn_off"}]' in ui.step3.calls[-1]
    assert "past choices for similar" not in ui.step3.calls[-1]
    assert spoken(ui, "yes")["state"] == "done"


def test_a_correction_that_changes_nothing_is_said_plainly(ui):
    spoken(ui, "Turn off the kitchen lights")
    r = spoken(ui, "make it purple")                  # the stand-in model keeps the same plan
    assert r["state"] == "awaiting" and r["expects"] == "decision"
    assert r["say"] == "It's still the same: I'll turn off the kitchen lights. Are you satisfied with this result?"
    assert "another way" in r["message"]
    spoken(ui, "never mind")


def test_unlocking_needs_a_spoken_yes_from_the_same_person(ui):
    r = spoken(ui, "Unlock the back door")
    assert r["expects"] == "decision"
    assert r["say"] == "I'll unlock the back door lock. To approve it, say: yes, I confirm that."
    r = spoken(ui, "yes, I confirm that", user="guest")       # someone else can't approve it for user_1
    assert r["state"] == "cancelled" and r["say"] == "Only user_1 can approve this, so it was cancelled."
    spoken(ui, "Unlock the back door")
    r = spoken(ui, "yes, I confirm that")                       # one approval: no second "are you sure?"
    assert r["state"] == "done" and r["results"][0]["status"] == "dry run"
    spoken(ui, "Unlock the back door")
    assert spoken(ui, "never mind")["state"] == "cancelled"


def test_a_click_on_the_mac_page_approves_in_one_step(ui):
    spoken(ui, "Unlock the back door")
    r = ui.call("POST", "/api/decide", {"decision": "accept", "confirmed": True})
    assert r["state"] == "done" and r["results"][0]["status"] == "dry run"


def test_the_playlist_offer_by_voice(ui):
    ui.call("POST", "/api/people", {"name": "user_1"})
    spoken(ui, "Play some music in the living room")
    r = spoken(ui, "sure")
    assert r["expects"] == "offer" and "Would you like to save a favourite playlist?" in r["say"]
    r = spoken(ui, "yes")                                    # a bare yes: still needs the name
    assert r["expects"] == "offer" and r["say"].startswith("What's the playlist called?")
    r = spoken(ui, "it's lo-fi beats")
    assert r["state"] == "offer_saved" and r["say"] == "Saved. Next time you ask for music, I'll play Lo-Fi Beats."
    assert ui.app.prefs.load("user_1")["preferences"][0]["text"] == "My favourite playlist is Lo-Fi Beats"


def test_the_offer_answered_no_and_by_someone_else(ui):
    for name in ("user_1", "user_3"):
        ui.call("POST", "/api/people", {"name": name})
    spoken(ui, "Play some music in the living room")
    spoken(ui, "yes")
    r = spoken(ui, "my playlist is techno", user="user_3")   # not their question
    assert r["state"] == "nothing" and "for user_1" in r["say"]
    assert ui.app.prefs.load("user_1")["preferences"] == [] and ui.app.prefs.load("user_3")["preferences"] == []
    spoken(ui, "Play some music in the living room", user="user_3")
    spoken(ui, "yes", user="user_3")
    r = spoken(ui, "no thanks", user="user_3")
    assert r["state"] == "offer_declined" and r["say"] == "OK, I won't ask again."


def test_two_unclear_answers_then_it_waits(ui):
    spoken(ui, "Turn off the kitchen lights")
    assert spoken(ui, "")["expects"] == "decision"
    r = spoken(ui, "")
    assert r["expects"] is None and r["say"] == "OK, I'll wait."
    assert spoken(ui, "yes")["state"] == "done"               # the plan was still open


def test_spoken_replies_for_guests_and_questions(ui):
    r = spoken(ui, "Unlock the back door", user="guest")
    assert r["say"] == "Sorry, guests can't do that. Only registered users can unlock doors or open the garage."
    r = spoken(ui, "Is the front door locked?")
    assert r["say"] == "The front door lock is locked." and r["expects"] is None
    r = spoken(ui, "Remember that I like it warm", user="guest")
    assert r["say"].startswith("Guests can't save preferences.")


# --- cloud help through PrivShield (Module 6) ------------------------------------------------------

def kitchen_on(ui):
    ui.step3.answers = {"Command: Turn on the kitchen lights": '[{"device": "light.kitchen_lights", "action": "turn_on"}]',
                        **ui.step3.answers}


def cloud_on(ui, monkeypatch, decoys=None):
    monkeypatch.chdir(ui.tmp)                     # PrivShield's local log goes to ./logs
    ui.step3.answers = {"Its suggestion:": '[{"device": "light.kitchen_lights", "action": "set_brightness", "value": 70}]',
                        **ui.step3.answers}
    body = {"cloud": "simulated", **({"decoys": decoys} if decoys else {})}
    return ui.call("POST", "/api/settings", body)


def test_cloud_settings(ui, monkeypatch):
    s = ui.call("GET", "/api/settings")
    assert s["cloud"] == "off" and {o["name"] for o in s["cloud_options"]} >= {"off", "zai", "gemini", "simulated"}
    s = cloud_on(ui, monkeypatch, decoys=3)
    assert s["cloud"] == "simulated" and s["decoys"] == 3 and "ready" in s["cloud_status"]
    assert "between 2 and 9" in ui.call("POST", "/api/settings", {"decoys": 12}, expect=400)["error"]
    assert "unknown cloud" in ui.call("POST", "/api/settings", {"cloud": "chatgpt"}, expect=400)["error"]
    assert ui.call("POST", "/api/settings", {"cloud": "off"})["cloud"] == "off"


def test_using_the_cloud_by_voice(ui, monkeypatch):
    kitchen_on(ui)
    spoken(ui, "Turn on the kitchen lights")
    r = spoken(ui, "use the cloud")                               # cloud help is off at first
    assert r["state"] == "awaiting" and "Cloud help is off" in r["message"]
    assert r["say"] == "Cloud help isn't set up. Are you satisfied with this result?"
    cloud_on(ui, monkeypatch)
    r = spoken(ui, "yes, use the cloud")                          # sent straight away, nothing explained
    assert r["state"] == "awaiting" and r["plan"]["revision"] == 1 and r["expects"] == "decision"
    assert r["say"] == "OK, now I'll set the kitchen lights to 70 percent. Are you satisfied with this result?"
    assert r["cloud"]["suggestion"] == "Turn on the lights at 70% brightness."
    sent = r["cloud"]["sent"]["lines"]
    assert len(sent) == 10 and sum(l["yours"] for l in sent) == 1 and "user_1" not in str(sent)
    assert "a larger cloud model" in ui.step3.calls[-1] and "Turn on the lights at 70%" in ui.step3.calls[-1]
    r = spoken(ui, "yes")
    assert r["state"] == "done"
    learned = ui.call("GET", "/api/people/user_1")["learned"][-1]
    assert learned["plan"] == "Kitchen lights -> set brightness to 70%" and "Cloud suggestion" in learned["advice"][0]
    assert (ui.tmp / "logs" / "privshield.jsonl").exists()


def test_the_cloud_button(ui, monkeypatch):
    kitchen_on(ui)
    cloud_on(ui, monkeypatch)
    ui.call("POST", "/api/command", {"text": "Turn on the kitchen lights", "user": "user_1"})
    r = ui.call("POST", "/api/cloud")
    assert r["state"] == "awaiting" and r["cloud"]["provider"] == "Simulated cloud (offline)"
    assert r["plan"]["actions"][0]["text"] == "Kitchen lights -> set brightness to 70%"
    ui.call("POST", "/api/decide", {"decision": "cancel"})
    assert "no plan waiting" in ui.call("POST", "/api/cloud", expect=400)["error"]


def test_a_failing_cloud_keeps_the_plan(ui, monkeypatch):
    kitchen_on(ui)
    from homellama.privshield import CloudError
    cloud_on(ui, monkeypatch)

    def down(system, user):
        raise CloudError("couldn't reach api.z.ai (is the Mac online?)")
    ui.app.privshield.cloud.ask = down
    spoken(ui, "Turn on the kitchen lights")
    r = spoken(ui, "use the cloud")
    assert r["state"] == "awaiting" and r["plan"]["revision"] == 0
    assert r["message"].startswith("The cloud couldn't help") and "api.z.ai" in r["message"]
    assert r["say"] == "The cloud couldn't help, so the plan stays the same. Are you satisfied with this result?"


def short(ui, text, speech=0.4):
    """An answer too short for Module 1 to recognise the voice: unknown, match 0.00."""
    ui.rec.queue.append(SimpleNamespace(transcript=text, user_id=None, is_known_speaker=False,
                                        speaker_confidence=0.0, speech_seconds=speech))
    return ui.call("POST", "/api/listen")


def test_a_short_yes_counts_as_the_askers(ui):
    spoken(ui, "Turn off the kitchen lights")
    r = short(ui, "Yes.")
    assert r["state"] == "done" and r["heard"]["taken_as"] == "user_1" and r["heard"]["too_short"]
    assert r["learned"]                                         # saved to user_1, not to the guest
    spoken(ui, "Unlock the back door")
    r = short(ui, "Yes.")                                       # unlocking: a short yes isn't enough
    assert r["state"] == "awaiting" and r["expects"] == "decision" and "taken_as" not in r["heard"]
    assert r["say"] == "I need a longer answer to recognise your voice. Say: yes, I confirm that."
    r = spoken(ui, "yes, I confirm that")
    assert r["state"] == "done" and r["results"][0]["status"] == "dry run"
    # a real guest (long enough to check, and not a match) is still the guest
    spoken(ui, "Turn off the kitchen lights")
    r = spoken(ui, "yes", user="guest")
    assert "taken_as" not in r["heard"] and r["heard"]["user"] == "guest"
