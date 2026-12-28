"""Our modules linked with the team's real Module 5 (interaction manager), with a stand-in model.
Skipped when interaction_manager isn't installed."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("interaction_manager")
from interaction_manager import ActionPlan, PlanAction  # noqa: E402

from fakes import FakeStage  # noqa: E402
from homellama.app import HomeLLaMA  # noqa: E402
from homellama.integration.assistant import LinkedAssistant  # noqa: E402
from homellama.integration.module5 import (ControllerBridge, PlanBridge, from_plan_actions,  # noqa: E402
                                           safe_user_id, to_plan_actions)
from homellama.integration.voice import VoiceInput  # noqa: E402
from homellama.preferences import PreferenceStore  # noqa: E402

KITCHEN_OFF = '[{"device": "light.kitchen_lights", "action": "turn_off"}]'


def make(home, tmp_path, inputs=(), step3_answers=None, prefs=None, manager_config=None):
    step1 = FakeStage({"kitchen": "{smart light}", "back door": "{smart lock}", "front door": "{smart lock}",
                       "music": "{smart speaker}"})
    step3 = FakeStage(step3_answers or {
        "The user's correction: only the kitchen lights at 30%":
            '[{"device": "light.kitchen_lights", "action": "set_brightness", "value": 30}]',
        "Command: Turn off the kitchen lights": KITCHEN_OFF,
        "Command: Unlock the back door": '[{"device": "lock.kitchen_door", "action": "unlock"}]',
        "Command: Is the front door locked?": '[{"device": "lock.front_door", "action": "get_state"}]',
        "My favourite playlist is Lo-fi Beats": '[{"device": "media_player.living_room", "action": "play_playlist", "value": "Lo-fi Beats"}]',
        "Command: Play some music": '[{"device": "media_player.living_room", "action": "play"}]'})
    app = HomeLLaMA(home, step1, step3, prefs=prefs or PreferenceStore(tmp_path / "profiles"))
    answers, printed = iter(inputs), []
    linked = LinkedAssistant.build(app, log_path=tmp_path / "log.jsonl", records_path=str(tmp_path / "records.jsonl"),
                                   input_fn=lambda prompt="": next(answers),
                                   print_fn=lambda *a: printed.append(" ".join(str(x) for x in a)),
                                   manager_config=manager_config)
    return SimpleNamespace(app=app, linked=linked, step3=step3, printed=printed, answers=answers,
                           records=tmp_path / "records.jsonl", log=tmp_path / "log.jsonl")


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_accept_runs_records_and_learns(home, tmp_path):
    t = make(home, tmp_path, ["y"])
    s = t.linked.handle("Turn off the kitchen lights", "user_1")
    assert s["decision"] == "accepted" and s["learned"] and s["results"][0]["status"] == "dry run"
    rec = records(t.records)
    assert len(rec) == 1 and rec[0]["user_id"] == "user_1" and rec[0]["status"] == "completed"
    assert rec[0]["plan"]["actions"] == [{"device": "light.kitchen_lights", "action": "turn_off", "params": {}}]
    ex = t.app.prefs.load("user_1")["examples"]
    assert ex[0]["command"] == "Turn off the kitchen lights" and ex[0]["actions"][0]["action"] == "turn_off"
    assert json.loads(t.log.read_text().splitlines()[-1])["record_id"] == rec[0]["record_id"]


def test_a_correction_regenerates_the_plan(home, tmp_path):
    t = make(home, tmp_path, ["only the kitchen lights at 30%", "y"])
    s = t.linked.handle("Turn off the kitchen lights", "user_1")
    last = t.step3.calls[-1]
    assert "The user's correction: only the kitchen lights at 30%" in last
    assert 'Previous plan: [{"device": "light.kitchen_lights", "action": "turn_off"}]' in last
    assert s["decision"] == "accepted" and s["advice"] == ["only the kitchen lights at 30%"]
    rec = records(t.records)[0]
    assert rec["revision_count"] == 1 and rec["plan"]["actions"][0]["params"] == {"value": 30}
    learned = t.app.prefs.load("user_1")["examples"][0]
    assert learned["actions"] == [{"device": "light.kitchen_lights", "action": "set_brightness", "value": 30}]
    assert learned["advice"] == ["only the kitchen lights at 30%"]


def test_reject_keeps_cloud_off_and_cancel_runs_nothing(home, tmp_path):
    t = make(home, tmp_path, ["n", "c"])
    s = t.linked.handle("Turn off the kitchen lights", "user_1")
    assert s["decision"] == "cancelled" and s["results"] == [] and not s["learned"]
    assert any("Cloud help is off" in line for line in t.printed)
    assert records(t.records) == [] and t.app.prefs.load("user_1")["examples"] == []


def test_guests_cannot_unlock_and_nothing_is_asked(home, tmp_path):
    t = make(home, tmp_path, [])
    s = t.linked.handle("Unlock the back door", None)
    assert s["decision"] == "nothing to run" and s["user"] == "guest"
    assert any("blocked for guests" in p for p in s["problems"])
    assert records(t.records) == []


def test_unlocking_still_needs_typed_confirmation(home, tmp_path):
    t = make(home, tmp_path, ["y", "no"])
    s = t.linked.handle("Unlock the back door", "user_1")
    assert s["results"][0]["status"] == "skipped" and s["results"][0]["detail"] == "not confirmed"
    t = make(home, tmp_path / "second", ["y", "yes"])
    s = t.linked.handle("Unlock the back door", "user_1")
    assert s["results"][0]["status"] == "dry run" and "lock.unlock" in s["results"][0]["detail"]


def test_questions_and_preferences_skip_the_approval_loop(home, tmp_path):
    t = make(home, tmp_path, [])
    s = t.linked.handle("Is the front door locked?", "user_1")
    assert s["decision"] == "answered" and s["results"][0]["status"] == "answered"
    s = t.linked.handle("Remember that my favourite playlist is Lo-fi Beats", "user_1")
    assert s["decision"] == "preference saved"
    assert t.app.prefs.load("user_1")["preferences"][0]["text"] == "My favourite playlist is Lo-fi Beats"
    assert records(t.records) == []


def test_the_same_plan_twice_right_away_is_blocked(home, tmp_path):
    t = make(home, tmp_path, ["y", "y", "c"])
    assert t.linked.handle("Turn off the kitchen lights", "user_1")["decision"] == "accepted"
    s = t.linked.handle("Turn off the kitchen lights", "user_1")
    assert s["decision"] == "cancelled" and any("Blocked" in line for line in t.printed)
    assert len(records(t.records)) == 1


def test_the_controller_checks_plans_again(home, tmp_path):
    t = make(home, tmp_path)
    bridge = PlanBridge(t.app)
    ctrl = ControllerBridge(t.app, bridge, ask=lambda q: "yes")
    foreign = ActionPlan(actions=[PlanAction("lock.kitchen_door", "unlock")])   # not made by our planner
    out = ctrl.execute_plan(foreign)
    assert out["success"] is False and any("blocked for guests" in p for p in out["problems"])
    out = ctrl.execute_plan(ActionPlan(actions=[PlanAction("light.nowhere", "turn_on")]))
    assert out["success"] is False and "unknown device" in out["problems"][0]


def test_conversions_and_user_ids():
    acts = [{"device": "light.bed_light", "action": "set_brightness", "value": 30},
            {"device": "lock.front_door", "action": "lock"}]
    assert from_plan_actions(to_plan_actions(acts)) == acts
    assert safe_user_id(None) is None and safe_user_id("") is None
    assert safe_user_id("Mohamed M") == "Mohamed_M" and safe_user_id("user_1") == "user_1"


def test_voice_input_returns_module1_sessions():
    heard = SimpleNamespace(transcript="turn off the kitchen lights", user_id="user_1",
                            is_known_speaker=True, speaker_confidence=0.81)
    calls = []
    recognizer = SimpleNamespace(recognize=lambda samples, sr: calls.append((samples, sr)) or heard,
                                 list_users=lambda: ["user_1"])
    vi = VoiceInput(recognizer, record=lambda seconds, sr: [0.0] * int(seconds * 10), seconds=2)
    assert vi.listen() is heard and calls[0][1] == 16000 and vi.enrolled_users() == ["user_1"]


def test_users_are_offered_a_favourite_playlist_once(home, tmp_path):
    t = make(home, tmp_path, ["y", "Lo-fi Beats", "y"])
    s = t.linked.handle("Play some music in the living room", "user_1")
    assert s["results"][0]["detail"].startswith("would call media_player.media_play")
    assert s["offer"] == {"name": "favourite playlist", "answer": "Lo-fi Beats"}
    assert any("from now on" in line for line in t.printed)
    assert not s["learned"] and t.app.prefs.load("user_1")["examples"] == []   # generic play isn't a habit
    s = t.linked.handle("Play some music in the living room", "user_1")      # now uses the favourite
    assert "My favourite playlist is Lo-fi Beats" in t.step3.calls[-1] and s["offer"] is None
    assert "past choices" not in t.step3.calls[-1]                            # nothing to contradict it
    assert s["actions"][0]["value"] == "Lo-fi Beats" and s["learned"]


def test_guests_get_generic_music_and_no_offer(home, tmp_path):
    t = make(home, tmp_path, ["y"])
    s = t.linked.handle("Play some music in the living room", None)
    assert s["decision"] == "accepted" and s["offer"] is None and not s["learned"]
    assert t.app.prefs.list_users() == []


def test_skipping_the_offer_is_remembered(home, tmp_path):
    t = make(home, tmp_path, ["y", "", "y"], manager_config={"prevent_duplicate_execution": False})
    assert t.linked.handle("Play some music in the living room", "user_1")["offer"]["answer"] == "skipped"
    s = t.linked.handle("Play some music in the living room", "user_1")      # same plan again: no question
    assert s["offer"] is None and t.app.prefs.load("user_1")["declined_offers"] == ["favourite playlist"]


def test_the_duplicate_guard_is_short(home, tmp_path):
    from homellama.config import DUPLICATE_WINDOW_SECONDS
    t = make(home, tmp_path)
    assert t.linked.manager.config.duplicate_window_seconds == DUPLICATE_WINDOW_SECONDS == 3


def test_a_correction_the_model_ignores_is_tried_once_more(home, tmp_path):
    t = make(home, tmp_path, ["actually set them to 30%", "c"], step3_answers={
        "Reply with only the corrected JSON list": '[{"device": "light.kitchen_lights", "action": "set_brightness", "value": 30}]',
        "Command: Turn off the kitchen lights": KITCHEN_OFF})
    t.linked.handle("Turn off the kitchen lights", "user_1")
    assert len(t.step3.calls) == 3 and "actually set them to 30%" in t.step3.calls[-1]
    r = t.linked.bridge.last
    assert r["actions"][0]["action"] == "set_brightness" and r["unchanged"] is False


def test_rejecting_asks_the_cloud_through_privshield(home, tmp_path):
    t = make(home, tmp_path, ["n", "y", "y"], step3_answers={
        "Its suggestion:": '[{"device": "light.living_room_rgbww_lights", "action": "set_brightness", "value": 30}, '
                           '{"device": "cover.living_room_window", "action": "close"}]',
        "Command: Make the kitchen cozy": '[{"device": "light.kitchen_lights", "action": "turn_on"}]'})
    shield = t.app.setup_privshield("simulated", log_path=tmp_path / "privshield.jsonl")
    sent = []
    ask = shield.cloud.ask
    shield.cloud.ask = lambda system, user: sent.append(user) or ask(system, user)
    t.linked = LinkedAssistant.build(t.app, log_path=tmp_path / "log.jsonl", records_path=str(t.records),
                                     input_fn=lambda prompt="": next(t.answers),
                                     print_fn=lambda *a: t.printed.append(" ".join(str(x) for x in a)))
    s = t.linked.handle("Make the kitchen cozy", "user_1")
    assert s["decision"] == "accepted"
    assert len(sent) == 1 and sent[0].count("\n[") == 10 and "user_1" not in sent[0]
    assert any("<- yours (only this computer knows)" in p for p in t.printed)
    assert any("using the cloud's suggestion" in p for p in t.printed)
    rec = records(t.records)[0]
    assert rec["cloud_consulted"] is True and rec["advice_history"][0]["source"] == "cloud"
    assert {a["device"] for a in rec["plan"]["actions"]} == {"light.living_room_rgbww_lights", "cover.living_room_window"}
