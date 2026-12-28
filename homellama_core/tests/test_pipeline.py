"""The whole assistant (Modules 3, 4 and 7 together) with scripted model answers."""
from fakes import FakeStage
from homellama.app import HomeLLaMA
from homellama.cli import show_plan, show_results
from homellama.preferences import GUEST, GUEST_CANT_SAVE, PreferenceStore
from homellama.slm import PREFERENCE


def make(home, tmp_path, step1, step3, name="profiles"):
    return HomeLLaMA(home, step1, step3, ha=None, prefs=PreferenceStore(tmp_path / name))


def test_single_user_pipeline(home, tmp_path):
    step1 = FakeStage({"kitchen lights": "{smart light}", "back door": "{smart lock}",
                       "oven": "{smart oven}", "AC to 22": "{smart climate control}"})
    step3 = FakeStage({
        "Command: Turn off the kitchen lights": '[{"device": "light.kitchen_lights", "action": "turn_off"}]',
        "Command: Unlock the back door": '[{"device": "lock.kitchen_door", "action": "unlock"}]',
        "Command: Set the AC to 22": 'Sure: [{"device": "climate.hvac", "action": "set_temperature", "value": 22}]'})
    app = make(home, tmp_path, step1, step3)

    r = app.plan("Turn off the kitchen lights")
    show_plan(home, r)
    assert r["actions"] == [{"device": "light.kitchen_lights", "action": "turn_off", "confirm": False}]
    res = app.execute(r["actions"], allow_confirm=True)
    show_results(res)
    assert res[0]["status"] == "dry run" and "light.turn_off" in res[0]["detail"]

    r = app.plan("Unlock the back door", user="user_1")
    assert r["actions"][0]["confirm"] is True
    assert app.execute(r["actions"], allow_confirm=False)[0]["status"] == "skipped"
    assert app.execute(r["actions"], allow_confirm=True, ask=lambda q: "no")[0]["status"] == "skipped"
    assert app.execute(r["actions"], allow_confirm=True, ask=lambda q: "yes")[0]["status"] == "dry run"

    r = app.plan("Start charging my electric car")
    assert r["actions"] == [] and r["step3_raw"] is None and "No device" in r["note"]
    assert app.plan("Set the AC to 22 degrees")["actions"][0]["value"] == 22
    app.plan("Set the AC to 22 degrees", advice="make it 23")
    assert "correction to the previous plan: make it 23" in step3.calls[-1]


def test_two_users_and_a_guest(home, tmp_path):
    step1 = FakeStage({"music": "{smart speaker}", "cozy": "{smart light, smart blinds}", "back door": "{smart lock}"})
    step3 = FakeStage({
        "Command: Make the living room cozy": '[{"device": "light.living_room_rgbww_lights", "action": "set_brightness", "value": 30}, {"device": "cover.living_room_window", "action": "close"}]',
        "cozy in the living room": '[{"device": "light.living_room_rgbww_lights", "action": "set_brightness", "value": 30}, {"device": "cover.living_room_window", "action": "close"}]',
        "Command: Unlock the back door": '[{"device": "lock.kitchen_door", "action": "unlock"}]',
        "Lo-fi Beats": '[{"device": "media_player.living_room", "action": "play_playlist", "value": "Lo-fi Beats"}]',
        "Arabic Classics": '[{"device": "media_player.living_room", "action": "play_playlist", "value": "Arabic Classics"}]',
        "Command: Play some music": '[{"device": "media_player.living_room", "action": "play"}]'})
    store = PreferenceStore(tmp_path / "profiles")
    store.add_preference("user_1", "My favourite playlist is Lo-fi Beats")
    store.add_preference("user_2", "My favourite playlist is Arabic Classics")
    app = HomeLLaMA(home, step1, step3, prefs=store)

    r1 = app.plan("Play some music in the living room", user="user_1")
    assert "This user's preferences:" in step3.calls[-1] and "Lo-fi" in step3.calls[-1] and "Arabic" not in step3.calls[-1]
    assert r1["actions"][0]["value"] == "Lo-fi Beats"
    assert app.plan("Play some music in the living room", user="user_2")["actions"][0]["value"] == "Arabic Classics"
    rg = app.plan("Play some music in the living room", user=None)
    assert rg["user"] == GUEST and "preferences" not in step3.calls[-1] and rg["actions"][0]["action"] == "play"

    n_calls = len(step1.calls)
    rp = app.plan("Remember that my favourite playlist is Jazz Classics", user="user_3")
    assert rp["kind"] == PREFERENCE and rp["preference_saved"] == "My favourite playlist is Jazz Classics"
    assert len(step1.calls) == n_calls and "user_3" in store.list_users()

    rc = app.plan("Make the living room cozy", user="user_2")
    assert app.learn(rc, ["only the lamp"]) is not None
    step1.answers["cozy"] = "{smart light}"   # step 1 now misses the blinds
    rc2 = app.plan("make it cozy in the living room please", user="user_2")
    assert [m["id"] for m in rc2["matched"] if m["why"] == ["history"]] == ["cover.living_room_window"]
    assert "past choices" in rc2["profile_used"]
    show_plan(home, rc2)

    rb = app.plan("Unlock the back door", user=None)
    assert rb["actions"] == [] and any("blocked for guests" in x for x in rb["problems"])
    assert app.plan("Unlock the back door", user="user_1")["actions"][0]["action"] == "unlock"
    assert app.learn(app.plan("Is the front door locked?", user="user_1")) is None


def test_retry_when_step3_answers_in_words(home, tmp_path):
    step3 = FakeStage({"Reply with only the JSON list": '[{"device": "light.kitchen_lights", "action": "turn_off"}]',
                       "Command: retry": "I apologize, but there is no such device."})
    app = make(home, tmp_path, FakeStage({"retry": "{smart light}"}), step3)
    r = app.plan("retry the kitchen lights off", user="user_1")
    assert r["actions"] and r["step3_first_raw"].startswith("I apologize") and len(step3.calls) == 2


def test_warm_up_saves_nothing(home, tmp_path):
    app = make(home, tmp_path, FakeStage({"kitchen": "{smart light}"}),
               FakeStage({"kitchen": '[{"device": "light.kitchen_lights", "action": "turn_off"}]'}), "profiles_warm")
    assert app.warm_up() >= 0 and not (tmp_path / "profiles_warm").exists()


def test_prefs_can_be_swapped(home, tmp_path):
    app = make(home, tmp_path, FakeStage({}), FakeStage({}))
    other = PreferenceStore(tmp_path / "other")
    app.prefs = other
    assert app.planner.prefs is other and app.prefs is other


def test_guests_cannot_save_preferences(home, tmp_path):
    step1 = FakeStage({"kitchen": "{smart light}"})
    app = make(home, tmp_path, step1, FakeStage({}))
    r = app.plan("Remember that I like the kitchen lights at 50%", user=None)
    assert r["kind"] == PREFERENCE and r["preference_saved"] is None and r["note"] == GUEST_CANT_SAVE
    assert app.prefs.load(GUEST)["preferences"] == [] and not step1.calls


BED_OFF = '[{"device": "light.bed_light", "action": "turn_off"}]'
BED_30 = '[{"device": "light.bed_light", "action": "set_brightness", "value": 30}]'


def test_a_correction_shows_the_previous_plan_and_wins(home, tmp_path):
    step1 = FakeStage({"bedroom": "{smart light}"})
    step3 = FakeStage({"The user's correction: actually set them to 30%": BED_30,
                       "Command: Turn off the bedroom lights": BED_OFF})
    app = make(home, tmp_path, step1, step3)
    first = app.plan("Turn off the bedroom lights", user="user_1")
    app.learn(first)                                          # a past choice for this very command
    ordinary = step3.calls[-1]
    r = app.plan("Turn off the bedroom lights", advice=["actually set them to 30%"], user="user_1",
                 previous=first["actions"])
    msg = step3.calls[-1]
    assert r["actions"] == [{"device": "light.bed_light", "action": "set_brightness", "value": 30, "confirm": False}]
    assert 'Previous plan: [{"device": "light.bed_light", "action": "turn_off"}]' in msg
    assert "follow the correction" in msg and "past choices for similar" not in msg     # the old choice isn't pushed
    assert r["previous"] == [{"device": "light.bed_light", "action": "turn_off"}] and "unchanged" not in r
    assert len(step3.calls) == 2 and "Previous plan" not in ordinary         # ordinary commands as before
    # later, the plain command still shows the past choice as usual
    app.plan("Turn off the bedroom lights", user="user_1")
    assert "past choices for similar" in step3.calls[-1]


def test_an_ignored_correction_is_retried_then_reported(home, tmp_path):
    step1 = FakeStage({"bedroom": "{smart light}"})
    step3 = FakeStage({"Command: Turn off the bedroom lights": BED_OFF})
    app = make(home, tmp_path, step1, step3)
    first = app.plan("Turn off the bedroom lights")
    r = app.plan("Turn off the bedroom lights", advice=["make it purple", "make it blue"], previous=first["actions"])
    assert len(step3.calls) == 3 and r["unchanged"] is True and r["actions"][0]["action"] == "turn_off"
    assert "1. make it purple\n2. make it blue" in step3.calls[1]
    assert "asked for a change: make it blue" in step3.calls[2]
