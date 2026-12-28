"""Module 7: preference statements and the profile store."""
import pytest

from homellama.preferences import GUEST, PreferenceStore, preference_text, subject


def test_preference_text():
    assert preference_text("Remember that my favourite playlist is Jazz") == "My favourite playlist is Jazz"
    assert preference_text("hey, remember I prefer warm light") == "I prefer warm light"
    assert preference_text("I like the AC at 24 degrees") == "I like the AC at 24 degrees"
    assert preference_text("my usual bedtime is 11pm") == "My usual bedtime is 11pm"
    for cmd in ["Turn on the lights", "I'm cold", "I want to read in bed", "It's too hot in here",
                "Is the front door locked?", "I'm leaving the house"]:
        assert preference_text(cmd) is None, cmd
    assert subject("My favourite playlist is Lo-fi Beats") == "my favourite playlist"
    assert subject("I like the AC at 22 degrees") == "i like the ac"


def test_store(tmp_path):
    store = PreferenceStore(tmp_path / "profiles")
    assert store.resolve(None) == GUEST and store.resolve("") == GUEST and store.resolve("user_1") == "user_1"
    with pytest.raises(ValueError):
        store.resolve("../etc")
    store.add_preference("user_1", "My favourite playlist is Lo-fi Beats")
    store.add_preference("user_1", "I like the AC at 22 degrees")
    store.add_preference("user_1", "My favourite playlist is Jazz Classics")
    store.add_preference("user_1", "I like the AC at 24 degrees")
    assert [x["text"] for x in store.load("user_1")["preferences"]] == ["My favourite playlist is Jazz Classics",
                                                                         "I like the AC at 24 degrees"]
    store.add_preference("user_2", "My favourite playlist is Arabic Classics")
    assert store.list_users() == ["user_1", "user_2"]
    store.learn("user_2", "Make the living room cozy",
                [{"device": "light.living_room_rgbww_lights", "action": "set_brightness", "value": 30, "confirm": False},
                 {"device": "cover.living_room_window", "action": "close", "confirm": False}], ["only the lamp at 30%"])
    ex = store.similar_examples("user_2", "make it cozy in the living room please")
    assert len(ex) == 1 and ex[0]["similarity"] == 1.0 and "confirm" not in ex[0]["actions"][0]
    assert store.similar_examples("user_1", "Make the living room cozy") == []
    assert store.similar_examples("user_2", "Turn off the kitchen lights") == []
    sec = store.prompt_section("user_2", "Make the living room cozy")
    assert "This user's preferences:" in sec and "past choices" in sec and "Arabic" in sec
    assert store.prompt_section(GUEST, "anything") == ""
    assert store.remove_preference("user_1", 1) == "My favourite playlist is Jazz Classics"
    assert "user_2" in store.describe("user_2")
    store.reset("user_2")
    assert store.list_users() == ["user_1"]


# --- the guest is blank and read-only; new users start from a blank copy ----------------
from homellama.preferences import BLANK_PROFILE, answer_offer, offer_for  # noqa: E402


def test_guest_is_blank_and_read_only(tmp_path):
    store = PreferenceStore(tmp_path / "profiles")
    assert store.add_preference(GUEST, "I like the kitchen lights at 50%") is None
    assert store.learn(GUEST, "Turn on the kitchen lights", [{"device": "light.kitchen_lights", "action": "turn_on"}]) is None
    assert not (tmp_path / "profiles" / "guest.json").exists()
    (tmp_path / "profiles").mkdir(exist_ok=True)
    (tmp_path / "profiles" / "guest.json").write_text('{"user_id": "guest", "preferences": [{"text": "old habit"}], "examples": []}')
    assert store.load(GUEST)["preferences"] == [] and store.prompt_section(GUEST, "anything") == ""
    assert store.list_users() == [] and "read-only" in store.describe(GUEST)


def test_new_users_start_as_a_blank_copy(tmp_path):
    store = PreferenceStore(tmp_path / "profiles")
    fresh = store.load("user_9")
    assert fresh["registered"] and all(fresh[k] == v for k, v in BLANK_PROFILE.items())
    fresh["preferences"].append({"text": "x"})
    assert BLANK_PROFILE["preferences"] == []                 # a copy, never the template itself
    old = {"user_id": "user_8", "preferences": [], "examples": []}  # a profile from before offers existed
    store.save(old)
    assert store.load("user_8")["declined_offers"] == []


def test_favourite_playlist_offer(tmp_path, home):
    store = PreferenceStore(tmp_path / "profiles")
    play_lr = [{"device": "media_player.living_room", "action": "play"}]
    offer = offer_for(store, home, "user_1", play_lr)
    assert offer["name"] == "favourite playlist"
    assert offer_for(store, home, GUEST, play_lr) is None                     # guests are never asked
    assert offer_for(store, home, "user_1", [{"device": "media_player.kitchen", "action": "play"}]) is None
    assert offer_for(store, home, "user_1", [{"device": "light.bed_light", "action": "turn_on"}]) is None
    reply = answer_offer(store, "user_1", offer, " Lo-fi Beats ")
    assert "Lo-fi Beats" in reply and store.load("user_1")["preferences"][0]["text"] == "My favourite playlist is Lo-fi Beats"
    assert offer_for(store, home, "user_1", play_lr) is None                  # has one now
    store.add_preference("user_2", "My favorite playlist is Jazz")           # US spelling counts too
    assert offer_for(store, home, "user_2", play_lr) is None
    assert answer_offer(store, "user_3", offer, "") is None                   # Enter = no, and remembered
    assert store.load("user_3")["declined_offers"] == ["favourite playlist"]
    assert offer_for(store, home, "user_3", play_lr) is None
