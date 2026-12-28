"""Understanding spoken answers, and the sentences the home speaks (no Module 5 or model needed)."""
from homellama.integration.replies import classify_reply, offer_answer
from homellama.ui import speech


def test_classify_reply():
    for t in ["yes", "YES", "Yeah.", "yes please", "sure, go ahead", "OK do it", "um yes", "run it"]:
        assert classify_reply(t)[0] == "accept", t
    for t in ["no", "NO", "cancel", "never mind", "no thanks", "forget it", "stop"]:
        assert classify_reply(t)[0] == "cancel", t
    assert classify_reply("reject") == ("reject", "reject")
    assert classify_reply("only the living room lamp") == ("correct", "only the living room lamp")
    assert classify_reply("no, make it thirty percent") == ("correct", "make it thirty percent")
    assert classify_reply("no lamp")[0] == "correct" and classify_reply("  ")[0] == "empty"
    for t in ("yes go ahead and unlock it", "yes please do it", "yes, I confirm", "okay go ahead now",
              "yes that's fine thank you", "sure open it"):
        assert classify_reply(t)[0] == "accept", t
    for t in ("yes but only the lamp", "yes and turn on the fan too", "yes set it to 22",
              "yes make it warmer", "go ahead with the kitchen only"):
        assert classify_reply(t)[0] == "correct", t


def test_offer_answer():
    assert offer_answer("it's lo-fi beats") == (True, "Lo-Fi Beats")
    assert offer_answer("MY FAVOURITE PLAYLIST IS JAZZ CLASSICS") == (True, "Jazz Classics")
    assert offer_answer("Arabic Classics") == (True, "Arabic Classics")
    assert offer_answer("no thanks") == (False, "") and offer_answer("I'm good") == (False, "")
    assert offer_answer("yes") == (None, "") and offer_answer("") == (None, "")


def test_spoken_sentences(home):
    acts = [{"device": "light.bed_light", "action": "set_brightness", "value": 30},
            {"device": "climate.hvac", "action": "set_temperature", "value": 22},
            {"device": "media_player.living_room", "action": "play_playlist", "value": "Lo-fi Beats"},
            {"device": "light.entrance_color_white_lights", "action": "turn_on"}]
    assert [speech.spoken_action(home, a) for a in acts] == [
        "set the bed light to 30 percent", "set the AC and heating to 22 degrees",
        "play Lo-fi Beats on the living room speaker", "turn on the entrance lights"]
    assert speech.plan(home, acts[:2], "user_1") == ("I'll set the bed light to 30 percent and set the AC and "
                                                       "heating to 22 degrees. Are you satisfied with this result?")
    assert speech.plan(home, acts[:1], revision=1).startswith("OK, now I'll set the bed light")
    assert speech.state("cool, set to 21°C, room 22°C") == "cool, set to 21 degrees, room 22 degrees"


def test_tidy_transcripts():
    from homellama.integration.voice import tidy
    assert tidy("TURN OFF THE KITCHEN LIGHTS") == "Turn off the kitchen lights"
    assert tidy("  turn on the TV ") == "Turn on the TV" and tidy("") == ""
