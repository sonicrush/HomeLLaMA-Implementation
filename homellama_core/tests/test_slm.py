"""Module 3: prompts, command types, reading the model's answers, and the prompt shortcut."""
import pytest

from fakes import EosLM, FakeLM, StartLM
from homellama.slm import (FEW_SHOT, INSTRUCTION, PREFERENCE, QUESTION, STEP3_SYSTEM, Stage, command_kind,
                           common_length, enforce_kind, numeric_state, parse_actions, same_actions, same_types,
                           step3_fixed_messages, step3_user_message)


def test_step3_user_message(home):
    msg = step3_user_message(home, "Set the AC to 22 degrees", [{"id": "climate.hvac", "why": ["named"]}],
                             {"climate.hvac": "cool, set to 21°C, room 22°C"})
    assert "set_temperature(16-30°C)" in msg and "set_mode(cool/heat/dry/fan_only/auto/off)" in msg
    assert "Type: instruction" in msg and "now: set to 21°C, room 22°C" in msg and "cool," not in msg
    msg2 = step3_user_message(home, "Is the front door locked?", [{"id": "lock.front_door", "why": ["named"]}],
                              {"lock.front_door": "locked"})
    assert "Type: question" in msg2 and "now:" not in msg2


def test_few_shot_examples_follow_the_rules():
    fixed = step3_fixed_messages()
    assert fixed[0]["role"] == "system" and len(fixed) == 1 + 2 * len(FEW_SHOT)
    for user, ans in FEW_SHOT:
        acts = parse_actions(ans)[0]
        assert acts is not None
        if "Type: question" in user:
            assert all(a["action"] == "get_state" for a in acts)
        else:
            assert all(a["action"] != "get_state" for a in acts)
    assert "repeat that choice exactly" in STEP3_SYSTEM and "Jazz" not in str(FEW_SHOT)


def test_numeric_state():
    assert numeric_state("on, brightness 71%") == "brightness 71%"
    assert numeric_state("off") == "" and numeric_state("locked") == ""
    assert numeric_state("cool, set to 21°C, room 22°C") == "set to 21°C, room 22°C"
    assert numeric_state("open, 70% open") == "70% open"


def test_command_kind(command_cases):
    questions = {"s1", "s2", "s3", "s4"}
    for c in command_cases:
        assert command_kind(c["command"]) == (QUESTION if c["id"] in questions else INSTRUCTION), c["id"]
    for q in ["hey, is the fan on", "check if the garage is open", "what's the temperature", "Are the lights on"]:
        assert command_kind(q) == QUESTION, q
    for i in ["Don't change the temperature, just turn on the fan", "Lights on in the office", "turn off the TV please"]:
        assert command_kind(i) == INSTRUCTION, i
    assert command_kind("Remember that I like the kitchen lights at 50%") == PREFERENCE


def test_enforce_kind():
    kept, dropped = enforce_kind([{"device": "lock.front_door", "action": "unlock"},
                                  {"device": "lock.front_door", "action": "get_state"}], QUESTION)
    assert [k["action"] for k in kept] == ["get_state"] and len(dropped) == 1
    kept, dropped = enforce_kind([{"device": "light.bed_light", "action": "get_state"},
                                  {"device": "light.bed_light", "action": "turn_on"}], INSTRUCTION)
    assert [k["action"] for k in kept] == ["turn_on"] and len(dropped) == 1


def test_parse_actions():
    assert parse_actions('[{"device": "light.bed_light", "action": "turn_on"}]')[0][0]["action"] == "turn_on"
    assert parse_actions('```json\n[{"device": "x", "action": "y"}]\n```')[0] is not None
    assert parse_actions('Sure! Here you go: [{"device": "x", "action": "y"}] Hope that helps')[0] is not None
    assert parse_actions('{"actions": [{"device": "x", "action": "y"}]}')[0] == [{"device": "x", "action": "y"}]
    assert parse_actions('{"device": "x", "action": "y"}')[0] == [{"device": "x", "action": "y"}]
    assert parse_actions("[]")[0] == []
    assert parse_actions("I can't do that")[0] is None
    assert parse_actions('[{"device": "x", "action": }]')[0] is None


# --- the prompt shortcut (KV cache) ----------------------------------------------------
FIXED = [{"role": "system", "content": "rules"}]


def test_cache_kept_when_wording_differs_but_meaning_matches(tmp_path):
    lm = FakeLM('[{"device": "a", "action": "turn_off"}]', '[{"device":"a","action":"turn_off"}]')
    st = Stage(lm, "step 3", FIXED, False, 64, True, same=same_actions)
    st.check_log = tmp_path / "cache_check.jsonl"
    st("x"); st("y"); st("z")
    assert st.use_cache and st.cache_state.startswith("on") and "slightly" in st.cache_state
    assert lm.plain_calls == 1 and lm.cached_calls == 3


def test_cache_turned_off_when_meaning_differs(tmp_path, capsys):
    lm = FakeLM('[{"device": "a", "action": "turn_off"}]', '[{"device": "b", "action": "turn_off"}]')
    st = Stage(lm, "step 3", FIXED, False, 64, True, same=same_actions)
    st.check_log = tmp_path / "cache_check.jsonl"
    assert st("x") == lm.plain_text and not st.use_cache and st.cache_state.startswith("off")
    st("y")
    assert lm.cached_calls == 1 and lm.plain_calls == 2 and st.check_log.exists()


def test_cache_identical_answers():
    st = Stage(FakeLM("{smart light}", "{smart light}"), "step 1", FIXED, True, 64, True, same=same_types)
    st("x")
    assert st.cache_state.startswith("on (") and "slightly" not in st.cache_state
    assert same_types("{smart light, smart fan}", "{smart fan,smart light}")
    assert not same_actions("not json", "not json")


def test_cache_reuses_the_matching_part():
    fixed6 = [{"role": "system", "content": "rules and examples"}]
    lm = EosLM('[{"device": "a", "action": "turn_off"}]', '[{"device": "a", "action": "turn_off"}]')
    st = Stage(lm, "step 3", fixed6, False, 64, True, same=same_actions)
    st("x"); st("y")
    assert st.use_cache and len(st.prefix) == 18 and lm.cached_calls == 2
    assert "18 of 19 fixed tokens" in st.cache_state and "<eos>" in st.cache_state
    st5 = Stage(StartLM("x", "x"), "step 1", fixed6, True, 64, True, same=same_types)
    st5("x")
    assert not st5.use_cache and "only 0 of 19" in st5.cache_state
    assert common_length([1, 2, 3], [1, 2, 4]) == 2 and common_length([], [1]) == 0


@pytest.mark.parametrize("use_cache", [False])
def test_no_cache_option(use_cache):
    lm = FakeLM("a", "b")
    st = Stage(lm, "step 1", FIXED, True, 64, use_cache)
    assert st("x") == "a" and st.cache_state == "off (--no-cache)" and lm.cached_calls == 0
