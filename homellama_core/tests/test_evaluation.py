"""Module 8: test cases, scoring and the test runner."""
import json

from fakes import FakeStage, perfect_plan
from homellama.app import HomeLLaMA
from homellama.evaluation import load_cases, run_tests, score_case
from homellama.preferences import PreferenceStore


def check_cases(home, cases):
    for c in cases:
        for it in c.get("required", []) + c.get("optional", []):
            assert it["device"] in home.devices, (c["id"], it["device"])
            acts = it["actions"] if isinstance(it["actions"], list) else list(it["actions"])
            for a in acts:
                assert a in home.devices[it["device"]]["actions"], (c["id"], it["device"], a)
        assert score_case(c, perfect_plan(c))[0] == "PASS", c["id"]


def test_every_case_is_possible_in_this_home(home, command_cases, user_cases):
    assert len(command_cases) == 44 and len(user_cases["cases"]) == 18
    check_cases(home, command_cases)
    check_cases(home, user_cases["cases"])
    corrections = load_cases("corrections")
    assert len(corrections) == 10 and all(c["correction"] for c in corrections)
    check_cases(home, corrections)


def test_scoring(command_cases):
    first = command_cases[0]
    assert score_case(first, [])[0] == "FAIL"
    assert score_case(first, perfect_plan(first) + [{"device": "light.bed_light", "action": "turn_off"}])[0] == "PARTIAL"
    u1 = next(c for c in command_cases if c["id"] == "u1")
    assert score_case(u1, [])[0] == "PASS"
    assert score_case(u1, [{"device": "light.bed_light", "action": "turn_on"}])[0] == "FAIL"
    i4 = next(c for c in command_cases if c["id"] == "i4")
    assert score_case(i4, perfect_plan(i4) + [{"device": "light.ceiling_lights", "action": "turn_off"}])[0] == "PASS"
    assert score_case(i4, perfect_plan(i4) + [{"device": "light.ceiling_lights", "action": "set_brightness", "value": 90}])[0] == "PARTIAL"
    x1 = next(c for c in command_cases if c["id"] == "x1")
    assert score_case(x1, perfect_plan(x1) + [{"device": "light.bed_light", "action": "turn_off"}])[0] == "PARTIAL"


def test_load_cases_by_name_or_path(tmp_path, command_cases):
    assert len(load_cases("commands")) == 44 and len(load_cases("users")["cases"]) == 18
    assert len(load_cases("commands", limit=6)) == 6 and len(load_cases("users", limit=3)["cases"]) == 3
    p = tmp_path / "mine.json"
    p.write_text(json.dumps(command_cases[:2]))
    assert len(load_cases(str(p))) == 2


def test_runner_end_to_end(home, tmp_path, monkeypatch, user_cases):
    monkeypatch.chdir(tmp_path)
    step1 = FakeStage({"music": "{smart speaker}", "back door": "{smart lock}"})
    step3 = FakeStage({"Command: Play some music": '[{"device": "media_player.living_room", "action": "play"}]'})
    app = HomeLLaMA(home, step1, step3, prefs=PreferenceStore(tmp_path / "real_profiles"))
    run_tests(app, load_cases("users"), "fake_users", tmp_path / "results", execute=False)
    out = tmp_path / "results"
    assert (out / "assistant_fake_users.jsonl").exists()
    assert (out / "profiles_fake_users" / "user_1.json").exists()
    assert not (tmp_path / "real_profiles").exists()   # tests never touch real profiles
    summary = json.loads((out / "assistant_fake_users_summary.json").read_text())
    assert summary["n"] == 18 and "prompts" in summary and "speed" in summary


def test_correction_cases_plan_first_then_correct(home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    step1 = FakeStage({"bedroom": "{smart light}"})
    step3 = FakeStage({
        "The user's correction: actually set them to 30%":
            '[{"device": "light.bed_light", "action": "set_brightness", "value": 30}]',
        "Command: Turn off the bedroom lights": '[{"device": "light.bed_light", "action": "turn_off"}]'})
    app = HomeLLaMA(home, step1, step3, prefs=PreferenceStore(tmp_path / "p"))
    run_tests(app, load_cases("corrections", limit=1), "corr", tmp_path / "results", execute=False)
    row = json.loads((tmp_path / "results" / "assistant_corr.jsonl").read_text().splitlines()[0])
    assert row["verdict"] == "PASS" and row["first_actions"][0]["action"] == "turn_off"
