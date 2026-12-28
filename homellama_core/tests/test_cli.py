"""The terminal program (python -m homellama) with a stand-in model: one command, a test run, a chat."""
import json
import sys
from types import SimpleNamespace

import pytest

from fakes import FakeStage
from homellama import cli
from homellama.app import HomeLLaMA
from homellama.devices import Home
from homellama.preferences import PreferenceStore


@pytest.fixture
def fake_load(monkeypatch, tmp_path):
    """Replace model loading with scripted answers; run in an empty folder."""
    monkeypatch.chdir(tmp_path)

    def load(model, adapter, home, ha, profiles, step3_adapter, use_cache, data_dir):
        step1 = FakeStage({"kitchen lights": "{smart light}", "back door": "{smart lock}"})
        step3 = FakeStage({"Command: Turn off the kitchen lights": '[{"device": "light.kitchen_lights", "action": "turn_off"}]',
                           "Command: Unlock the back door": '[{"device": "lock.kitchen_door", "action": "unlock"}]'})
        step1.cache_state = step3.cache_state = "fake"
        app = HomeLLaMA(Home(home), step1, step3, ha, PreferenceStore(profiles))
        app.lm = SimpleNamespace(lora=[])
        return app

    monkeypatch.setattr(cli.HomeLLaMA, "load", staticmethod(load))
    return tmp_path


def run(monkeypatch, *args, inputs=()):
    monkeypatch.setattr(sys, "argv", ["homellama", *args])
    answers = iter(inputs)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    cli.main()


def test_one_command(fake_load, monkeypatch, capsys):
    pytest.importorskip("interaction_manager")
    run(monkeypatch, "--command", "Turn off the kitchen lights", "--yes")
    out = capsys.readouterr().out
    assert "Kitchen lights -> turn off" in out and "[dry run] would call light.turn_off" in out
    log = (fake_load / "logs" / "interactions.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["decision"] == "accepted"


def test_test_mode(fake_load, monkeypatch):
    run(monkeypatch, "--test", "commands", "--limit", "2", "--name", "cli")
    rows = (fake_load / "results" / "assistant_cli.jsonl").read_text().splitlines()
    assert len(rows) == 2 and json.loads(rows[0])["verdict"] == "PASS"


def test_chat_with_users_and_preferences(fake_load, monkeypatch, capsys):
    pytest.importorskip("interaction_manager")
    run(monkeypatch, inputs=["/user user_1", "remember that my favourite playlist is Lo-fi Beats",
                             "Turn off the kitchen lights", "y", "/guest", "Unlock the back door", "/profile", "quit"])
    out = capsys.readouterr().out
    assert "Now typing: user_1" in out and "blocked for guests" in out
    profile = json.loads((fake_load / "profiles" / "user_1.json").read_text())
    assert profile["preferences"][0]["text"] == "My favourite playlist is Lo-fi Beats"
    assert profile["examples"][0]["command"] == "Turn off the kitchen lights"


def test_simple_chat_without_module5(fake_load, monkeypatch, capsys):
    run(monkeypatch, "--simple", "--user", "user_1", inputs=["Turn off the kitchen lights", "y", "quit"])
    out = capsys.readouterr().out
    assert "Module 5" not in out and "[dry run] would call light.turn_off" in out
    assert json.loads((fake_load / "profiles" / "user_1.json").read_text())["examples"]


def test_voice_chat(fake_load, monkeypatch, capsys):
    pytest.importorskip("interaction_manager")
    from homellama.integration import voice

    heard = iter([SimpleNamespace(transcript="Turn off the kitchen lights", user_id="user_2",
                                  is_known_speaker=True, speaker_confidence=0.81),
                  SimpleNamespace(transcript="Unlock the back door", user_id=None,
                                  is_known_speaker=False, speaker_confidence=0.21)])
    fake = voice.VoiceInput(SimpleNamespace(recognize=lambda s, sr: next(heard), list_users=lambda: ["user_2"]),
                            record=lambda seconds, sr: [0.0], seconds=1, threshold=0.30)
    monkeypatch.setattr(voice.VoiceInput, "create", staticmethod(lambda *a, **k: fake))
    run(monkeypatch, "--voice", inputs=["", "y", "", "quit"])     # Enter = speak; accept; speak again
    out = capsys.readouterr().out
    assert "(recognised from a match of 0.30)" in out
    assert 'heard: "Turn off the kitchen lights"   speaker: user_2 (match 0.81)' in out
    assert "speaker: guest (voice not recognised: best match 0.21, needs 0.30)" in out
    assert "blocked for guests" in out                            # an unknown voice can't unlock
    assert json.loads((fake_load / "profiles" / "user_2.json").read_text())["examples"][0]["command"] == \
        "Turn off the kitchen lights"
    records = (fake_load / "interaction_data" / "interaction_records.jsonl").read_text().splitlines()
    assert json.loads(records[0])["user_id"] == "user_2"
