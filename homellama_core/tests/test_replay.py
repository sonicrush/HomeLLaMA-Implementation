"""Replays real model answers through the code: the same answers must give the same decisions.

The answers were recorded from real runs of the model on the Mac (python -m homellama --test ...).
Change the code freely: if this test still passes, nothing the assistant decides has changed.

When the prompts change, the recorded answers no longer apply and this test is skipped. Then:
run both real tests again, copy the new results/assistant_<name>.jsonl files into tests/fixtures/,
and update tests/fixtures/recorded.json (file names and the "prompts" fingerprints from the
new _summary.json files).

"changed_since_recording" lists cases whose behaviour was changed on purpose after the
recording; they are not compared until the next recording (then empty that list).
"""
import json
from pathlib import Path

import pytest

from fakes import ReplayStage
from homellama.app import HomeLLaMA
from homellama.evaluation import load_cases, run_tests
from homellama.preferences import PreferenceStore
from homellama.slm import load_step1_system_prompt, prompt_fingerprint, step3_fixed_messages

FIXTURES = Path(__file__).parent / "fixtures"
RECORDED = json.loads((FIXTURES / "recorded.json").read_text(encoding="utf-8"))
COMPARED = ["command", "advice", "kind", "user", "step1_raw", "step1_types", "matched", "profile_used",
            "step3_raw", "step3_first_raw", "actions", "problems", "note", "preference_saved",
            "verdict", "missing", "extra"]


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def recorded_answers(rows):
    step1, step3 = [], []
    for r in rows:
        if r.get("step1_raw") is not None:
            step1.append(r["step1_raw"])
        if r.get("step3_first_raw") is not None:
            step3.append(r["step3_first_raw"])
        if r.get("step3_raw") is not None:
            step3.append(r["step3_raw"])
    return step1, step3


def current_prompts():
    return {"step1": prompt_fingerprint([{"role": "system", "content": load_step1_system_prompt()}]),
            "step3": prompt_fingerprint(step3_fixed_messages())}


@pytest.mark.parametrize("run", sorted(RECORDED["runs"]))
def test_recorded_answers_give_the_same_decisions(run, home, tmp_path, monkeypatch):
    if current_prompts() != RECORDED["prompts"]:
        pytest.skip("the prompts changed since these answers were recorded (see this file's docstring)")
    info = RECORDED["runs"][run]
    rows = read_rows(FIXTURES / info["file"])
    step1, step3 = recorded_answers(rows)
    s1, s3 = ReplayStage(step1), ReplayStage(step3)
    app = HomeLLaMA(home, s1, s3, prefs=PreferenceStore(tmp_path / "unused"))
    monkeypatch.chdir(tmp_path)
    run_tests(app, load_cases(info["cases"]), "replay", tmp_path / "results", execute=False)
    new = read_rows(tmp_path / "results" / "assistant_replay.jsonl")

    assert len(new) == len(rows)
    changed = RECORDED.get("changed_since_recording", {}).get(run, {})
    for old, now in zip(rows, new):
        ignore = changed.get(old["test_id"], {}).get("ignore", [])
        if ignore == "all":                    # behaviour changed on purpose; only the case itself must match
            assert (now["command"], now["user"]) == (old["command"], old["user"])
            continue
        for key in COMPARED:
            if key in ignore:
                continue
            assert now.get(key) == old.get(key), f"{old['test_id']} ({old['command']}): {key} changed"
    assert not s1.answers and not s3.answers, "the pipeline asked the model fewer times than in the recording"
