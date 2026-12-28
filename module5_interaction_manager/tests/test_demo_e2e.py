"""End-to-end test: runs the CLI demo as a subprocess and checks the
complete interaction cycles leave the expected output and records."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demos" / "cli_demo.py"


def run_demo(*args, cwd) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(DEMO), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_scenario_all_plays_every_cycle(tmp_path):
    result = run_demo("--scenario", "all", "--records-dir", str(tmp_path), cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr

    out = result.stdout
    # every scripted scenario played to completion
    for marker in ("accept", "advice", "reject-cloud-yes", "reject-cloud-no",
                   "cancel", "duplicate"):
        assert f"Scenario: {marker}" in out
    # the three decisions visibly ran
    assert out.count("FINAL STATE : completed") == 6  # 5 scenarios + forced duplicate
    assert "FINAL STATE : cancelled" in out            # cancel scenario
    # the duplicate guard fired and was overridden by force=True
    assert "BLOCKED by the duplicate guard" in out
    # PrivShield trace is shown on the cloud path
    assert "PrivShield" in out
    assert "recovering the plan for the real id 2" in out.lower()
    # records were persisted (accept, advice, reject-yes, reject-no, 2x duplicate)
    records_file = tmp_path / "interaction_records.jsonl"
    lines = [l for l in records_file.read_text(encoding="utf-8").splitlines() if l]
    assert len(lines) == 6
    records = [json.loads(l) for l in lines]
    assert all(r["status"] == "completed" for r in records)
    cloud_records = [r for r in records if r["cloud_consulted"]]
    assert len(cloud_records) == 1               # the reject-cloud-yes scenario
    assert any(r["revision_count"] == 1 for r in records)


def test_single_scenario_and_records_listing(tmp_path):
    result = run_demo("--scenario", "advice", "--records-dir", str(tmp_path),
                      cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PROPOSED PLAN v1" in result.stdout     # revised plan displayed
    assert "bedside lamp only" in result.stdout.lower()  # user advice reflected

    result = run_demo("--records", "--records-dir", str(tmp_path), cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "record(s)" in result.stdout
    assert "brighten the bedroom" in result.stdout


def test_records_listing_empty(tmp_path):
    result = run_demo("--records", "--records-dir", str(tmp_path / "none"),
                      cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "none yet" in result.stdout


def test_interactive_mode_survives_closed_stdin(tmp_path):
    # stdin closed (DEVNULL): the demo falls back to a default command, the
    # first input() in ask_decision raises EOFError -> the manager catches
    # the cancellation, nothing executes, demo still exits 0.
    result = subprocess.run(
        [sys.executable, str(DEMO), "--records-dir", str(tmp_path)],
        cwd=str(tmp_path), capture_output=True, text=True,
        stdin=subprocess.DEVNULL, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FINAL STATE : cancelled" in result.stdout
