"""Module 8 evaluation suite: every experiment end to end with a stand-in model and cloud."""
import csv
import json
import os
from pathlib import Path

import pytest

from fakes import FakeLM, FakeStage
from homellama.app import HomeLLaMA
from homellama.evaluation import devfinder, experiments as ex
from homellama.evaluation.report import build_report
from homellama.preferences import PreferenceStore
from homellama.privshield import SimulatedCloud

VOCAB = ["smart light", "smart curtain", "smart speaker", "smart lock", "smart climate control", "smart vacuum"]
SYSTEM = "You are a smart home assistant. Given user commands, and consider those devices: {" + ", ".join(VOCAB) + "}. Answer with a set."
COMMANDS = [
    ("Turn on the light", {"smart light"}), ("Lock the front door", {"smart lock"}),
    ("Play some music", {"smart speaker"}), ("Make it cozy for reading", {"smart light", "smart curtain"}),
    ("Prepare for a restful night", {"smart light", "smart curtain", "smart climate control"}),
    ("Clean the floors", {"smart vacuum"}), ("Set the climate control to 22", {"smart climate control"}),
    ("Movie night ambiance", {"smart light", "smart curtain", "smart speaker"}),
    ("Close the curtain", {"smart curtain"}), ("Refresh the home for guests", {"smart vacuum", "smart light", "smart speaker"}),
]


def write_split(path, n=40, seed=1):
    with open(path, "w") as f:
        for i in range(n):
            cmd, gold = COMMANDS[i % len(COMMANDS)]
            f.write(json.dumps({"messages": [{"role": "system", "content": SYSTEM},
                                             {"role": "user", "content": f"{cmd} ({i})"},
                                             {"role": "assistant", "content": "{" + ", ".join(sorted(gold)) + "}"}]}) + "\n")
    return path


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    write_split(d / "test.jsonl")
    write_split(d / "train.jsonl", 30, 2)
    return d


class Sys:
    def __init__(self, name, fn, description="fake"):
        self.name, self.fn, self.description, self.kind = name, fn, description, "local"

    def __call__(self, command):
        return self.fn(command)


def oracle(command):
    for cmd, gold in COMMANDS:
        if command.startswith(cmd):
            return "{" + ", ".join(sorted(gold)) + "}"
    return "{}"


def test_load_items_and_subset(data):
    items, system, vocab = ex.load_items("test", data)
    assert len(items) == 40 and system == SYSTEM and vocab == set(VOCAB)
    assert {it["style"] for it in items} <= {"explicit", "implicit"} and all(it["id"] for it in items)
    sub = ex.stratified_subset(items, 12)
    assert len(sub) == 12 and sub == ex.stratified_subset(items, 12)          # seeded
    with pytest.raises(SystemExit, match="devfinder"):
        ex.load_items("devfinder", data)


def test_devices_experiment(data, tmp_path):
    items, _, vocab = ex.load_items("test", data)
    systems = {"adapter": Sys("adapter", oracle), "base": Sys("base", lambda c: "Sure! {smart light, smart lock}"),
               "cloud": Sys("cloud", lambda c: "I'd use the smart light")}
    s = ex.run_devices(systems, items, vocab, tmp_path / "devices_test", out=lambda *a: None)
    a, b, c = (s["systems"][k] for k in ("adapter", "base", "cloud"))
    assert a["drs"]["mean"] == 1.0 and a["exact"]["rate"] == 1.0 and b["drs"]["mean"] < 1.0
    assert c["set_found"]["rate"] == 0.0 and c["drs"]["mean"] == -1.0 and c["drs_lenient"]["mean"] > -1.0
    vs = s["comparisons"]["vs"]
    assert vs["base"]["drs_diff"]["diff"] > 0 and vs["base"]["drs_wilcoxon"]["p_holm"] < 0.05
    assert vs["cloud"]["exact_mcnemar"]["a_only"] == 40 and "style=implicit" in a["by_category"] or "style=explicit" in a["by_category"]
    assert (tmp_path / "devices_test" / "items_base.jsonl").exists() and s["per_device"][0]["device"] in VOCAB


def test_sensitivity_experiment(data, tmp_path):
    items, _, vocab = ex.load_items("test", data, 10)
    stage = FakeStage({"": "{smart light}"})
    loaded = []
    s = ex.run_sensitivity(lambda t: stage, items, vocab, tmp_path / "sens", temps=(0.0, 0.7), seeds=(1, 2),
                           checkpoints=(100, 200), swap=lambda it: loaded.append(it) or it == 100,
                           restore=lambda: loaded.append("final"), base_stage=stage, out=lambda *a: None)
    assert [r["temperature"] for r in s["runs"]] == [0.0, 0.7, 0.7] and s["temperature"]["0.7"]["runs"] == 2
    assert [c["iteration"] for c in s["checkpoints"]] == [0, 100] and loaded == [100, 200, "final"]


def test_system_experiment_with_ablations(home, tmp_path):
    step1 = FakeStage({"kitchen": "{smart light}", "back door": "{smart lock}", "music": "{smart speaker}"})
    step3 = FakeStage({"Command: Turn off the kitchen lights": '[{"device": "light.kitchen_lights", "action": "turn_off"}]'})
    app = HomeLLaMA(home, step1, step3, prefs=PreferenceStore(tmp_path / "p"))
    s = ex.run_system(app, tmp_path / "system", True, FakeStage({}), out=lambda *a: None)
    assert set(s["suites"]) == {"commands", "users", "corrections"}
    assert s["suites"]["commands"]["pass"]["k"] >= 1 and s["suites"]["commands"]["plan_drs"]["n"] == 44
    assert set(s["ablations"]) == {"no_adapter/commands", "no_adapter/corrections", "no_profiles/users"}
    assert "pass_mcnemar" in s["ablations"]["no_adapter/commands"]["vs_full"]
    assert app.planner.step1 is step1                                  # put back after the ablation
    assert ex.plan_drs({"required": [{"device": "a"}], "optional": [{"device": "b"}]},
                       [{"device": "a"}, {"device": "b"}, {"device": "c"}]) == 0.0


class Attacker(SimulatedCloud):
    label = "test attacker"

    def __init__(self, pick):
        self.pick, self.queries = pick, []

    def ask(self, system, user, temperature=0.3):
        self.queries.append(user)
        return self.pick(user)


def test_privacy_experiment(data, tmp_path):
    items, _, _ = ex.load_items("test", data, 20)
    rewrite = FakeStage({"coffee": "Start the coffee machine at seven", "tomatoes": "Water the tomatoes in the garden",
                         "Command:": "Turn on the light"})
    decoy = FakeStage({"Situations": "Start the coffee machine at seven\nWater the tomatoes in the garden"})
    first_id = Attacker(lambda q: q.splitlines()[1][1:4])              # always guesses the first line
    s = ex.run_privacy(rewrite, decoy, first_id, items, tmp_path / "privacy", ns=(2, 4), sources=("file", "mixed", "live"),
                       live_cap=2, cost_cloud=SimulatedCloud(), cost_n=3, out=lambda *a: None, sleep=lambda s: None)
    c = s["conditions"]
    assert set(c) == {"N=2/file", "N=2/mixed", "N=2/live", "N=4/file", "N=4/mixed"}
    assert s["skipped"] == [{"n": 4, "source": "live", "why": "all-live decoys only up to N=2 (slow)"}]
    assert c["N=4/file"]["chance"] == 0.2 and c["N=4/file"]["attack_success"]["n"] == 20
    assert 0 <= c["N=4/file"]["attack_success"]["rate"] <= 0.6 and c["N=2/mixed"]["unparsed"] == 0
    assert set(s["cost"]) == {"0", "2", "4"} and len(first_id.queries) == 100
    assert all("Turn on the light" in q for q in first_id.queries)
    rows = [json.loads(l) for l in (tmp_path / "privacy" / "items_attack.jsonl").read_text().splitlines()]
    assert {r["decoys_from_model"] for r in rows if r["source"] == "mixed"} == {2}


def test_pii_experiment(data, tmp_path):
    items, _, _ = ex.load_items("test", data, 6)
    echo = lambda msg: msg.split("Command: ", 1)[1]                  # a "model" that removes nothing itself
    s = ex.run_pii(echo, Sys("adapter", oracle), items, tmp_path / "pii", out=lambda *a: None)
    leak = s["leak_rate"]
    for kind in ("registered_name", "email", "phone", "user_id"):     # removed by code before the model
        assert leak[kind]["rate"] == 0.0, kind
    for kind in ("other_person", "address", "outside_place"):         # only the model can remove these
        assert leak[kind]["rate"] == 1.0, kind
    assert s["meaning"]["same_devices"]["n"] == 6
    assert ex._leaked("call 0102345 6789", "010 2345 6789") and not ex._leaked("turn on the light", "Salma")
    assert not ex._leaked("keep up the pet nourishment schedule", "Nour") and ex._leaked("lights for Nour", "Nour")


def test_utility_experiment(home, tmp_path):
    step1 = FakeStage({"kitchen": "{smart light}", "living room": "{smart light}"})
    step3 = FakeStage({"Its suggestion:": '[{"device": "light.kitchen_lights", "action": "turn_off"}]'})
    app = HomeLLaMA(home, step1, step3, prefs=PreferenceStore(tmp_path / "p"))
    shield = app.setup_privshield("simulated", log_path=tmp_path / "ps.jsonl")
    s = ex.run_utility(app, shield, tmp_path / "utility", out=lambda *a: None)
    assert s["n_cases"] == 44 and s["asked_cloud"] >= 1 and s["fixed"] >= 1 and s["errors"] == 0


def test_devfinder_build_agree_merge(data, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    devfinder.main(["build", "--data-dir", str(data), "--n", "10"])
    draft = json.loads(Path("benchmark/devfinder_draft.json").read_text())
    assert len(draft["items"]) == 10 and Path("benchmark/devices.txt").read_text().count("\n") == len(VOCAB)
    ids = sorted(draft["items"])

    def fill(who, change=None):
        p = Path(f"benchmark/devfinder_annotator_{who}.csv")
        rows = list(csv.DictReader(open(p)))
        for r in rows:
            gold = draft["items"][r["id"]]["dataset_label"]
            r["devices"] = ", ".join(d.replace("smart ", "") for d in gold)   # "smart" may be left out
            if change and r["id"] == change:
                r["devices"] = "light, curtain"
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, ["id", "command", "devices", "notes"])
            w.writeheader()
            w.writerows(rows)
    fill("A")
    fill("B", change=ids[0])
    devfinder.main(["agree"])
    agreement = json.loads(Path("benchmark/devfinder_agreement.json").read_text())
    assert agreement["A_vs_dataset"]["exact"] == 1.0 and agreement["A_vs_B"]["exact"] == 0.9
    with pytest.raises(SystemExit, match="not settled"):
        devfinder.main(["merge"])
    adj = list(csv.DictReader(open("benchmark/devfinder_adjudicate.csv")))
    assert len(adj) == 1
    adj[0]["final"] = "smart light"
    with open("benchmark/devfinder_adjudicate.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(adj[0]))
        w.writeheader()
        w.writerows(adj)
    devfinder.main(["merge"])
    items, _, _ = ex.load_items("devfinder")
    assert len(items) == 10 and items[[i["id"] for i in items].index(ids[0])]["gold"] == {"smart light"}


def test_report_from_summaries(data, tmp_path):
    items, _, vocab = ex.load_items("test", data)
    root = tmp_path / "eval" / "final"
    ex.run_devices({"adapter": Sys("adapter", oracle), "base": Sys("base", lambda c: "{smart light}")}, items, vocab,
                   root / "devices_test", out=lambda *a: None)
    ex.run_pii(lambda m: m.split("Command: ", 1)[1], None, items[:3], root / "pii", out=lambda *a: None)
    md = build_report(root).read_text()
    assert "## RQ1. Device identification" in md and "| adapter: fake |" in md and "Wilcoxon p" in md
    assert "Leak rate" in md and "Paper (HomeLLaMA" in md
    assert (root / "tables" / "rq1_test.csv").exists()


def test_suite_command_line(data, home, tmp_path, monkeypatch, capsys):
    """`suite all` with the model replaced by stand-ins: every experiment runs and the report is written."""
    import sys
    import types
    from homellama.evaluation import suite
    fake_mlx = types.ModuleType("mlx_lm.sample_utils")       # MLX only runs on Apple silicon
    fake_mlx.make_sampler = lambda temp=0.0, **k: ("sampler", temp)
    monkeypatch.setitem(sys.modules, "mlx_lm", types.ModuleType("mlx_lm"))
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", fake_mlx)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").exists() or os.symlink(data, tmp_path / "data")

    def fake_load(*a, **k):
        app = HomeLLaMA(home, FakeStage({"kitchen": "{smart light}"}),
                        FakeStage({"Command: Turn off the kitchen lights": '[{"device": "light.kitchen_lights", "action": "turn_off"}]'}),
                        prefs=PreferenceStore(tmp_path / "p"),
                        disguise_stages=(FakeStage({"Command:": "Turn on the light"}), FakeStage({})))
        app.lm = FakeLM("{smart light}", "{smart light}")
        return app
    monkeypatch.setattr(HomeLLaMA, "load", classmethod(lambda cls, *a, **k: fake_load()))
    argv = ["all", "--data-dir", "data", "--checkpoints", "", "--temps", "0,0.7", "--seeds", "1",
            "--subset", "8", "--cloud", "simulated", "--ns", "2", "--sources", "file", "--privacy-limit", "5",
            "--cost-n", "2", "--pii-limit", "3"]
    suite.main(argv)
    root = tmp_path / "results" / "eval" / "final"
    for exp in ("devices_test", "sensitivity", "system", "privacy", "pii", "utility"):
        assert (root / exp / "summary.json").exists(), exp
    devices = json.loads((root / "devices_test" / "summary.json").read_text())
    assert set(devices["systems"]) == {"adapter", "base", "fewshot", "cloud"}
    assert "## RQ5. Privacy" in (root / "report.md").read_text()
    assert "All done" in capsys.readouterr().out

    suite.main(argv)                                   # the same command again: nothing is redone
    printed = capsys.readouterr().out
    for exp in ("sensitivity", "system", "privacy", "pii", "utility"):
        assert f"[{exp}] already finished" in printed, exp
    assert printed.count("already saved by an earlier run") == 4           # the 4 device systems
    assert json.loads((root / "devices_test" / "summary.json").read_text())["systems"].keys() == devices["systems"].keys()
