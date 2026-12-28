"""Module 8: device_eval's parsing and scoring (no MLX). The checks on the real dataset splits run
only when HOMELLAMA_DATA_DIR points to the training data folder:

    HOMELLAMA_DATA_DIR=~/Projects/HomeLLaMA/training/data python -m pytest
"""
import os
import random
from pathlib import Path

import pytest

from homellama.evaluation import device_eval as ev
from homellama.slm import load_step1_system_prompt

DATA = Path(os.path.expanduser(os.environ.get("HOMELLAMA_DATA_DIR", "-")))
needs_data = pytest.mark.skipif(not (DATA / "test.jsonl").exists(), reason="set HOMELLAMA_DATA_DIR to run on the real splits")


def test_parsing_and_scoring():
    vocab = ev.vocab_from_system(load_step1_system_prompt())
    rx = ev.build_lenient_regex(vocab)
    assert ev.parse_set("{smart light, smart blinds}") == {"smart light", "smart blinds"}
    assert ev.parse_set(" {Smart TV , smart  light.} ") == {"smart tv", "smart light"}
    assert ev.parse_set("no set here") is None
    assert ev.parse_set("{}") == set()
    assert ev.lenient_set("Turn on the Smart Lights and close the smart blinds.", rx) == {"smart light", "smart blinds"}
    assert ev.lenient_set("use the smart lighting system", rx) == {"smart lighting system"}
    s = ev.score_example({"smart light", "smart speaker"}, {"smart light"})
    assert (s["precision"], s["recall"], s["drs"], s["exact"]) == (1.0, 0.5, 1.0, False)
    s = ev.score_example({"smart light"}, {"smart light", "smart fan", "smart tv"})
    assert abs(s["drs"] - (1 - 2) / 3) < 1e-9 and abs(s["precision"] - 1 / 3) < 1e-9
    assert ev.score_example({"smart light"}, set())["drs"] == -1.0
    assert ev.CLEAN_SET.match("{smart light}\n") and not ev.CLEAN_SET.match("Sure! {smart light}")


@needs_data
def test_packaged_step1_prompt_matches_the_training_data():
    assert load_step1_system_prompt() == load_step1_system_prompt(DATA)


@needs_data
def test_simulated_runs_on_the_test_split():
    test = ev.load_split(DATA / "test.jsonl")
    vocab = ev.vocab_from_system(test[0]["prompt_messages"][0]["content"])
    rx = ev.build_lenient_regex(vocab)

    def run(make_raw):
        rows = []
        for ex in test:
            sc = ev.score_output(make_raw(ex), ex["gold"], vocab, rx)
            rows.append({"line": ex["line"], "command": ex["command"], "gold": sorted(ex["gold"]),
                         "raw_output": make_raw(ex), "latency_s": 0.5, **sc})
        return ev.summarize(rows, vocab), rows

    perfect, _ = run(lambda ex: "{" + ", ".join(sorted(ex["gold"])) + "}")
    assert perfect["strict"]["exact_match"] == 1.0 and perfect["strict"]["drs"] == 1.0
    assert perfect["clean_format_rate"] == 1.0 and perfect["invalid_label_rate"] == 0.0
    random.seed(0)
    prose, rows = run(lambda ex: "Sure! I will use the " + " and the ".join(sorted(ex["gold"])) + "s for that.")
    assert prose["strict"]["exact_match"] == 0.0 and prose["set_found_rate"] == 0.0
    assert ev.per_device_table(rows)
