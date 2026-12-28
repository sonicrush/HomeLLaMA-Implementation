"""The 0.9 disguise fix: every line written the same way, decoys from a pool rewritten by the same
local model, and the evaluation keeping the earlier results for comparison."""
import json
import random

from fakes import FakeStage
from homellama.evaluation import suite
from homellama.evaluation.style_attack import longest_rule, simple_attacks, style_detector
from homellama.privshield import (DISGUISE_VERSION, build_matched_pool, decoy_source, decoys, mixture, pool_id,
                                  tidy)


def test_every_line_is_written_the_same_way():
    assert tidy("Adjust living room lighting to 30% and temperature to 72°F.") == \
        "Adjust living room lighting to 30 percent and temperature to 72 degrees"
    assert tidy('  "open the blinds!"  ') == "Open the blinds"
    assert tidy("Set it to 21 °C") == "Set it to 21 degrees"
    lines, real_id = mixture("Dim the lights to 30%.", ["Start the washer", "Close the garage door."], random.Random(5))
    assert dict(lines)[real_id] == "Dim the lights to 30 percent"
    assert not any(t.endswith((".", "!", "?")) or "%" in t for _, t in lines)
    assert len({i for i, _ in lines}) == 3


class Rewriter:
    """Stands in for the rewrite stage: gives each command back cleaned, ending with a full stop."""

    def __init__(self):
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        return text.split("Command: ", 1)[1].split("\n")[0].replace("please ", "") + "."


FIRST = ["please dim the kitchen lights to 20%", "please open the study blinds halfway", "please start the robot vacuum upstairs",
         "please lower the attic fan speed", "please lock the garage door tonight", "please warm the nursery heater gently",
         "please brighten the porch lamp fully", "please mute the library speaker now"]
SECOND = ["play quiet jazz", "brew fresh coffee", "water every garden bed", "record the evening news",
          "wash towels on cold", "cool the bedroom to 21°C"]
TRAIN = [f"{a} and {b}" for a in FIRST for b in SECOND]


def test_the_decoy_pool_is_written_by_the_same_rewriter(private_decoy_pool):
    assert decoy_source()[0] == "ready-made"
    before = pool_id()
    path, n = build_matched_pool(Rewriter(), TRAIN, size=20, out=lambda *a: None)
    assert path == private_decoy_pool and n == 20
    lines = [l for l in path.read_text().splitlines() if not l.startswith("#")]
    assert all(not l.endswith(".") and "%" not in l and "°" not in l and not l.startswith("please") for l in lines)
    assert decoy_source() == ("matched", private_decoy_pool) and pool_id() != before
    got, from_model = decoys(None, "Turn on the bedroom fan", 9, rng=random.Random(2))
    assert len(got) == 9 and from_model == 0 and set(got) <= set(lines)       # numbers kept as written


def test_a_tiny_pool_is_topped_up_so_the_count_stays_right(private_decoy_pool):
    private_decoy_pool.parent.mkdir(parents=True)
    private_decoy_pool.write_text("Turn on the porch light\n")
    got, _ = decoys(None, "Turn on the bedroom fan", 9, rng=random.Random(2))
    assert len(got) == 9 and "Turn on the porch light" in got


def test_live_decoys_are_rewritten_like_the_real_command():
    writer = FakeStage({"Situations": "Start the coffee machine at seven\nWater the tomatoes in the garden"})
    rewriter = Rewriter()
    got, from_model = decoys(writer, "Turn off the bedroom lights", 4, rng=random.Random(1), live=2, rewrite_stage=rewriter)
    assert from_model == 2 and len(rewriter.calls) == 2
    assert "Start the coffee machine at seven" in got and not any(g.endswith(".") for g in got)


def rows_where_real_is(longest, n=40, k=9, seed=0):
    rng, rows = random.Random(seed), []
    for i in range(n):
        lines = [(str(100 + j), "Turn on the den lamp") for j in range(k)]
        real = "Adjust the thermostat and lighting in the living room and kitchen." if longest else "Turn on the den fan"
        pos = rng.randrange(k + 1)
        lines.insert(pos, ("999", real))
        rows.append({"lines": lines, "real_id": "999"})
    return rows


def test_simple_attacks_spot_a_real_command_that_stands_out():
    out = simple_attacks(rows_where_real_is(longest=True), 9)
    assert out["longest"]["rate"] == 1.0 and out["longest"]["p_above_chance"] < 1e-6
    assert out["style"]["rate"] == 1.0 and out["full_stop"] == 1.0


def test_simple_attacks_stay_near_chance_when_nothing_stands_out():
    rng = random.Random(3)
    words = "set turn open close the a kitchen den lamp fan blinds lights to on off percent".split()
    rows = []
    for _ in range(200):
        lines = [(str(100 + j), " ".join(rng.choice(words) for _ in range(rng.randint(4, 12)))) for j in range(10)]
        rows.append({"lines": lines, "real_id": lines[rng.randrange(10)][0]})
    assert longest_rule(rows) < 40 and style_detector(rows) < 45                # chance: 20 of 200


def test_earlier_privacy_results_are_kept_for_comparison(tmp_path):
    old = tmp_path / "privacy"
    old.mkdir()
    (old / "summary.json").write_text(json.dumps({"experiment": "privacy", "conditions": {}}))
    (old / "rewritten.jsonl").write_text('{"id": "1", "command": "x", "real": "X", "by": "local model", "rewrite_s": 1}\n')
    moved = suite._archive_old_privacy(tmp_path)
    assert moved.name == "privacy_v1" and (moved / "summary.json").exists()
    assert (tmp_path / "privacy" / "rewritten.jsonl").exists() and not (tmp_path / "privacy" / "summary.json").exists()
    (tmp_path / "privacy" / "summary.json").write_text(json.dumps({"disguise_version": DISGUISE_VERSION}))
    assert suite._archive_old_privacy(tmp_path) is None                        # current results stay put
