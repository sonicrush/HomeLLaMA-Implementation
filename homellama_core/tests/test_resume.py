"""Long evaluation runs against a free cloud tier: waiting out rate limits, pausing when a daily
limit is used up, and continuing later without redoing finished work."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fakes import FakeStage
from homellama.app import HomeLLaMA
from homellama.evaluation import experiments as ex
from homellama.evaluation.patience import CloudStopped, PatientCloud, Saved
from homellama.evaluation.systems import CloudSystem
from homellama.preferences import PreferenceStore
from homellama.privshield import CloudError, OpenAICompatibleCloud, SimulatedCloud
from test_evaluation_suite import Attacker, Sys, oracle, write_split

QUIET = dict(out=lambda *a: None)


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    write_split(d / "test.jsonl")
    write_split(d / "train.jsonl", 30, 2)
    return d


class Clock:
    """A pretend clock: sleeping moves it forward instantly."""

    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, s):
        self.slept.append(round(s, 3))
        self.now += s


class Flaky:
    """A cloud that fails with the given errors first, then answers (each answer takes 0.5 s)."""

    label = "flaky cloud"

    def __init__(self, errors, clock=None, answer="{smart light}"):
        self.errors, self.clock, self.answer, self.calls = list(errors), clock, answer, 0

    def ask(self, system, user, temperature=0.3):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        if self.clock:
            self.clock.now += 0.5
        return self.answer


# --- the cloud client reads the provider's reason ---------------------------------------------

class Refuse(BaseHTTPRequestHandler):
    status, body, headers = 429, b"", {}

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(Refuse.status)
        for k, v in Refuse.headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(Refuse.body)

    def log_message(self, *a):
        pass


@pytest.fixture
def refusing(tmp_path):
    server = HTTPServer(("127.0.0.1", 0), Refuse)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (tmp_path / "zai_key").write_text("secret-key\n")
    yield OpenAICompatibleCloud("zai", key_dir=tmp_path, timeout=5, base_url=f"http://127.0.0.1:{server.server_port}/v4")
    server.shutdown()


@pytest.mark.parametrize("code,message,kind", [
    ("1302", "Rate limit reached for requests", "rate"),
    ("1305", "The service may be temporarily overloaded, please try again later", "busy"),
    ("1308", "Usage limit reached for 1 day. Your limit will reset at 2026-12-25 00:00:00", "stop"),
    ("1113", "Insufficient balance", "stop"),
])
def test_the_client_says_why_the_cloud_refused(refusing, code, message, kind):
    Refuse.status, Refuse.headers = 429, {"Retry-After": "7"}
    Refuse.body = json.dumps({"error": {"code": code, "message": message}}).encode()
    with pytest.raises(CloudError) as e:
        refusing.ask("s", "u")
    assert e.value.kind == kind and e.value.code == code and e.value.retry_after == 7.0
    assert f"HTTP 429 (code {code}): {message}" in str(e.value) and "secret" not in str(e.value)


def test_a_bare_429_or_server_error_still_means_wait(refusing):
    Refuse.status, Refuse.body, Refuse.headers = 429, b"", {}
    with pytest.raises(CloudError) as e:
        refusing.ask("s", "u")
    assert e.value.kind == "rate" and "rate limit reached" in str(e.value)
    Refuse.status = 503
    with pytest.raises(CloudError) as e:
        refusing.ask("s", "u")
    assert e.value.kind == "busy"
    Refuse.status = 401
    with pytest.raises(CloudError) as e:
        refusing.ask("s", "u")
    assert e.value.kind == "other" and "check the key" in str(e.value)


# --- PatientCloud -----------------------------------------------------------------------------

def test_patient_cloud_waits_out_rate_limits_and_reports_request_time_only():
    clock = Clock()
    busy = [CloudError("HTTP 429 (code 1302)", kind="rate"), CloudError("overloaded", kind="busy"),
            CloudError("offline", kind="network")]
    pc = PatientCloud(Flaky(busy, clock), pace=0, sleep=clock.sleep, clock=clock, **QUIET)
    assert pc.ask("s", "u") == "{smart light}"
    assert clock.slept == [5, 10, 20] and pc.last_latency == 0.5 and pc.stats()["waits"] == 3


def test_patient_cloud_uses_the_providers_wait_and_spaces_requests():
    clock = Clock()
    pc = PatientCloud(Flaky([CloudError("429", kind="rate", retry_after=12)], clock), pace=1.2,
                      sleep=clock.sleep, clock=clock, **QUIET)
    pc.ask("s", "u")
    pc.ask("s", "u")                       # 0.5 s answer, so 0.7 s more to keep 1.2 s between starts
    assert clock.slept == [12, 0.7]


def test_patient_cloud_stops_at_once_on_a_used_up_limit_and_stays_stopped():
    cloud = Flaky([CloudError("HTTP 429 (code 1308): limit will reset at midnight", kind="stop")])
    pc = PatientCloud(cloud, pace=0, sleep=lambda s: pytest.fail("must not wait"), **QUIET)
    with pytest.raises(CloudStopped, match="reset at midnight"):
        pc.ask("s", "u")
    with pytest.raises(CloudStopped):
        pc.ask("s", "u")
    assert cloud.calls == 1 and not pc.available


def test_patient_cloud_gives_up_after_the_longest_wait():
    clock = Clock()
    pc = PatientCloud(Flaky([CloudError("busy", kind="busy")] * 100, clock), pace=0, max_wait_s=120,
                      sleep=clock.sleep, clock=clock, **QUIET)
    with pytest.raises(CloudStopped, match="still refusing"):
        pc.ask("s", "u")
    assert sum(clock.slept) <= 120 and pc.stopped is None      # a later experiment may try again


def test_other_errors_are_not_retried():
    pc = PatientCloud(Flaky([CloudError("HTTP 401: check the key")]), pace=0, sleep=lambda s: None, **QUIET)
    with pytest.raises(CloudError, match="check the key") as e:
        pc.ask("s", "u")
    assert not isinstance(e.value, CloudStopped)


# --- the device test: pause, then continue ------------------------------------------------------

class StopsAfter(SimulatedCloud):
    """Answers like the oracle for `left` commands, then says the daily limit is used up."""

    label = "limited cloud"

    def __init__(self, left):
        self.left, self.asked = left, []

    def ask(self, system, user, temperature=0.3):
        if self.left == 0:
            raise CloudError("HTTP 429 (code 1308): Usage limit reached", kind="stop")
        self.left -= 1
        self.asked.append(user)
        return oracle(user)


class Counting(Sys):
    def __init__(self, name, fn):
        super().__init__(name, fn)
        self.asked = []

    def __call__(self, command):
        self.asked.append(command)
        return self.fn(command)


def test_devices_pause_when_the_limit_runs_out_and_continue_next_run(data, tmp_path):
    items, prompt, vocab = ex.load_items("test", data)
    out_dir = tmp_path / "devices_test"
    adapter, cloud = Counting("adapter", oracle), StopsAfter(15)
    s = ex.run_devices({"adapter": adapter, "cloud": CloudSystem(cloud, prompt, sleep=lambda x: None, **QUIET)},
                       items, vocab, out_dir, **QUIET)
    assert set(s["systems"]) == {"adapter"} and "comparisons" not in s          # no crash, cloud left out
    assert s["unfinished"]["cloud"]["done"] == 15 and "1308" in s["unfinished"]["cloud"]["why"]
    assert (out_dir / "items_cloud.partial.jsonl").exists() and not (out_dir / "items_cloud.jsonl").exists()

    adapter2, cloud2 = Counting("adapter", oracle), StopsAfter(1000)            # the next day
    s = ex.run_devices({"adapter": adapter2, "cloud": CloudSystem(cloud2, prompt, sleep=lambda x: None, **QUIET)},
                       items, vocab, out_dir, **QUIET)
    assert adapter2.asked == [] and len(cloud2.asked) == 25                    # only the missing 25
    assert set(s["systems"]) == {"adapter", "cloud"} and "unfinished" not in s
    assert s["systems"]["cloud"]["drs"]["mean"] == 1.0 and s["systems"]["cloud"]["n"] == 40
    assert not (out_dir / "items_cloud.partial.jsonl").exists()
    rows = [json.loads(l) for l in (out_dir / "items_cloud.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == [it["id"] for it in items]               # in the original order


def test_answers_saved_by_the_earlier_version_are_reused(data, tmp_path):
    items, _, vocab = ex.load_items("test", data)
    out_dir = tmp_path / "devices_test"
    first = Counting("adapter", oracle)
    ex.run_devices({"adapter": first}, items, vocab, out_dir, **QUIET)
    (out_dir / "items_adapter.meta.json").unlink()                             # as 0.8.1 left them
    again = Counting("adapter", lambda c: "{}")
    s = ex.run_devices({"adapter": again}, items, vocab, out_dir, **QUIET)
    assert again.asked == [] and s["systems"]["adapter"]["drs"]["mean"] == 1.0
    assert (out_dir / "items_adapter.meta.json").exists()


def test_changed_settings_or_fresh_redo_the_answers(data, tmp_path):
    items, _, vocab = ex.load_items("test", data)
    out_dir = tmp_path / "devices_test"
    ex.run_devices({"adapter": Counting("adapter", oracle)}, items, vocab, out_dir, **QUIET)
    other = Counting("adapter", oracle)
    other.fingerprint = {"system": "fake", "weights": "a newer adapter"}
    ex.run_devices({"adapter": other}, items, vocab, out_dir, **QUIET)
    assert len(other.asked) == 40
    fresh = Counting("adapter", oracle)
    fresh.fingerprint = other.fingerprint
    ex.run_devices({"adapter": fresh}, items, vocab, out_dir, fresh=True, **QUIET)
    assert len(fresh.asked) == 40


def test_a_line_cut_off_by_a_crash_is_ignored(tmp_path):
    saved = Saved(tmp_path / "items_x.jsonl", {"a": 1}, lambda r: r["id"])
    saved.add({"id": "1"})
    with open(saved.partial, "a") as f:
        f.write('{"id": "2", "half')
    again = Saved(tmp_path / "items_x.jsonl", {"a": 1}, lambda r: r["id"])
    assert set(again.rows) == {"1"}


# --- privacy and utility ----------------------------------------------------------------------

class AttackerStopsAfter(Attacker):
    def __init__(self, left):
        super().__init__(lambda q: q.splitlines()[1][1:4])
        self.left = left

    def ask(self, system, user, temperature=0.3):
        if self.left == 0:
            raise CloudError("HTTP 429 (code 1308): Usage limit reached", kind="stop")
        self.left -= 1
        return super().ask(system, user, temperature)


def test_privacy_pauses_and_continues(data, tmp_path):
    items, _, _ = ex.load_items("test", data, 10)
    rewrite = FakeStage({"Command:": "Turn on the light"})
    decoy = FakeStage({"Situations": "Start the coffee machine at seven\nWater the tomatoes in the garden"})
    args = dict(ns=(2, 4), sources=("file", "mixed"), live_cap=2, cost_n=2, sleep=lambda s: None, **QUIET)
    first = AttackerStopsAfter(25)
    s = ex.run_privacy(rewrite, decoy, first, items, tmp_path / "privacy", cost_cloud=first, **args)
    assert set(s["conditions"]) == {"N=2/file", "N=2/mixed"}                  # the finished ones only
    assert s["unfinished"]["N=4/file"] == {"done": 5, "total": 10, "why": s["unfinished"]["N=4/file"]["why"]}
    assert s["unfinished"]["N=4/mixed"]["done"] == 0 and "cost" not in s
    second = AttackerStopsAfter(1000)
    s = ex.run_privacy(rewrite, decoy, second, items, tmp_path / "privacy", cost_cloud=second, **args)
    assert len(second.queries) == 15 + 3 * 2                                    # 15 attacks + cloud time (N=0, 2, 4)
    assert set(s["conditions"]) == {"N=2/file", "N=2/mixed", "N=4/file", "N=4/mixed"} and "unfinished" not in s
    assert set(s["cost"]) == {"0", "2", "4"} and s["cloud_requests"]["requests"] == 21
    assert all(c["attack_success"]["n"] == 10 for c in s["conditions"].values())


def test_utility_pauses_and_continues(home, tmp_path):
    step1 = FakeStage({"kitchen": "{smart light}", "living room": "{smart light}"})
    step3 = FakeStage({"Its suggestion:": '[{"device": "light.kitchen_lights", "action": "turn_off"}]'})

    def run(cloud):
        app = HomeLLaMA(home, step1, step3, prefs=PreferenceStore(tmp_path / "p"))
        shield = app.setup_privshield("simulated", log_path=tmp_path / "ps.jsonl")
        shield.cloud = cloud
        return ex.run_utility(app, shield, tmp_path / "utility", **QUIET)

    class Limited(SimulatedCloud):
        def __init__(self, left):
            self.left = left

        def ask(self, system, user, temperature=0.3):
            if self.left == 0:
                raise CloudError("HTTP 429 (code 1308): Usage limit reached", kind="stop")
            self.left -= 1
            return super().ask(system, user, temperature)

    s = run(Limited(1))
    assert s["unfinished"]["cases"]["done"] < 44 and s["asked_cloud"] == 1
    s = run(Limited(1000))
    assert s["n_cases"] == 44 and "unfinished" not in s and s["asked_cloud"] >= 1 and s["errors"] == 0


# --- the whole run keeps trying by itself -------------------------------------------------------

class Overloaded(SimulatedCloud):
    """Like Z.ai on a busy evening: refuses (code 1305) until the outage ends, then answers."""

    label = "busy cloud"
    outage = True

    def ask(self, system, user, temperature=0.3):
        if Overloaded.outage:
            raise CloudError("HTTP 429 (code 1305): The service may be temporarily overloaded", kind="busy")
        return super().ask(system, user, temperature)


def suite_with_stand_ins(tmp_path, data, home, monkeypatch):
    import os
    import sys
    import types
    from fakes import FakeLM
    from homellama.evaluation import suite
    fake_mlx = types.ModuleType("mlx_lm.sample_utils")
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
    import homellama.app as app_module
    import homellama.privshield as ps
    for module in (ps, app_module):
        monkeypatch.setattr(module, "make_cloud", lambda choice, model=None, *a, **k: Overloaded())
    return suite


ARGV = ["all", "--data-dir", "data", "--checkpoints", "", "--temps", "0", "--seeds", "1", "--subset", "8",
        "--cloud", "zai", "--ns", "2", "--sources", "file", "--privacy-limit", "5", "--cost-n", "2", "--pii-limit", "3"]


def test_the_run_waits_out_an_overloaded_cloud_by_itself(data, home, tmp_path, monkeypatch, capsys):
    suite = suite_with_stand_ins(tmp_path, data, home, monkeypatch)
    waits = []

    def sleep(s):
        waits.append(s)
        if s >= 600:                        # the 10 minutes between tries: the outage is over by then
            Overloaded.outage = False

    monkeypatch.setattr(suite, "SLEEP", sleep)
    Overloaded.outage = True
    suite.main(ARGV)
    printed = capsys.readouterr().out
    assert "Trying them again at" in printed and "--- try 2 ---" in printed and "All done" in printed
    assert 600 in waits and "--- try 3 ---" not in printed
    root = tmp_path / "results" / "eval" / "final"
    for exp in ("devices_test", "privacy", "utility"):
        summary = json.loads((root / exp / "summary.json").read_text())
        assert "unfinished" not in summary, exp
    assert "cloud" in json.loads((root / "devices_test" / "summary.json").read_text())["systems"]


def test_the_run_stops_trying_after_the_time_given(data, home, tmp_path, monkeypatch, capsys):
    suite = suite_with_stand_ins(tmp_path, data, home, monkeypatch)
    monkeypatch.setattr(suite, "SLEEP", lambda s: None)
    Overloaded.outage = True
    suite.main(ARGV + ["--keep-trying", "0"])
    printed = capsys.readouterr().out
    assert "Not finished yet" in printed and "Trying them again" not in printed and "1305" in printed
