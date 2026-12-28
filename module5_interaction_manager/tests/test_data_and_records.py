"""Unit tests for data types and the local record store (JSONL persistence)."""

import json

import pytest

from interaction_manager import (
    ActionPlan,
    AdviceEntry,
    ConfigError,
    InteractionRecord,
    InteractionRecordStore,
    PlanAction,
    UserDecision,
)

FP = "light.living_room"


def sample_plan(**kwargs) -> ActionPlan:
    return ActionPlan(
        actions=[PlanAction(FP, "turn_on", {"brightness": 100})],
        explanation="test plan",
        **kwargs,
    )


def sample_record(status="completed", executed_at=100.0, fingerprint="abc123",
                  command="turn on the lights") -> InteractionRecord:
    return InteractionRecord(
        session_id="sess-1",
        user_id="alice",
        command=command,
        plan=sample_plan().to_dict(),
        plan_fingerprint=fingerprint,
        status=status,
        executed_at_epoch=executed_at,
    )


class TestDataTypes:
    def test_fingerprint_stable_for_identical_plans(self):
        assert sample_plan().fingerprint() == sample_plan().fingerprint()

    def test_fingerprint_changes_when_actions_differ(self):
        a = ActionPlan(actions=[PlanAction(FP, "turn_on")])
        b = ActionPlan(actions=[PlanAction(FP, "turn_off")])
        assert a.fingerprint() != b.fingerprint()

    def test_fingerprint_changes_when_order_differs(self):
        x = PlanAction("light.a", "turn_on")
        y = PlanAction("light.b", "turn_on")
        assert (ActionPlan(actions=[x, y]).fingerprint()
                != ActionPlan(actions=[y, x]).fingerprint())

    def test_plan_coerces_dict_actions(self):
        plan = ActionPlan(actions=[{"device": FP, "action": "turn_on",
                                    "params": {"b": 1}}])
        assert plan.actions[0] == PlanAction(FP, "turn_on", {"b": 1})

    def test_bad_action_dict_raises(self):
        with pytest.raises(ConfigError):
            ActionPlan(actions=[{"device": FP}])  # missing 'action'

    def test_plan_json_round_trip(self):
        plan = sample_plan()
        restored = ActionPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
        assert restored.fingerprint() == plan.fingerprint()
        assert restored.actions[0].params == {"brightness": 100}

    def test_decision_parser_aliases(self):
        assert UserDecision.from_str("1") is UserDecision.ACCEPT
        assert UserDecision.from_str("ADVICE") is UserDecision.ADVICE
        assert UserDecision.from_str(" r ") is UserDecision.REJECT

    def test_decision_parser_rejects_garbage(self):
        with pytest.raises(ConfigError):
            UserDecision.from_str("maybe")

    def test_advice_entry_round_trip(self):
        entry = AdviceEntry(text="lamp only", source="user").to_dict()
        restored = AdviceEntry.from_dict(entry)
        assert (restored.text, restored.source) == ("lamp only", "user")

    def test_record_round_trip_and_is_success(self):
        rec = sample_record()
        d = rec.to_dict()
        restored = InteractionRecord.from_dict(json.loads(json.dumps(d)))
        assert restored.to_dict() == d
        assert restored.is_success
        assert restored.plan["actions"][0]["device"] == FP


class TestRecordStore:
    def test_appends_and_loads(self, tmp_path):
        store = InteractionRecordStore(str(tmp_path / "r.jsonl"))
        store.append(sample_record(fingerprint="fp1"))
        store.append(sample_record(fingerprint="fp2", command="second"))
        loaded = store.load_all()
        assert len(loaded) == 2
        assert [r.command for r in loaded] == ["turn on the lights", "second"]

    def test_file_is_valid_jsonl(self, tmp_path):
        path = tmp_path / "r.jsonl"
        store = InteractionRecordStore(str(path))
        store.append(sample_record())
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        json.loads(lines[0])

    def test_duplicate_query_within_window(self, tmp_path):
        clock = {"t": 1000.0}
        store = InteractionRecordStore(str(tmp_path / "r.jsonl"),
                                        now_fn=lambda: clock["t"])
        store.append(sample_record(fingerprint="fpA", executed_at=1000.0))
        assert store.was_executed_within("fpA", window_seconds=30) == 1000.0
        clock["t"] = 1020.0
        assert store.was_executed_within("fpA", 30) == 1000.0
        clock["t"] = 1031.0
        assert store.was_executed_within("fpA", 30) is None  # window expired

    def test_unknown_fingerprint_never_blocks(self, tmp_path):
        store = InteractionRecordStore(str(tmp_path / "r.jsonl"))
        store.append(sample_record(fingerprint="fpA"))
        assert store.was_executed_within("fpB", 30) is None

    def test_failed_executions_do_not_block_reexecution(self, tmp_path):
        store = InteractionRecordStore(str(tmp_path / "r.jsonl"))
        store.append(sample_record(status="execution_failed", fingerprint="fpA"))
        assert store.was_executed_within("fpA", 30) is None

    def test_store_indexes_existing_file_on_startup(self, tmp_path):
        path = tmp_path / "r.jsonl"
        InteractionRecordStore(str(path)).append(
            sample_record(fingerprint="fpOld", executed_at=1.0)
        )
        fresh = InteractionRecordStore(str(path))  # reload from disk
        assert "fpOld" in fresh.executed_fingerprints()

    def test_disabled_store_writes_nothing(self, tmp_path):
        path = tmp_path / "r.jsonl"
        store = InteractionRecordStore(str(path), enabled=False)
        assert store.append(sample_record()) is False
        assert not path.exists()

    def test_corrupted_line_is_skipped_not_fatal(self, tmp_path):
        path = tmp_path / "r.jsonl"
        path.write_text(
            json.dumps(sample_record().to_dict()) + "\n{ broken json\n",
            encoding="utf-8",
        )
        store = InteractionRecordStore(str(path))
        assert len(store.load_all()) == 1

    def test_creates_parent_directories(self, tmp_path):
        path = tmp_path / "deep" / "nested" / "r.jsonl"
        store = InteractionRecordStore(str(path))
        store.append(sample_record())
        assert path.exists()
