"""Unit tests for the InteractionManager facade, using fakes for every
collaborator (the mocking pattern the project plan prescribes for modules
that are not implemented yet).

Each requirement gets at least one test:
  ACCEPT  -> executes only after approval, exactly once, and records
  ADVICE  -> feedback appended to context, SLM regenerates, re-presented
  REJECT  -> cloud permission flow through PrivShield, or local fallback
  safety  -> duplicate guard, never-execute-unapproved, errors, cancel
"""

from typing import Any, Dict, List, Optional, Sequence

import pytest

from interaction_manager import (
    ActionPlan,
    ActiveInteractionExistsError,
    CloudConsultationError,
    ConfigError,
    ControllerExecutionError,
    DuplicatePlanExecutionError,
    InteractionCancelledError,
    InteractionLimitError,
    InteractionManager,
    InteractionManagerConfig,
    InteractionManagerError,
    InteractionRecord,
    InteractionRecordStore,
    InteractionState as ST,
    InvalidStateTransitionError,
    ModelGenerationError,
    NoActiveInteractionError,
    PlanAction,
    UserDecision,
)


# ---------------------------------------------------------------------------
# Fakes (implement the protocols; no torch, no cloud, no devices)
# ---------------------------------------------------------------------------

class FakeModel:
    def __init__(self, plans=None, fail=False, empty=False):
        self.calls: List[Dict[str, Any]] = []
        self.plans = plans if plans is not None else [make_plan()]
        self.fail = fail
        self.empty = empty

    def generate_plan(self, command, advice=(), user_id=None):
        self.calls.append({"command": command, "advice": list(advice),
                           "user_id": user_id})
        if self.fail:
            raise RuntimeError("SLM backend exploded")
        if self.empty:
            return ActionPlan(actions=[], explanation="nothing")
        item = self.plans.pop(0) if isinstance(self.plans, list) else self.plans
        if callable(item):
            return item(command, advice)
        if isinstance(item, Exception):
            raise item
        return item


class FakeController:
    def __init__(self, fail=False, report_failure=False):
        self.executed: List[ActionPlan] = []
        self.fail = fail
        self.report_failure = report_failure

    def execute_plan(self, plan):
        self.executed.append(plan)
        if self.fail:
            raise RuntimeError("device offline")
        return {"success": not self.report_failure,
                "executed_actions": len(plan.actions)}


class FakePrivShield:
    def __init__(self, response="[Cloud recommendation] do it nicely", fail=False):
        self.calls: List[Dict[str, Any]] = []
        self.response = response
        self.fail = fail

    def consult_cloud(self, command, advice=()):
        self.calls.append({"command": command, "advice": list(advice)})
        if self.fail:
            raise RuntimeError("cloud unreachable")
        return self.response


class FakeUserIO:
    """Minimal UserIO for the autonomous loop (mirrors ScriptedUserIO;
    a decision step may carry its advice/permission follow-up directly)."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.shown: List[ActionPlan] = []
        self.notes: List[str] = []
        self._pending = None

    def _next(self):
        if not self.steps:
            raise InteractionCancelledError("script exhausted")
        return self.steps.pop(0)

    def show_plan(self, plan, session):
        self.shown.append(plan)

    def ask_decision(self, session):
        step = self._next()
        if "cancel" in step:
            raise InteractionCancelledError(step["cancel"])
        self._pending = step
        return UserDecision.from_str(step["decision"])

    def ask_advice_text(self, session):
        step, self._pending = self._pending, None
        if step is None or "advice" not in step:
            step = self._next()
        return str(step["advice"])

    def ask_cloud_permission(self, session):
        step, self._pending = self._pending, None
        if step is None or "permission" not in step:
            step = self._next()
        return bool(step["permission"])

    def notify(self, message):
        self.notes.append(message)


def make_plan(tag="light.a", action="turn_on") -> ActionPlan:
    return ActionPlan(actions=[PlanAction(tag, action, {"x": 1})],
                      explanation=f"plan {tag}")


def make_manager(tmp_path, model=None, controller=None, priv_shield="auto",
                 user_io=None, **cfg) -> InteractionManager:
    config = InteractionManagerConfig(
        records_path=str(tmp_path / "records.jsonl"), **cfg
    )
    return InteractionManager(
        config=config,
        model=model or FakeModel(),
        controller=controller or FakeController(),
        priv_shield=FakePrivShield() if priv_shield == "auto" else priv_shield,
        user_io=user_io,
    )


# ---------------------------------------------------------------------------
# Construction / start
# ---------------------------------------------------------------------------

class TestConstruction:
    def test_model_is_required(self, tmp_path):
        with pytest.raises(ConfigError):
            InteractionManager(model=None, controller=FakeController())

    def test_controller_is_required(self, tmp_path):
        with pytest.raises(ConfigError):
            InteractionManager(model=FakeModel(), controller=None)

    def test_collaborator_missing_method_fails_fast(self, tmp_path):
        with pytest.raises(ConfigError, match="generate_plan"):
            InteractionManager(model=object(), controller=FakeController())

    def test_priv_shield_optional(self, tmp_path):
        mgr = make_manager(tmp_path, priv_shield=None)
        assert mgr.start_interaction("hi") is not None

    def test_start_rejects_empty_command(self, tmp_path):
        with pytest.raises(ConfigError):
            make_manager(tmp_path).start_interaction("   ")

    def test_only_one_open_session(self, tmp_path):
        mgr = make_manager(tmp_path, model=FakeModel(plans=lambda c, a: make_plan()))
        mgr.start_interaction("first")
        with pytest.raises(ActiveInteractionExistsError):
            mgr.start_interaction("second")
        mgr.cancel("done")
        mgr.start_interaction("second")  # terminal -> a new one is fine
        assert mgr.active_session.command == "second"


class TestStartInteraction:
    def test_first_plan_generated_and_presented(self, tmp_path):
        io = FakeUserIO([])
        mgr = make_manager(tmp_path, user_io=io)
        session = mgr.start_interaction("brighten the bedroom", user_id="alice")
        assert session.state is ST.AWAITING_DECISION
        assert session.current_plan.actions
        assert io.shown == [session.current_plan]

    def test_model_receives_command_user_and_no_advice_initially(self, tmp_path):
        model = FakeModel()
        mgr = make_manager(tmp_path, model=model)
        mgr.start_interaction("turn on the lights", user_id="bob")
        assert model.calls == [{"command": "turn on the lights",
                                "advice": [], "user_id": "bob"}]

    def test_initial_generation_failure_is_fatal(self, tmp_path):
        mgr = make_manager(tmp_path, model=FakeModel(fail=True))
        with pytest.raises(ModelGenerationError):
            mgr.start_interaction("hello")
        assert mgr.active_session.state is ST.FAILED

    def test_empty_plan_counts_as_generation_error(self, tmp_path):
        mgr = make_manager(tmp_path, model=FakeModel(empty=True))
        with pytest.raises(ModelGenerationError):
            mgr.start_interaction("hello")

    def test_start_from_module1_user_session_duck_types(self, tmp_path):
        class UserSession:  # what Module 1 returns
            transcript = "brighten the bedroom"
            user_id = "alice"
        mgr = make_manager(tmp_path)
        session = mgr.start_interaction_from_user_session(UserSession())
        assert session.command == "brighten the bedroom"
        assert session.user_id == "alice"

    def test_start_from_dict_session(self, tmp_path):
        mgr = make_manager(tmp_path)
        session = mgr.start_interaction_from_user_session(
            {"transcript": "dim the kitchen", "user_id": None}
        )
        assert session.command == "dim the kitchen" and session.user_id is None

    def test_start_from_object_without_command_raises(self, tmp_path):
        with pytest.raises(ConfigError):
            make_manager(tmp_path).start_interaction_from_user_session(object())


# ---------------------------------------------------------------------------
# ACCEPT
# ---------------------------------------------------------------------------

class TestAccept:
    def test_accept_executes_and_records(self, tmp_path):
        controller = FakeController()
        mgr = make_manager(tmp_path, controller=controller)
        session = mgr.start_interaction("turn on the lights", user_id="alice")
        result = mgr.submit_decision(UserDecision.ACCEPT)
        assert result.state is ST.COMPLETED
        assert len(controller.executed) == 1
        assert controller.executed[0] is session.current_plan
        record = session.record
        assert record is not None and record.status == "completed"
        # requirement: original command + final approved plan are saved
        assert record.command == "turn on the lights"
        assert record.plan["actions"] == session.current_plan.to_dict()["actions"]
        assert record.user_id == "alice"
        assert [r.command for r in mgr.list_records()] == ["turn on the lights"]

    def test_nothing_executes_before_an_explicit_accept(self, tmp_path):
        controller = FakeController()
        model = FakeModel(plans=[make_plan("v1"), make_plan("v2")])
        mgr = make_manager(tmp_path, model=model, controller=controller)
        mgr.start_interaction("turn on the lights")
        assert controller.executed == []          # plan shown, NOT executed
        mgr.submit_decision(UserDecision.ADVICE, advice_text="smaller")
        assert controller.executed == []          # revision still not executed
        mgr.submit_decision(UserDecision.ACCEPT)
        assert len(controller.executed) == 1      # only the explicit ACCEPT runs
        assert controller.executed[0].actions[0].device == "v2"

    def test_second_accept_in_same_session_is_impossible(self, tmp_path):
        controller = FakeController()
        mgr = make_manager(tmp_path, controller=controller)
        mgr.start_interaction("turn on the lights")
        mgr.submit_decision(UserDecision.ACCEPT)
        with pytest.raises(NoActiveInteractionError):
            mgr.submit_decision(UserDecision.ACCEPT)   # session is terminal
        assert len(controller.executed) == 1           # executed exactly once

    def test_record_contains_state_history_by_default(self, tmp_path):
        mgr = make_manager(tmp_path)
        mgr.start_interaction("x")
        mgr.submit_decision(UserDecision.ACCEPT)
        events = [t["event"] for t in mgr.list_records()[0].state_history]
        assert events[:1] == ["submit_command"]
        assert "decision_accept" in events and "execution_succeeded" in events


# ---------------------------------------------------------------------------
# ADVICE
# ---------------------------------------------------------------------------

class TestAdvice:
    def test_advice_regenerates_and_re_presents(self, tmp_path):
        model = FakeModel(plans=[make_plan("light.all"), make_plan("light.lamp")])
        io = FakeUserIO([])
        mgr = make_manager(tmp_path, model=model, user_io=io)
        mgr.start_interaction("brighten the bedroom")
        session = mgr.submit_decision(UserDecision.ADVICE,
                                      advice_text="bedside lamp only")
        assert session.state is ST.AWAITING_DECISION
        assert session.current_plan.actions[0].device == "light.lamp"
        assert session.current_plan.revision == 1
        assert session.current_plan.source == "local+user_advice"
        assert io.shown[-1] is session.current_plan       # re-displayed
        assert model.calls[-1]["advice"] == ["bedside lamp only"]  # context kept

    def test_advice_requires_text(self, tmp_path):
        mgr = make_manager(tmp_path)
        mgr.start_interaction("x")
        with pytest.raises(InteractionManagerError, match="advice_text"):
            mgr.submit_decision(UserDecision.ADVICE, advice_text="   ")
        assert mgr.active_session.state is ST.AWAITING_DECISION  # untouched
        mgr.cancel("cleanup")

    def test_advice_accumulates_over_rounds(self, tmp_path):
        model = FakeModel(plans=[make_plan("a"), make_plan("b"), make_plan("c")])
        mgr = make_manager(tmp_path, model=model)
        mgr.start_interaction("x")
        mgr.submit_decision(UserDecision.ADVICE, advice_text="first note")
        session = mgr.submit_decision(UserDecision.ADVICE, advice_text="second note")
        assert session.advice_texts() == ["first note", "second note"]
        assert session.current_plan.revision == 2
        assert model.calls[-1]["advice"] == ["first note", "second note"]

    def test_revision_failure_keeps_previous_plan(self, tmp_path):
        model = FakeModel(plans=[make_plan("good"), RuntimeError("kaboom")])
        mgr = make_manager(tmp_path, model=model)
        mgr.start_interaction("x")
        with pytest.raises(ModelGenerationError):
            mgr.submit_decision(UserDecision.ADVICE, advice_text="anything")
        session = mgr.active_session
        assert session.state is ST.AWAITING_DECISION
        assert session.current_plan.actions[0].device == "good"
        # and the user can still accept the old plan afterwards:
        mgr.submit_decision(UserDecision.ACCEPT)
        assert session.state is ST.COMPLETED

    def test_max_revisions_limit(self, tmp_path):
        model = FakeModel(plans=lambda c, a: make_plan())
        mgr = make_manager(tmp_path, model=model, max_revisions=2)
        mgr.start_interaction("x")
        mgr.submit_decision(UserDecision.ADVICE, advice_text="one")
        mgr.submit_decision(UserDecision.ADVICE, advice_text="two")
        with pytest.raises(InteractionLimitError):
            mgr.submit_decision(UserDecision.ADVICE, advice_text="three")
        assert mgr.active_session.state is ST.AWAITING_DECISION


# ---------------------------------------------------------------------------
# REJECT (cloud permission flow)
# ---------------------------------------------------------------------------

class TestReject:
    def test_reject_with_permission_consults_privshield(self, tmp_path):
        shield = FakePrivShield()
        model = FakeModel(plans=[make_plan("v1"), make_plan("v2")])
        mgr = make_manager(tmp_path, model=model, priv_shield=shield)
        mgr.start_interaction("let the party begin", user_id="alice")
        session = mgr.submit_decision(UserDecision.REJECT, cloud_permission=True)
        assert session.state is ST.AWAITING_DECISION
        assert len(shield.calls) == 1
        # the recovered recommendation became extra advice:
        assert session.advice_texts() == [shield.response]
        assert session.cloud_consulted is True
        # the SLM regenerated locally with the cloud advice:
        assert model.calls[-1]["advice"] == [shield.response]
        assert session.current_plan.actions[0].device == "v2"
        assert session.current_plan.source == "local+cloud_advice"

    def test_reject_requires_explicit_permission_argument(self, tmp_path):
        mgr = make_manager(tmp_path)
        mgr.start_interaction("x")
        with pytest.raises(InteractionManagerError, match="cloud_permission"):
            mgr.submit_decision(UserDecision.REJECT)
        assert mgr.active_session.state is ST.AWAITING_DECISION
        mgr.cancel("cleanup")

    def test_reject_denied_stays_local_and_explains(self, tmp_path):
        shield = FakePrivShield()
        io = FakeUserIO([])
        mgr = make_manager(tmp_path, priv_shield=shield, user_io=io)
        mgr.start_interaction("x")
        session = mgr.submit_decision(UserDecision.REJECT, cloud_permission=False)
        assert session.state is ST.AWAITING_DECISION
        assert shield.calls == []                    # cloud never touched
        assert any("declined" in n.lower() for n in session.notices)
        assert io.notes and session.current_plan is not None
        # and the user can still accept:
        mgr.submit_decision(UserDecision.ACCEPT)
        assert session.state is ST.COMPLETED

    def test_reject_denied_regenerate_policy(self, tmp_path):
        model = FakeModel(plans=[make_plan("v1"), make_plan("v2")])
        mgr = make_manager(tmp_path, model=model, cloud_denied_policy="regenerate")
        mgr.start_interaction("x")
        session = mgr.submit_decision(UserDecision.REJECT, cloud_permission=False)
        assert session.advice_texts() == [
            "User declined cloud assistance; produce your best local plan."
        ]
        assert session.current_plan.actions[0].device == "v2"

    def test_reject_granted_without_privshield_degrades_gracefully(self, tmp_path):
        mgr = make_manager(tmp_path, priv_shield=None)
        mgr.start_interaction("x")
        session = mgr.submit_decision(UserDecision.REJECT, cloud_permission=True)
        assert session.state is ST.AWAITING_DECISION
        assert any("not configured" in n for n in session.notices)

    def test_privshield_failure_recovers_with_local_plan(self, tmp_path):
        shield = FakePrivShield(fail=True)
        mgr = make_manager(tmp_path, priv_shield=shield)
        mgr.start_interaction("x")
        with pytest.raises(CloudConsultationError):
            mgr.submit_decision(UserDecision.REJECT, cloud_permission=True)
        session = mgr.active_session
        assert session.state is ST.AWAITING_DECISION
        assert session.current_plan is not None     # local plan still stands
        assert session.cloud_consulted is False

    def test_privshield_empty_advice_is_an_error(self, tmp_path):
        shield = FakePrivShield(response="   ")
        mgr = make_manager(tmp_path, priv_shield=shield)
        mgr.start_interaction("x")
        with pytest.raises(CloudConsultationError):
            mgr.submit_decision(UserDecision.REJECT, cloud_permission=True)
        assert mgr.active_session.state is ST.AWAITING_DECISION

    def test_full_reject_then_accept_records_cloud_provenance(self, tmp_path):
        shield = FakePrivShield()
        model = FakeModel(plans=[make_plan("v1"), make_plan("v2")])
        mgr = make_manager(tmp_path, model=model, priv_shield=shield)
        mgr.start_interaction("party", user_id="alice")
        mgr.submit_decision(UserDecision.REJECT, cloud_permission=True)
        mgr.submit_decision(UserDecision.ACCEPT)
        record = mgr.list_records()[0]
        assert record.cloud_consulted is True
        assert record.revision_count == 1
        assert record.plan["source"] == "local+cloud_advice"


# ---------------------------------------------------------------------------
# Duplicate-execution guard
# ---------------------------------------------------------------------------

class TestDuplicateGuard:
    def test_identical_plan_blocked_within_window(self, tmp_path):
        model = FakeModel(plans=lambda c, a: make_plan())
        mgr = make_manager(tmp_path, model=model)
        mgr.start_interaction("turn on the lights")
        mgr.submit_decision(UserDecision.ACCEPT)
        mgr.start_interaction("turn on the lights")     # same command -> same plan
        with pytest.raises(DuplicatePlanExecutionError):
            mgr.submit_decision(UserDecision.ACCEPT)

    def test_force_overrides_guard(self, tmp_path):
        model = FakeModel(plans=lambda c, a: make_plan())
        controller = FakeController()
        mgr = make_manager(tmp_path, model=model, controller=controller)
        mgr.start_interaction("turn on the lights")
        mgr.submit_decision(UserDecision.ACCEPT)
        mgr.start_interaction("turn on the lights")
        mgr.submit_decision(UserDecision.ACCEPT, force=True)
        assert len(controller.executed) == 2

    def test_guard_can_be_disabled(self, tmp_path):
        model = FakeModel(plans=lambda c, a: make_plan())
        mgr = make_manager(tmp_path, model=model, prevent_duplicate_execution=False)
        mgr.start_interaction("x")
        mgr.submit_decision(UserDecision.ACCEPT)
        mgr.start_interaction("x")
        mgr.submit_decision(UserDecision.ACCEPT)   # no exception
        assert mgr.active_session.state is ST.COMPLETED

    def test_window_expiry_allows_reexecution(self, tmp_path):
        clock = {"t": 1000.0}
        store = InteractionRecordStore(str(tmp_path / "r.jsonl"),
                                        now_fn=lambda: clock["t"])
        model = FakeModel(plans=lambda c, a: make_plan())
        config = InteractionManagerConfig(records_path=str(tmp_path / "r.jsonl"),
                                          duplicate_window_seconds=10)
        mgr = InteractionManager(config=config, model=model,
                                 controller=FakeController(),
                                 priv_shield=None, record_store=store)
        mgr.start_interaction("x")
        mgr.submit_decision(UserDecision.ACCEPT)
        clock["t"] += 11                                # beyond the window
        mgr.start_interaction("x")
        mgr.submit_decision(UserDecision.ACCEPT)        # fine now
        assert mgr.active_session.state is ST.COMPLETED


# ---------------------------------------------------------------------------
# Errors and cancellation
# ---------------------------------------------------------------------------

class TestErrorsAndCancellation:
    def test_controller_exception_marks_failed_and_records(self, tmp_path):
        controller = FakeController(fail=True)
        mgr = make_manager(tmp_path, controller=controller)
        mgr.start_interaction("x")
        with pytest.raises(ControllerExecutionError):
            mgr.submit_decision(UserDecision.ACCEPT)
        session = mgr.active_session
        assert session.state is ST.FAILED
        assert session.record.status == "execution_failed"
        assert mgr.list_records()[0].status == "execution_failed"

    def test_controller_reported_failure_raises(self, tmp_path):
        controller = FakeController(report_failure=True)
        mgr = make_manager(tmp_path, controller=controller)
        mgr.start_interaction("x")
        with pytest.raises(ControllerExecutionError) as info:
            mgr.submit_decision(UserDecision.ACCEPT)
        assert info.value.result["success"] is False

    def test_failed_executions_not_saved_when_disabled(self, tmp_path):
        controller = FakeController(fail=True)
        mgr = make_manager(tmp_path, controller=controller,
                           save_failed_executions=False)
        mgr.start_interaction("x")
        with pytest.raises(ControllerExecutionError):
            mgr.submit_decision(UserDecision.ACCEPT)
        assert mgr.list_records() == []

    def test_cancel_executes_and_records_nothing(self, tmp_path):
        controller = FakeController()
        mgr = make_manager(tmp_path, controller=controller)
        mgr.start_interaction("x")
        session = mgr.cancel("user walked away")
        assert session.state is ST.CANCELLED
        assert session.cancellation_reason == "user walked away"
        assert controller.executed == []
        assert mgr.list_records() == []

    def test_decision_without_active_session_raises(self, tmp_path):
        with pytest.raises(NoActiveInteractionError):
            make_manager(tmp_path).submit_decision(UserDecision.ACCEPT)

    def test_cancel_after_reject_denied(self, tmp_path):
        mgr = make_manager(tmp_path)
        mgr.start_interaction("x")
        mgr.submit_decision(UserDecision.REJECT, cloud_permission=False)
        mgr.cancel("changed mind")  # deny put us back at AWAITING_DECISION
        assert mgr.active_session.state is ST.CANCELLED


# ---------------------------------------------------------------------------
# Autonomous loop (run_interaction)
# ---------------------------------------------------------------------------

class TestRunInteraction:
    def test_scripted_accept_cycle(self, tmp_path):
        io = FakeUserIO([{"decision": "accept"}])
        mgr = make_manager(tmp_path, user_io=io)
        session = mgr.run_interaction("turn on the lights", user_id="alice")
        assert session.state is ST.COMPLETED
        assert len(io.shown) == 1
        assert mgr.list_records()[0].command == "turn on the lights"

    def test_scripted_advice_then_accept(self, tmp_path):
        model = FakeModel(plans=[make_plan("v1"), make_plan("v2")])
        io = FakeUserIO([{"decision": "advice", "advice": "quieter"},
                         {"decision": "accept"}])
        mgr = make_manager(tmp_path, model=model, user_io=io)
        session = mgr.run_interaction("play music")
        assert session.state is ST.COMPLETED
        assert len(model.calls) == 2
        assert io.shown[-1].revision == 1

    def test_scripted_reject_cloud_then_accept(self, tmp_path):
        shield = FakePrivShield()
        model = FakeModel(plans=[make_plan("v1"), make_plan("v2")])
        io = FakeUserIO([{"decision": "reject", "permission": True},
                         {"decision": "accept"}])
        mgr = make_manager(tmp_path, model=model, priv_shield=shield, user_io=io)
        session = mgr.run_interaction("party")
        assert session.state is ST.COMPLETED
        assert len(shield.calls) == 1

    def test_user_cancellation_mid_loop(self, tmp_path):
        controller = FakeController()
        io = FakeUserIO([{"cancel": "user bailed out"}])
        mgr = make_manager(tmp_path, controller=controller, user_io=io)
        session = mgr.run_interaction("x")
        assert session.state is ST.CANCELLED
        assert controller.executed == []
        assert any("cancelled" in n for n in io.notes)

    def test_loop_survives_revision_failure(self, tmp_path):
        model = FakeModel(plans=[make_plan("v1"), RuntimeError("boom"),
                                 make_plan("v2")])
        io = FakeUserIO([{"decision": "advice", "advice": "try again"},
                         {"decision": "advice", "advice": "again"},
                         {"decision": "accept"}])
        mgr = make_manager(tmp_path, model=model, user_io=io)
        session = mgr.run_interaction("x")
        # first advice crashed the model but the loop kept going:
        assert session.state is ST.COMPLETED
        assert session.current_plan.actions[0].device == "v2"

    def test_loop_reports_duplicate_and_lets_user_choose(self, tmp_path):
        model = FakeModel(plans=lambda c, a: make_plan())
        io = FakeUserIO([{"decision": "accept"},   # run 1: executes
                         {"decision": "accept"},   # run 2: blocked by guard
                         {"cancel": "user gives up"}])
        mgr = make_manager(tmp_path, model=model, user_io=io)
        mgr.run_interaction("x")
        session = mgr.run_interaction("x")
        assert session.state is ST.CANCELLED
        assert any("Blocked" in n for n in io.notes)

    def test_run_interaction_needs_user_io(self, tmp_path):
        with pytest.raises(ConfigError, match="user_io"):
            make_manager(tmp_path).run_interaction("x")

    def test_string_decisions_accepted_by_submit(self, tmp_path):
        mgr = make_manager(tmp_path)
        mgr.start_interaction("x")
        mgr.submit_decision("accept")
        assert mgr.active_session.state is ST.COMPLETED
