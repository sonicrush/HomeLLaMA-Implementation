"""Unit tests for the explicit interaction state machine (no collaborators)."""

import pytest

from interaction_manager import (
    InteractionEvent as EV,
    InteractionState as ST,
    InteractionStateMachine,
    InvalidStateTransitionError,
)

ACC, ADV, REJ, CAN = EV.DECISION_ACCEPT, EV.DECISION_ADVICE, EV.DECISION_REJECT, EV.CANCEL


def _to_accept(machine):
    machine.fire(EV.SUBMIT_COMMAND)
    machine.fire(EV.PLAN_GENERATED)


class TestBasics:
    def test_initial_state_is_idle(self):
        sm = InteractionStateMachine()
        assert sm.state is ST.IDLE

    def test_submit_command_leads_to_revising(self):
        sm = InteractionStateMachine()
        assert sm.fire(EV.SUBMIT_COMMAND) is ST.REVISING

    def test_full_accept_path_reaches_completed(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        assert sm.state is ST.AWAITING_DECISION
        sm.fire(ACC)
        assert sm.state is ST.EXECUTING
        sm.fire(EV.EXECUTION_SUCCEEDED)
        assert sm.state is ST.COMPLETED
        assert sm.is_terminal

    def test_invalid_event_raises(self):
        sm = InteractionStateMachine()
        with pytest.raises(InvalidStateTransitionError):
            sm.fire(ACC)  # cannot accept anything before a plan exists

    def test_error_message_lists_allowed_events(self):
        sm = InteractionStateMachine()
        with pytest.raises(InvalidStateTransitionError) as info:
            sm.fire(ACC)
        assert "submit_command" in str(info.value)  # IDLE only allows SUBMIT

    def test_allowed_events_in_awaiting_decision(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        assert sm.allowed_events() == {ACC, ADV, REJ, CAN}

    def test_can_reports_false_for_invalid(self):
        sm = InteractionStateMachine()
        assert sm.can(EV.SUBMIT_COMMAND)
        assert not sm.can(ACC)

    @pytest.mark.parametrize("terminal", [ST.COMPLETED, ST.CANCELLED, ST.FAILED])
    def test_terminal_states_accept_nothing(self, terminal):
        sm = InteractionStateMachine(initial=terminal)
        assert sm.is_terminal
        for event in EV:
            assert not sm.can(event)
            with pytest.raises(InvalidStateTransitionError):
                sm.fire(event)

    def test_history_records_transitions(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        history = sm.history
        assert [(t.from_state, t.event, t.to_state) for t in history] == [
            ("idle", "submit_command", "revising"),
            ("revising", "plan_generated", "awaiting_decision"),
        ]
        assert history[0].to_dict().keys() == {"at", "event", "from_state", "to_state"}


class TestAdviceAndRejectPaths:
    def test_advice_loop_returns_to_awaiting_decision(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        sm.fire(ADV)                     # -> AWAITING_ADVICE
        assert sm.state is ST.AWAITING_ADVICE
        sm.fire(EV.ADVICE_PROVIDED)      # -> REVISING
        sm.fire(EV.PLAN_GENERATED)       # -> AWAITING_DECISION
        assert sm.state is ST.AWAITING_DECISION

    def test_reject_granted_visits_cloud_consulting(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        sm.fire(REJ)
        assert sm.state is ST.AWAITING_CLOUD_PERMISSION
        sm.fire(EV.CLOUD_PERMISSION_GRANTED)
        assert sm.state is ST.CLOUD_CONSULTING
        sm.fire(EV.CLOUD_ADVICE_RECEIVED)
        assert sm.state is ST.REVISING

    def test_reject_denied_returns_to_awaiting_decision(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        sm.fire(REJ)
        sm.fire(EV.CLOUD_PERMISSION_DENIED)
        assert sm.state is ST.AWAITING_DECISION

    def test_cloud_failure_returns_to_awaiting_decision(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        sm.fire(REJ)
        sm.fire(EV.CLOUD_PERMISSION_GRANTED)
        sm.fire(EV.CLOUD_CONSULTATION_FAILED)
        assert sm.state is ST.AWAITING_DECISION

    def test_execution_failure_goes_to_failed(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        sm.fire(ACC)
        sm.fire(EV.EXECUTION_FAILED)
        assert sm.state is ST.FAILED

    def test_first_generation_failure_goes_to_failed(self):
        sm = InteractionStateMachine()
        sm.fire(EV.SUBMIT_COMMAND)
        sm.fire(EV.GENERATION_FAILED)
        assert sm.state is ST.FAILED

    def test_revision_failure_keeps_session_alive(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        sm.fire(ADV)
        sm.fire(EV.ADVICE_PROVIDED)
        sm.fire(EV.REVISION_FAILED)
        assert sm.state is ST.AWAITING_DECISION  # previous plan still stands

    @pytest.mark.parametrize(
        "path",
        [
            [CAN],                                    # from AWAITING_DECISION
            [ADV, CAN],                               # from AWAITING_ADVICE
            [REJ, CAN],                               # from AWAITING_CLOUD_PERMISSION
        ],
    )
    def test_cancel_reachable_from_every_waiting_state(self, path):
        sm = InteractionStateMachine()
        _to_accept(sm)
        for event in path:
            sm.fire(event)
        assert sm.state is ST.CANCELLED and sm.is_terminal

    def test_cannot_cancel_mid_execution(self):
        sm = InteractionStateMachine()
        _to_accept(sm)
        sm.fire(ACC)                     # EXECUTING is transient+internal:
        with pytest.raises(InvalidStateTransitionError):
            sm.fire(CAN)                 # only success/failure may follow
