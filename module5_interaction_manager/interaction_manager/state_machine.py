"""The explicit interaction state machine (project requirement).

Term paper: Section IV-D (multi-party interaction).

Original paper reference: HomeLLaMA section IV-C, Fig. 6 ("The user-assistant
interaction flow"): generate plan -> user decides accept / advice /
reject; advice regenerates; reject asks for cloud permission and goes
through PrivShield; only accept reaches the device controller; the
accepted interaction is recorded.

This module makes that flow an *explicit, validated* transition table
instead of scattered if/else flags, which is what guarantees the two hard
safety properties:

* an unapproved plan can never reach the controller (EXECUTING is only
  reachable via ``DECISION_ACCEPT`` from ``AWAITING_DECISION``);
* an accepted plan can never execute twice in one session (``COMPLETED``
  is terminal).

State graph::

                                   SUBMIT_COMMAND
                     IDLE ────────────────────────────► REVISING
                                                       │      ▲
                                      PLAN_GENERATED   │      │ ADVICE_PROVIDED
                     (revision failed, keep old plan)  ▼      │
                                   REVISION_FAILED ─►(back)    │
                                     AWAITING_DECISION ◄───────┘
                                     │   │   │   ▲   │
                       DECISION_     │   │   │   │   │ DECISION_REJECT
                         ACCEPT      │   │   │   │   ▼
                                     ▼   │   │   │   AWAITING_CLOUD_PERMISSION
                                EXECUTING   │   │   │CLOUD_PERMISSION_DENIED
                                     │   │   │   │   │(policy "explain")
                    EXECUTION_SUCCEEDED  │   │   │   │
                                     │   │   │   │   │ CLOUD_PERMISSION_GRANTED
                                     ▼   │   │   │   ▼
                                COMPLETED  │   │   CLOUD_CONSULTING ──failed──►
                                (terminal) │   │   │CLOUD_ADVICE_RECEIVED
                                           │   │   │
                    DECISION_ADVICE       │   │   └─recovered advice─► REVISING
                                           ▼   │
                                   AWAITING_ADVICE
                                           │
                        CANCEL (from any waiting state) ──► CANCELLED (terminal)

                                    EXECUTION_FAILED ──► FAILED (terminal)
                                    GENERATION_FAILED (first generation) ──► FAILED
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, List, Set, Tuple

from .data_types import now_iso
from .exceptions import InvalidStateTransitionError

logger = logging.getLogger("interaction_manager.state_machine")


class InteractionState(Enum):
    """Every state one interaction can be in.

    Waiting states (user input expected): ``AWAITING_DECISION``,
    ``AWAITING_ADVICE``, ``AWAITING_CLOUD_PERMISSION``.
    Transient states (synchronous collaborator calls, cannot be observed
    from outside a method call): ``REVISING``, ``CLOUD_CONSULTING``,
    ``EXECUTING``.
    Terminal states: ``COMPLETED`` (plan executed + recorded),
    ``CANCELLED`` (user aborted, nothing executed), ``FAILED``
    (unrecoverable error, documented on the session).
    """

    IDLE = "idle"
    REVISING = "revising"
    AWAITING_DECISION = "awaiting_decision"
    AWAITING_ADVICE = "awaiting_advice"
    AWAITING_CLOUD_PERMISSION = "awaiting_cloud_permission"
    CLOUD_CONSULTING = "cloud_consulting"
    EXECUTING = "executing"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in TERMINAL_STATES

    @property
    def is_waiting(self) -> bool:
        return self in WAITING_STATES


class InteractionEvent(Enum):
    """Events that drive the machine.  Collaborator results map to events
    (e.g. a PrivShield failure fires ``CLOUD_CONSULTATION_FAILED``), which
    keeps the error-handling policy in one auditable place."""

    SUBMIT_COMMAND = "submit_command"
    PLAN_GENERATED = "plan_generated"
    GENERATION_FAILED = "generation_failed"        # first generation -> FAILED
    REVISION_FAILED = "revision_failed"            # later failures -> keep old plan
    DECISION_ACCEPT = "decision_accept"
    DECISION_ADVICE = "decision_advice"
    ADVICE_PROVIDED = "advice_provided"
    DECISION_REJECT = "decision_reject"
    CLOUD_PERMISSION_GRANTED = "cloud_permission_granted"
    CLOUD_PERMISSION_DENIED = "cloud_permission_denied"
    CLOUD_ADVICE_RECEIVED = "cloud_advice_received"
    CLOUD_CONSULTATION_FAILED = "cloud_consultation_failed"
    EXECUTION_SUCCEEDED = "execution_succeeded"
    EXECUTION_FAILED = "execution_failed"
    CANCEL = "cancel"


TERMINAL_STATES: FrozenSet[InteractionState] = frozenset(
    {InteractionState.COMPLETED, InteractionState.CANCELLED, InteractionState.FAILED}
)

WAITING_STATES: FrozenSet[InteractionState] = frozenset(
    {
        InteractionState.AWAITING_DECISION,
        InteractionState.AWAITING_ADVICE,
        InteractionState.AWAITING_CLOUD_PERMISSION,
    }
)

#: The single source of truth: (current state, event) -> next state.
#: Anything not in this table is invalid and raises
#: :class:`~interaction_manager.exceptions.InvalidStateTransitionError`.
TRANSITIONS: Dict[Tuple[InteractionState, InteractionEvent], InteractionState] = {
    (InteractionState.IDLE, InteractionEvent.SUBMIT_COMMAND): InteractionState.REVISING,
    (InteractionState.REVISING, InteractionEvent.PLAN_GENERATED): InteractionState.AWAITING_DECISION,
    (InteractionState.REVISING, InteractionEvent.GENERATION_FAILED): InteractionState.FAILED,
    (InteractionState.REVISING, InteractionEvent.REVISION_FAILED): InteractionState.AWAITING_DECISION,
    (InteractionState.AWAITING_DECISION, InteractionEvent.DECISION_ACCEPT): InteractionState.EXECUTING,
    (InteractionState.AWAITING_DECISION, InteractionEvent.DECISION_ADVICE): InteractionState.AWAITING_ADVICE,
    (InteractionState.AWAITING_DECISION, InteractionEvent.DECISION_REJECT): InteractionState.AWAITING_CLOUD_PERMISSION,
    (InteractionState.AWAITING_DECISION, InteractionEvent.CANCEL): InteractionState.CANCELLED,
    (InteractionState.AWAITING_ADVICE, InteractionEvent.ADVICE_PROVIDED): InteractionState.REVISING,
    (InteractionState.AWAITING_ADVICE, InteractionEvent.CANCEL): InteractionState.CANCELLED,
    (InteractionState.AWAITING_CLOUD_PERMISSION, InteractionEvent.CLOUD_PERMISSION_GRANTED): InteractionState.CLOUD_CONSULTING,
    (InteractionState.AWAITING_CLOUD_PERMISSION, InteractionEvent.CLOUD_PERMISSION_DENIED): InteractionState.AWAITING_DECISION,
    (InteractionState.AWAITING_CLOUD_PERMISSION, InteractionEvent.CANCEL): InteractionState.CANCELLED,
    (InteractionState.CLOUD_CONSULTING, InteractionEvent.CLOUD_ADVICE_RECEIVED): InteractionState.REVISING,
    (InteractionState.CLOUD_CONSULTING, InteractionEvent.CLOUD_CONSULTATION_FAILED): InteractionState.AWAITING_DECISION,
    (InteractionState.EXECUTING, InteractionEvent.EXECUTION_SUCCEEDED): InteractionState.COMPLETED,
    (InteractionState.EXECUTING, InteractionEvent.EXECUTION_FAILED): InteractionState.FAILED,
}


@dataclass
class StateTransition:
    """One logged transition (kept on the session, optionally in the record)."""

    at: str
    event: str
    from_state: str
    to_state: str

    def to_dict(self) -> dict:
        return {"at": self.at, "event": self.event,
                "from_state": self.from_state, "to_state": self.to_state}


class InteractionStateMachine:
    """A tiny, auditable finite-state machine for one interaction.

    It knows nothing about models, controllers or users -- only states and
    events.  Every illegal transition raises
    :class:`~interaction_manager.exceptions.InvalidStateTransitionError`;
    there is no "silent best-effort" mode on purpose.

    Typical use is through :class:`~interaction_manager.interaction_manager.InteractionManager`,
    which fires the correct event for each API call; but the machine is
    fully usable (and unit-tested) on its own.
    """

    def __init__(self, initial: InteractionState = InteractionState.IDLE):
        self._state = initial
        self._history: List[StateTransition] = []

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def state(self) -> InteractionState:
        return self._state

    @property
    def history(self) -> List[StateTransition]:
        return list(self._history)

    @property
    def is_terminal(self) -> bool:
        return self._state.is_terminal

    def allowed_events(self) -> Set[InteractionEvent]:
        """Events that are legal in the current state (for prompts/UIs)."""
        return {e for (s, e) in TRANSITIONS if s == self._state}

    def can(self, event: InteractionEvent) -> bool:
        return (self._state, event) in TRANSITIONS

    # ------------------------------------------------------------------ #
    # The transition
    # ------------------------------------------------------------------ #
    def fire(self, event: InteractionEvent) -> InteractionState:
        """Validate and apply ``event``; return the new state.

        Raises :class:`InvalidStateTransitionError` when ``event`` is not
        allowed in the current state (including from terminal states).
        """
        current = self._state
        if current.is_terminal:
            raise InvalidStateTransitionError(current, event, allowed=())
        target = TRANSITIONS.get((current, event))
        if target is None:
            raise InvalidStateTransitionError(
                current, event, allowed=self.allowed_events()
            )
        self._state = target
        self._history.append(
            StateTransition(now_iso(), event.value, current.value, target.value)
        )
        logger.info("state: %s --%s--> %s", current.value, event.value, target.value)
        return target
