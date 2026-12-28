"""The caller-facing view of one interaction (one user command).

An :class:`InteractionSession` is created by
:meth:`~interaction_manager.interaction_manager.InteractionManager.start_interaction`
and carries everything about that one command's lifecycle: the original
command (never mutated), the accumulated advice, the current plan, the
state machine, and -- once accepted -- the persisted record.

The caller (voice frontend, GUI, CLI) receives sessions from the manager
and reads them; it never mutates them directly.  This is the module's
side of the "communicate through well-defined interfaces" requirement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .data_types import (
    ActionPlan,
    AdviceEntry,
    InteractionRecord,
    _new_id,
    now_iso,
)
from .state_machine import InteractionStateMachine

#: Sources of advice that count as "user-ish" feedback when the manager
#: stamps ``ActionPlan.source``.
_USER_LIKE_SOURCES = ("user", "system")


@dataclass
class InteractionSession:
    """State of one interaction from submit to completion."""

    command: str
    user_id: Optional[str] = None
    machine: InteractionStateMachine = field(
        default_factory=InteractionStateMachine, repr=False
    )
    session_id: str = field(default_factory=lambda: _new_id("sess"))
    created_at: str = field(default_factory=now_iso)
    started_epoch: float = field(default_factory=time.time)

    advice_history: List[AdviceEntry] = field(default_factory=list)
    current_plan: Optional[ActionPlan] = None
    cloud_consulted: bool = False
    notices: List[str] = field(default_factory=list)
    cancellation_reason: Optional[str] = None
    record: Optional[InteractionRecord] = None

    # ------------------------------------------------------------------ #
    # Read-only views
    # ------------------------------------------------------------------ #
    @property
    def state(self):
        return self.machine.state

    @property
    def is_terminal(self) -> bool:
        return self.machine.is_terminal

    @property
    def state_history(self):
        return self.machine.history

    @property
    def revision_count(self) -> int:
        return self.current_plan.revision if self.current_plan else 0

    @property
    def duration_seconds(self) -> float:
        return round(time.time() - self.started_epoch, 3)

    # ------------------------------------------------------------------ #
    # Mutations used by the manager only
    # ------------------------------------------------------------------ #
    def add_advice(self, text: str, source: str = "user") -> AdviceEntry:
        """Append feedback to the accumulated command context (paper:
        "incorporating the user's advice into the prompt")."""
        entry = AdviceEntry(text=text, source=source)
        self.advice_history.append(entry)
        return entry

    def advice_texts(self) -> List[str]:
        """All accumulated advice, oldest first -- the SLM's extra context."""
        return [e.text for e in self.advice_history]

    def plan_source(self) -> str:
        """Stamp for ``ActionPlan.source`` derived from the advice history."""
        has_user = any(e.source in _USER_LIKE_SOURCES for e in self.advice_history)
        has_cloud = any(e.source == "cloud" for e in self.advice_history)
        if has_user and has_cloud:
            return "local+user+cloud_advice"
        if has_cloud:
            return "local+cloud_advice"
        if has_user:
            return "local+user_advice"
        return "local"

    def to_record(
        self,
        status: str,
        execution_result: Dict[str, Any],
        include_state_history: bool = True,
    ) -> InteractionRecord:
        """Build the persisted record (called by the manager on accept)."""
        plan = self.current_plan
        return InteractionRecord(
            session_id=self.session_id,
            user_id=self.user_id,
            command=self.command,
            duration_seconds=self.duration_seconds,
            advice_history=[e.to_dict() for e in self.advice_history],
            cloud_consulted=self.cloud_consulted,
            revision_count=self.revision_count,
            plan=(plan.to_dict() if plan else {}),
            plan_fingerprint=(plan.fingerprint() if plan else ""),
            status=status,
            execution_result=execution_result or {},
            state_history=(
                [t.to_dict() for t in self.machine.history]
                if include_state_history
                else []
            ),
        )
