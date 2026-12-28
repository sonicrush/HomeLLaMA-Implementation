"""Typed exception hierarchy for the InteractionManager module.

The Interaction Manager coordinates the user, the local SLM
(HomeLLaMAModel), PrivShield and the device controller
(SmartHomeController).  Every failure mode in that workflow maps to one
exception class here, so the caller (a voice frontend, the CLI demo, or
a test) can branch on *what went wrong* instead of parsing strings.

All exceptions derive from :class:`InteractionManagerError`, so a caller
can also just catch the base class.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional


class InteractionManagerError(Exception):
    """Base class for every error raised by this module."""


class ConfigError(InteractionManagerError):
    """Bad configuration, bad argument types, or a collaborator object
    that does not implement the required interface (see ``interfaces.py``)."""


class InvalidStateTransitionError(InteractionManagerError):
    """An event was fired in a state where it is not allowed.

    This is the guard that makes "never execute an unapproved plan" and
    "never execute the same plan twice" impossible to violate: e.g.
    firing ``DECISION_ACCEPT`` again after the session already reached
    ``COMPLETED`` raises this instead of touching the controller.
    """

    def __init__(self, state: Any, event: Any, allowed: Iterable[Any] = ()):
        self.state = state
        self.event = event
        self.allowed = list(allowed)
        allowed_txt = ", ".join(getattr(a, "value", str(a)) for a in self.allowed) or "none"
        super().__init__(
            f"Cannot apply '{getattr(event, 'value', event)}' in state "
            f"'{getattr(state, 'value', state)}' (allowed: {allowed_txt})"
        )


class NoActiveInteractionError(InteractionManagerError):
    """A decision/cancel was submitted while no interaction is active."""


class ActiveInteractionExistsError(InteractionManagerError):
    """A new interaction was started while another one is still open.

    The manager handles one interaction at a time on purpose: a home
    assistant conversation is a single turn, and this keeps the
    accept/execute path free of interleaving bugs.  Cancel or finish the
    current one first."""


class ModelGenerationError(InteractionManagerError):
    """The local SLM (HomeLLaMAModel) failed, returned something that is
    not an :class:`~interaction_manager.data_types.ActionPlan`, or
    returned a plan with no actions at all."""


class CloudConsultationError(InteractionManagerError):
    """PrivShield failed while consulting the cloud.  The session is NOT
    lost: the previous local plan is still available for accept/advice."""


class ControllerExecutionError(InteractionManagerError):
    """The SmartHomeController raised or reported failure while executing
    an approved plan.  The session ends in the FAILED state and (by
    default) a record with status ``execution_failed`` is saved."""

    def __init__(self, message: str, result: Optional[dict] = None):
        self.result = result
        super().__init__(message)


class DuplicatePlanExecutionError(InteractionManagerError):
    """Execution refused: an identical plan (same action fingerprint) was
    already executed within the configured guard window.

    Pass ``force=True`` to ``submit_decision`` to deliberately re-execute
    (e.g. the user really wants the lights toggled again)."""

    def __init__(self, fingerprint: str, executed_at: float, window: float):
        self.fingerprint = fingerprint
        self.executed_at = executed_at
        self.window = window
        super().__init__(
            f"Refusing to execute plan (fingerprint {fingerprint[:12]}...): an "
            f"identical plan was already executed at epoch {executed_at:.0f} within "
            f"the {window:.0f}s duplicate-guard window. Pass force=True to allow it."
        )


class InteractionLimitError(InteractionManagerError):
    """A configured safety limit was exceeded (e.g. max revisions after
    endless advice loops).  The session stays usable with its last plan."""


class InteractionCancelledError(InteractionManagerError):
    """Raised by user-interface callbacks (or by the demo's Ctrl+C
    handler) to abort the interaction cleanly.

    The manager catches it, moves the session to the CANCELLED state and
    *nothing is executed*.  Nothing is recorded either: only accepted
    interactions produce records (project requirement).
    """

    def __init__(self, reason: str = "cancelled by user"):
        self.reason = reason
        super().__init__(f"interaction cancelled: {reason}")
