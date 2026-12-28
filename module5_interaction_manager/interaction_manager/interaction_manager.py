"""The :class:`InteractionManager` facade: the public entry point.

This is the only class the rest of the HomeLLaMA system needs to know.
It implements the Multi-party Interaction module of the paper
(section IV-C, Fig. 6): the user, the local SLM (HomeLLaMAModel),
PrivShield and the device controller (SmartHomeController) -- with the
three user decisions ACCEPT / ADVICE / REJECT.

Two ways to drive it
--------------------
1. Step by step (voice/GUI frontends, tests)::

       mgr = InteractionManager(model=slm, controller=ctrl,
                                priv_shield=shield)      # + user_io=None
       session = mgr.start_interaction("brighten the bedroom", user_id="alice")
       session = mgr.submit_decision(UserDecision.ADVICE,
                                     advice_text="bedside lamp only")
       session = mgr.submit_decision(UserDecision.ACCEPT)   # executes + records

2. Autonomous loop (CLI demo, simple integrations): pass a ``user_io``
   implementing the :class:`~interaction_manager.interfaces.UserIO`
   protocol and call ``run_interaction``; the manager asks, decides and
   loops until the session is terminal.

Safety properties (enforced by the state machine, not conventions):
  * the controller is reachable ONLY via an explicit ACCEPT;
  * after execution the session is COMPLETED (terminal): a second
    ACCEPT raises instead of executing again;
  * an identical plan fingerprint cannot be re-executed within
    ``duplicate_window_seconds`` (configurable, force=True overrides);
  * user cancellation at any prompt executes nothing and records nothing.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

from .config import InteractionManagerConfig, coerce_config
from .data_types import (
    ActionPlan,
    InteractionRecord,
    UserDecision,
)
from .exceptions import (
    ActiveInteractionExistsError,
    CloudConsultationError,
    ConfigError,
    ControllerExecutionError,
    DuplicatePlanExecutionError,
    InteractionCancelledError,
    InteractionLimitError,
    InteractionManagerError,
    ModelGenerationError,
    NoActiveInteractionError,
)
from .interfaces import HomeLLaMAModel, PrivShield, SmartHomeController, UserIO
from .record_store import InteractionRecordStore
from .session import InteractionSession
from .state_machine import InteractionEvent

logger = logging.getLogger("interaction_manager.manager")

#: Method sets used for the friendly "collaborator does not implement the
#: interface" checks in __init__ (structural duck typing).
_REQUIRED_METHODS = {
    "model": ("generate_plan",),
    "controller": ("execute_plan",),
    "priv_shield": ("consult_cloud",),
    "user_io": ("show_plan", "ask_decision", "ask_advice_text",
                "ask_cloud_permission", "notify"),
}


def _require_collaborator(name: str, obj: Any, methods) -> None:
    """Raise a helpful ConfigError when a collaborator is missing or
    does not implement the protocol methods (fail fast at construction)."""
    if obj is None:
        raise ConfigError(
            f"InteractionManager requires '{name}' "
            f"(implements {', '.join(methods)}); got None"
        )
    missing = [m for m in methods if not callable(getattr(obj, m, None))]
    if missing:
        raise ConfigError(
            f"Collaborator '{name}' ({type(obj).__name__}) is missing required "
            f"method(s): {', '.join(missing)}. See interaction_manager/interfaces.py."
        )


class InteractionManager:
    """Coordinates user <-> local SLM <-> PrivShield <-> controller."""

    def __init__(
        self,
        config: Union[None, InteractionManagerConfig, Dict[str, Any]] = None,
        model: HomeLLaMAModel = None,
        controller: SmartHomeController = None,
        priv_shield: Optional[PrivShield] = None,
        user_io: Optional[UserIO] = None,
        record_store: Optional[InteractionRecordStore] = None,
    ):
        self.config = coerce_config(config)
        _require_collaborator("model", model, _REQUIRED_METHODS["model"])
        _require_collaborator("controller", controller, _REQUIRED_METHODS["controller"])
        if priv_shield is not None:
            _require_collaborator("priv_shield", priv_shield, _REQUIRED_METHODS["priv_shield"])
        if user_io is not None:
            _require_collaborator("user_io", user_io, _REQUIRED_METHODS["user_io"])

        self._model = model
        self._controller = controller
        self._priv_shield = priv_shield
        self._user_io = user_io
        self._store = record_store or InteractionRecordStore(
            self.config.records_path, enabled=self.config.save_records
        )
        self._active: Optional[InteractionSession] = None
        logger.info(
            "InteractionManager ready (model=%s, controller=%s, priv_shield=%s, "
            "user_io=%s, records=%s)",
            type(model).__name__, type(controller).__name__,
            "on" if priv_shield else "off",
            "on" if user_io else "off", self._store.path,
        )

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def active_session(self) -> Optional[InteractionSession]:
        """The current (or last, if terminal) session."""
        return self._active

    @property
    def has_open_session(self) -> bool:
        return self._active is not None and not self._active.is_terminal

    # ------------------------------------------------------------------ #
    # Starting an interaction
    # ------------------------------------------------------------------ #
    def start_interaction(
        self, command: str, user_id: Optional[str] = None
    ) -> InteractionSession:
        """Submit a command, generate the first plan, present it.

        ``user_id`` comes from Module 1's UserSession (voice recognition)
        and flows into the records and the SLM call.  ``None`` = guest.
        """
        if not isinstance(command, str) or not command.strip():
            raise ConfigError(f"command must be a non-empty string, got {command!r}")
        if self.has_open_session:
            raise ActiveInteractionExistsError(
                "An interaction is already open ("
                f"{self._active.session_id}, state {self._active.state.value}). "
                "Cancel it or finish it before starting a new one."
            )
        session = InteractionSession(command=command.strip(), user_id=user_id)
        self._active = session
        self._fire(session, InteractionEvent.SUBMIT_COMMAND)  # -> REVISING
        self._generate_initial(session)
        return session

    def start_interaction_from_user_session(
        self, user_session: Any
    ) -> InteractionSession:
        """Bridge from Module 1 (VoiceRecognition): accepts anything with
        ``.transcript`` + ``.user_id`` (its UserSession), or a dict with
        ``transcript``/``command`` keys.  No import of Module 1 -- duck
        typing keeps the modules loosely coupled."""
        if isinstance(user_session, dict):
            command = user_session.get("transcript") or user_session.get("command")
            user_id = user_session.get("user_id")
        else:
            command = getattr(user_session, "transcript", None)
            user_id = getattr(user_session, "user_id", None)
        if not command:
            raise ConfigError(
                "start_interaction_from_user_session: no command found "
                "(expected .transcript/.user_id attributes or dict keys)"
            )
        return self.start_interaction(str(command), user_id)

    # ------------------------------------------------------------------ #
    # The three decisions (paper section IV-C)
    # ------------------------------------------------------------------ #
    def submit_decision(
        self,
        decision: Union[UserDecision, str],
        advice_text: Optional[str] = None,
        cloud_permission: Optional[bool] = None,
        force: bool = False,
    ) -> InteractionSession:
        """Apply the user's decision to the current plan.

        ACCEPT  -> executes (only after the duplicate guard) and records.
        ADVICE  -> needs ``advice_text``; regenerates and re-presents.
        REJECT  -> needs ``cloud_permission`` (True/False):
                    True  -> PrivShield consult, recovered recommendation
                             becomes advice, regenerate locally;
                    False -> policy from config.cloud_denied_policy.

        ``force=True`` only affects ACCEPT: it overrides the duplicate
        fingerprint guard (deliberate re-execution).
        """
        session = self._require_active()
        if isinstance(decision, str):
            decision = UserDecision.from_str(decision)

        if decision is UserDecision.ACCEPT:
            return self._accept(session, force=force)

        if decision is UserDecision.ADVICE:
            if advice_text is None or not str(advice_text).strip():
                raise InteractionManagerError(
                    "ADVICE decision requires non-empty advice_text "
                    "(the natural-language instruction from the user)."
                )
            self._fire(session, InteractionEvent.DECISION_ADVICE)      # -> AWAITING_ADVICE
            session.add_advice(str(advice_text).strip(), source="user")
            self._fire(session, InteractionEvent.ADVICE_PROVIDED)       # -> REVISING
            return self._revise(session)

        if decision is UserDecision.REJECT:
            if cloud_permission is None:
                raise InteractionManagerError(
                    "REJECT decision requires cloud_permission (True/False): "
                    "did the user authorise cloud assistance?"
                )
            self._fire(session, InteractionEvent.DECISION_REJECT)      # -> AWAITING_CLOUD_PERMISSION
            return self._handle_reject(session, bool(cloud_permission))

        raise InteractionManagerError(f"Unknown decision: {decision!r}")

    # ------------------------------------------------------------------ #
    # Cancellation
    # ------------------------------------------------------------------ #
    def cancel(self, reason: str = "cancelled by caller") -> InteractionSession:
        """Cancel the open interaction cleanly: nothing executes, nothing
        is recorded, state becomes CANCELLED (terminal)."""
        session = self._require_active()
        self._fire(session, InteractionEvent.CANCEL)
        session.cancellation_reason = reason
        self._note(session, f"Interaction cancelled ({reason}). Nothing was executed.")
        logger.info("session %s cancelled: %s", session.session_id, reason)
        return session

    # ------------------------------------------------------------------ #
    # Autonomous loop (CLI demo / simple integrations)
    # ------------------------------------------------------------------ #
    def run_interaction(
        self, command: str, user_id: Optional[str] = None
    ) -> InteractionSession:
        """Run the complete interaction cycle, asking the user through the
        injected :class:`UserIO` until the session is terminal.

        Errors are handled in-loop where possible: generation/consultation
        failures notify the user and keep the session alive; execution
        failure ends it as FAILED; cancellation ends it as CANCELLED.
        """
        io = self._user_io
        if io is None:
            raise ConfigError(
                "run_interaction needs a user_io (UserIO protocol); "
                "use start_interaction/submit_decision for headless driving."
            )
        session: Optional[InteractionSession] = None
        try:
            session = self.start_interaction(command, user_id)
        except ModelGenerationError as e:
            # the very first plan died: session is FAILED (terminal)
            session = self._active
            io.notify(f"Plan generation failed: {e}")

        # Errors are handled PER ITERATION so a recoverable failure (bad
        # revision, cloud hiccup, duplicate guard) never aborts the loop:
        # the user is notified and decides again.  Cancellation and
        # execution failure end the session.
        while session is not None and not session.is_terminal:
            try:
                decision = io.ask_decision(session)
                if decision is UserDecision.ACCEPT:
                    self.submit_decision(UserDecision.ACCEPT)
                elif decision is UserDecision.ADVICE:
                    advice = io.ask_advice_text(session)
                    self.submit_decision(UserDecision.ADVICE, advice_text=advice)
                elif decision is UserDecision.REJECT:
                    permission = io.ask_cloud_permission(session)
                    self.submit_decision(UserDecision.REJECT,
                                          cloud_permission=permission)
                else:  # pragma: no cover - UserDecision is closed
                    raise InteractionManagerError(f"unknown decision {decision!r}")
            except InteractionCancelledError as e:
                self.cancel(e.reason)
                io.notify(f"Interaction cancelled: {e.reason}")
            except KeyboardInterrupt:
                self.cancel("interrupted (Ctrl+C)")
                io.notify("Interaction cancelled (Ctrl+C). Nothing was executed.")
            except DuplicatePlanExecutionError as e:
                # accept refused by the fingerprint guard: the session is
                # still open; user may decide again (or force via API).
                io.notify(f"Blocked: {e}")
            except (ModelGenerationError, CloudConsultationError) as e:
                # previous plan stands (or session FAILED if the first
                # generation died -- the loop condition exits then).
                io.notify(f"Recovered without executing anything: {e}")
            except ControllerExecutionError as e:
                io.notify(f"Plan execution FAILED: {e}")
        return session

    # ------------------------------------------------------------------ #
    # Records
    # ------------------------------------------------------------------ #
    def list_records(self) -> List[InteractionRecord]:
        """All accepted-interaction records (Module 7 reads this)."""
        return self._store.load_all()

    # ================================================================== #
    # Internals
    # ================================================================== #
    def _require_active(self) -> InteractionSession:
        if self._active is None or self._active.is_terminal:
            state = "no session yet" if self._active is None else \
                f"last session is {self._active.state.value}"
            raise NoActiveInteractionError(
                f"No open interaction ({state}); call start_interaction() first."
            )
        return self._active

    def _fire(self, session: InteractionSession, event: InteractionEvent) -> None:
        """Apply one state-machine event (logs the transition)."""
        session.machine.fire(event)

    def _note(self, session: InteractionSession, message: str) -> None:
        """Explanations shown to the user and kept on the session."""
        session.notices.append(message)
        if self._user_io is not None:
            self._user_io.notify(message)
        logger.info("session %s: %s", session.session_id, message)

    # ------------------------------------------------------------------ #
    # Plan generation (first call + revisions)
    # ------------------------------------------------------------------ #
    def _call_model(self, session: InteractionSession) -> ActionPlan:
        """One HomeLLaMAModel call, wrapped + validated + stamped."""
        try:
            plan = self._model.generate_plan(
                session.command, session.advice_texts(), session.user_id
            )
        except ModelGenerationError:
            raise
        except Exception as e:  # any backend crash -> typed error
            raise ModelGenerationError(
                f"HomeLLaMAModel.generate_plan failed: {e}"
            ) from e
        if not isinstance(plan, ActionPlan):
            raise ModelGenerationError(
                f"HomeLLaMAModel must return an ActionPlan, got {type(plan).__name__}"
            )
        if not plan.actions:
            raise ModelGenerationError(
                "HomeLLaMAModel returned a plan with no actions; refusing to "
                "present an empty plan."
            )
        # Stamp provenance (manager is the single source of truth).
        plan.revision = (session.current_plan.revision + 1) if session.current_plan else 0
        plan.source = session.plan_source()
        if not plan.model_name:
            plan.model_name = type(self._model).__name__
        return plan

    def _generate_initial(self, session: InteractionSession) -> None:
        """First generation: on failure the session dies as FAILED."""
        try:
            plan = self._call_model(session)
        except ModelGenerationError as e:
            self._fire(session, InteractionEvent.GENERATION_FAILED)   # -> FAILED
            logger.error("initial generation failed for session %s: %s",
                         session.session_id, e)
            raise
        session.current_plan = plan
        self._fire(session, InteractionEvent.PLAN_GENERATED)          # -> AWAITING_DECISION
        self._present(session)

    def _revise(self, session: InteractionSession) -> InteractionSession:
        """Regenerate after advice/cloud advice.  A failed revision keeps
        the previous plan and returns to AWAITING_DECISION (robustness:
        one bad regeneration must not destroy the interaction)."""
        # machine is in REVISING here
        if session.revision_count >= self.config.max_revisions:
            self._fire(session, InteractionEvent.REVISION_FAILED)      # -> AWAITING_DECISION
            raise InteractionLimitError(
                f"Reached max_revisions={self.config.max_revisions}; the previous "
                f"plan is still available."
            )
        try:
            plan = self._call_model(session)
        except ModelGenerationError as e:
            self._fire(session, InteractionEvent.REVISION_FAILED)      # -> AWAITING_DECISION
            self._note(session, f"Plan revision failed; previous plan stands. ({e})")
            raise
        session.current_plan = plan
        self._fire(session, InteractionEvent.PLAN_GENERATED)          # -> AWAITING_DECISION
        self._present(session)
        return session

    def _present(self, session: InteractionSession) -> None:
        """Display the proposed plan through the frontend, if any."""
        if self._user_io is not None:
            self._user_io.show_plan(session.current_plan, session)

    # ------------------------------------------------------------------ #
    # REJECT: cloud permission -> PrivShield (or local fallback)
    # ------------------------------------------------------------------ #
    def _handle_reject(
        self, session: InteractionSession, granted: bool
    ) -> InteractionSession:
        # machine is in AWAITING_CLOUD_PERMISSION here
        if granted:
            self._fire(session, InteractionEvent.CLOUD_PERMISSION_GRANTED)  # -> CLOUD_CONSULTING
            return self._consult_cloud(session)
        self._fire(session, InteractionEvent.CLOUD_PERMISSION_DENIED)       # -> AWAITING_DECISION
        if self.config.cloud_denied_policy == "regenerate":
            # Best-effort local regeneration, as advised by the paper's
            # "continue with local processing".
            self._fire(session, InteractionEvent.DECISION_ADVICE)          # -> AWAITING_ADVICE
            session.add_advice(
                "User declined cloud assistance; produce your best local plan.",
                source="system",
            )
            self._fire(session, InteractionEvent.ADVICE_PROVIDED)           # -> REVISING
            return self._revise(session)
        # Default policy "explain": stay local, explain, keep the plan.
        self._note(
            session,
            "Cloud assistance declined -- continuing with the local plan. "
            "You can still accept it, give advice, or cancel.",
        )
        return session

    def _consult_cloud(self, session: InteractionSession) -> InteractionSession:
        """REJECT + permission granted: PrivShield -> recovered advice -> regenerate."""
        # machine is in CLOUD_CONSULTING here
        if self._priv_shield is None:
            self._fire(session, InteractionEvent.CLOUD_CONSULTATION_FAILED)  # -> AWAITING_DECISION
            self._note(
                session,
                "Cloud assistance is not configured (no PrivShield provided); "
                "the local plan still stands.",
            )
            return session
        try:
            recommendation = self._priv_shield.consult_cloud(
                session.command, session.advice_texts()
            )
        except InteractionCancelledError:
            raise
        except Exception as e:
            self._fire(session, InteractionEvent.CLOUD_CONSULTATION_FAILED)  # -> AWAITING_DECISION
            self._note(session, f"Cloud consultation failed; local plan stands. ({e})")
            raise CloudConsultationError(
                f"PrivShield.consult_cloud failed: {e}"
            ) from e
        if not isinstance(recommendation, str) or not recommendation.strip():
            self._fire(session, InteractionEvent.CLOUD_CONSULTATION_FAILED)  # -> AWAITING_DECISION
            self._note(session, "Cloud consultation returned no usable advice; "
                                 "local plan stands.")
            raise CloudConsultationError(
                "PrivShield returned an empty recommendation; refusing to "
                "regenerate from nothing."
            )
        # Paper: "feed it into HomeLLaMAModel as additional advice".
        session.add_advice(recommendation.strip(), source="cloud")
        session.cloud_consulted = True
        self._fire(session, InteractionEvent.CLOUD_ADVICE_RECEIVED)          # -> REVISING
        self._note(session, "Cloud recommendation recovered by PrivShield; "
                             "regenerating a local plan with it as advice.")
        return self._revise(session)

    # ------------------------------------------------------------------ #
    # ACCEPT: duplicate guard -> execute -> record
    # ------------------------------------------------------------------ #
    def _accept(self, session: InteractionSession, force: bool) -> InteractionSession:
        plan = session.current_plan
        fingerprint = plan.fingerprint()

        # 1) Duplicate-execution guard (BEFORE any state change so a refusal
        #    leaves the session exactly as it was).
        if self.config.prevent_duplicate_execution and not force:
            executed_at = self._store.was_executed_within(
                fingerprint, self.config.duplicate_window_seconds
            )
            if executed_at is not None:
                raise DuplicatePlanExecutionError(
                    fingerprint, executed_at, self.config.duplicate_window_seconds
                )

        # 2) Only now does the plan become "approved": EXECUTING is
        #    reachable solely through this transition.
        self._fire(session, InteractionEvent.DECISION_ACCEPT)          # -> EXECUTING

        try:
            result = self._controller.execute_plan(plan)
        except Exception as e:
            self._finish_failed_execution(session, {"success": False, "error": str(e)})
            raise ControllerExecutionError(
                f"SmartHomeController raised while executing plan {plan.plan_id}: {e}"
            ) from e
        ok = result.get("success", True) if isinstance(result, dict) else True
        if not ok:
            self._finish_failed_execution(session, result)
            raise ControllerExecutionError(
                f"SmartHomeController reported failure for plan {plan.plan_id}",
                result=result,
            )

        # 3) Success: terminal COMPLETED (a second ACCEPT in this session is
        #    now impossible by construction) + local record.
        self._fire(session, InteractionEvent.EXECUTION_SUCCEEDED)    # -> COMPLETED
        record = session.to_record(
            status="completed",
            execution_result=result if isinstance(result, dict) else {"success": True},
            include_state_history=self.config.store_state_history_in_records,
        )
        self._store.append(record)
        session.record = record
        self._note(
            session,
            f"Plan executed ({len(plan.actions)} action(s)) and recorded "
            f"as {record.record_id}.",
        )
        return session

    def _finish_failed_execution(
        self, session: InteractionSession, result: Dict[str, Any]
    ) -> None:
        """Controller failure: session ends FAILED; record saved (by default)
        with status='execution_failed' for later analysis."""
        self._fire(session, InteractionEvent.EXECUTION_FAILED)        # -> FAILED
        if self.config.save_failed_executions:
            record = session.to_record(
                status="execution_failed",
                execution_result=result,
                include_state_history=self.config.store_state_history_in_records,
            )
            self._store.append(record)
            session.record = record
        self._note(session, f"Plan execution failed: {result}")
