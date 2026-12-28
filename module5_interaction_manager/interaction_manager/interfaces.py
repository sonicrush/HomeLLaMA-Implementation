"""The integration contract: what each collaborator must provide.

The InteractionManager talks to the rest of the HomeLLaMA system ONLY
through the duck-typed protocols below (structural typing via
``typing.Protocol``): your module does NOT need to inherit from anything,
just implement the method(s) with matching names and semantics.  This is
exactly the "keep all modules independent, communicate through
well-defined interfaces" requirement -- and it is what makes the module
trivially testable (tests inject fakes, the CLI demo injects
simulations).

Contract summary (who implements what):

===============  ==========================================  ===========
Protocol         Implemented by                              Required?
===============  ==========================================  ===========
HomeLLaMAModel   the fine-tuned local SLM (Modules 2/3)       yes
SmartHomeController  device controller (Module 4)             yes
PrivShield       privacy-preserving cloud bridge (Module 6)   optional
UserIO           frontend (CLI demo; homellama_core UIs)    optional*
===============  ==========================================  ===========

*UserIO is required only for the autonomous loop
(:meth:`~interaction_manager.interaction_manager.InteractionManager.run_interaction`);
the step-by-step API (``start_interaction`` / ``submit_decision``) does
not need it -- the caller asks the user itself.

Semantics of each interface are documented on the protocol classes; the
CLI demo's simulated implementations (``demos/demo_modules.py``) double
as executable reference examples.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional, Protocol, Sequence, runtime_checkable

from .data_types import ActionPlan, UserDecision

if TYPE_CHECKING:  # pragma: no cover - only for type checkers / docs
    from .session import InteractionSession


@runtime_checkable
class HomeLLaMAModel(Protocol):
    """The local SLM (paper section IV-B): command + advice -> action plan.

    The model is the *only* place where language understanding happens;
    the manager never interprets the command itself.

    ``generate_plan`` must:

    * accept the ORIGINAL user command (verbatim, never rewritten);
    * accept ``advice``: the accumulated natural-language feedback,
      oldest first -- user advice, the recovered cloud recommendation
      (after a REJECT with cloud permission) and possible system notes.
      Regeneration quality comes from incorporating this context (paper:
      "re-generate the action plan by incorporating the user's advice
      into the prompt");
    * accept ``user_id`` (may be ``None`` for a guest) so the real SLM
      can retrieve that user's preference profiles (Module 7);
    * return an :class:`~interaction_manager.data_types.ActionPlan` with
      AT LEAST ONE action; empty plans are treated as generation errors;
    * raise freely on failure -- the manager wraps any exception into
      ``ModelGenerationError`` and keeps the session usable.
    """

    def generate_plan(
        self,
        command: str,
        advice: Sequence[str] = (),
        user_id: Optional[str] = None,
    ) -> ActionPlan: ...


@runtime_checkable
class PrivShield(Protocol):
    """The privacy-preserving cloud consultant (paper section IV-C2).

    Called ONLY after the user explicitly rejected a plan AND granted
    cloud permission -- never automatically, never otherwise.

    ``consult_cloud`` must:

    * obfuscate the query per the paper: rewrite the command (strip
      personal info), generate N adversarial commands, shuffle IDs, send
      the combined query to the cloud, then recover the true response by
      ID (Fig. 7);
    * send NOTHING but the obfuscated commands -- no user profiles, no
      home configuration (paper: "HomeLLaMA functions as ... a privacy
      guardian");
    * return the recovered cloud recommendation as plain text.  The
      manager appends it to the advice history (source="cloud") and asks
      the SLM to regenerate locally -- the cloud never generates the
      final plan;
    * be a pure function of its inputs (no UI, no blocking prompts).
    """

    def consult_cloud(self, command: str, advice: Sequence[str] = ()) -> str: ...


@runtime_checkable
class SmartHomeController(Protocol):
    """The device controller (Module 4; simulated now, MQTT/Home Assistant later).

    ``execute_plan`` receives an APPROVED :class:`ActionPlan` (this is
    the only place in the whole system where a plan reaches hardware)
    and must:

    * translate actions into device API calls (e.g. Home Assistant
      service calls) -- the manager treats them as opaque;
    * return a dict; ``{"success": True, ...}`` on success.  A dict with
      ``"success": False`` counts as a failed execution; anything else
      in the dict is stored in the record for evaluation (Module 8);
    * raise freely on failure -- wrapped into ``ControllerExecutionError``.
    """

    def execute_plan(self, plan: ActionPlan) -> Dict[str, Any]: ...


@runtime_checkable
class UserIO(Protocol):
    """Frontend callbacks for the autonomous interaction loop.

    Implemented by the CLI demo here, and in homellama_core by the terminal,
    the Mac page and the phone page:
    ``show_plan`` renders text/speech of the proposed plan,
    ``ask_decision``/``ask_advice_text``/``ask_cloud_permission`` collect
    the user's answers (speech recognition of the decision words, or
    buttons).

    Implementations should raise
    :class:`~interaction_manager.exceptions.InteractionCancelledError`
    when the user aborts (e.g. says "cancel", presses Ctrl+C) -- the
    manager then cancels the session cleanly and NOTHING is executed.
    """

    def show_plan(self, plan: ActionPlan, session: "InteractionSession") -> None: ...

    def ask_decision(self, session: "InteractionSession") -> UserDecision: ...

    def ask_advice_text(self, session: "InteractionSession") -> str: ...

    def ask_cloud_permission(self, session: "InteractionSession") -> bool: ...

    def notify(self, message: str) -> None: ...
