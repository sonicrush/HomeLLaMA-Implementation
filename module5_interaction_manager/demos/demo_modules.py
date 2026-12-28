"""Simulated collaborators for the CLI demo (executable reference examples).

Each class here implements one of the integration protocols
(``interaction_manager.interfaces``) with simple, fully offline logic:

* :class:`DemoHomeLLaMAModel`   -- rule-based stand-in for the fine-tuned
  SLM (Module 3).  Deterministic: same command + same advice ->
  same plan -> same fingerprint (that is what the "duplicate" scenario
  needs).
* :class:`DemoPrivShield`       -- walks through the paper's Fig. 7
  mechanism (rewrite command, N adversarial commands, shuffled IDs,
  recover the true response) with NO network call; the "cloud" answer is
  canned.
* :class:`DemoSmartHomeController` -- prints what it would do to each
  device and reports success.
* :class:`ScriptedUserIO`      -- UserIO fed from a scripted answer list
  (used by the demo scenarios and by tests as a fake frontend).
* :class:`InteractiveUserIO`    -- UserIO over stdin (the real CLI
  experience; Ctrl+C cancels cleanly).

The production teams replace these classes with their real modules; the
InteractionManager code does not change by a single line -- that is the
point of the protocol interfaces.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from interaction_manager import (
    ActionPlan,
    InteractionCancelledError,
    InteractionSession,
    PlanAction,
    UserDecision,
)

# ---------------------------------------------------------------------------
# A simulated local SLM (implements HomeLLaMAModel)
# ---------------------------------------------------------------------------

class DemoHomeLLaMAModel:
    """Rule-based stand-in for the fine-tuned local SLM (Module 3).

    Understands two demo domains (bedroom lighting, party mode) plus a
    generic fallback, and *incorporates the accumulated advice* the way
    the real SLM is prompted to: "bedside lamp only" narrows the plan,
    cloud advice enriches the party plan, "colorful" adds color scenes.
    """

    def __init__(self, name: str = "demo-slm"):
        self.name = name
        self.calls = 0

    # -- plan building blocks --------------------------------------------- #
    @staticmethod
    def _bedroom_all() -> List[PlanAction]:
        return [
            PlanAction("light.bedroom_ceiling", "turn_on", {"brightness": 100}),
            PlanAction("light.bedside_lamp", "turn_on", {"brightness": 70}),
            PlanAction("light.desk_lamp", "turn_on", {"brightness": 70}),
        ]

    @staticmethod
    def _bedside_only() -> List[PlanAction]:
        return [PlanAction("light.bedside_lamp", "turn_on", {"brightness": 70})]

    @staticmethod
    def _bedroom_colorful() -> List[PlanAction]:
        return [
            PlanAction("light.bedroom_ceiling", "turn_on",
                       {"brightness": 100, "color": "warm_color_loop"}),
            PlanAction("light.bedside_lamp", "turn_on",
                       {"brightness": 70, "color": "warm_color_loop"}),
            PlanAction("light.desk_lamp", "turn_on",
                       {"brightness": 70, "color": "warm_color_loop"}),
        ]

    @staticmethod
    def _party_basic() -> List[PlanAction]:
        return [
            PlanAction("light.living_room", "turn_on", {"brightness": 100}),
            PlanAction("media.music_player", "play", {"volume": 40}),
        ]

    @staticmethod
    def _party_colorful() -> List[PlanAction]:
        return [
            PlanAction("light.living_room", "turn_on",
                       {"brightness": 100, "color": "party_color_loop"}),
            PlanAction("media.music_player", "play", {"volume": 40}),
        ]

    @staticmethod
    def _party_rich() -> List[PlanAction]:
        return [
            PlanAction("light.living_room", "turn_on",
                       {"brightness": 100, "color": "party_color_loop"}),
            PlanAction("light.hallway", "turn_on",
                       {"brightness": 80, "color": "party_color_loop"}),
            PlanAction("media.music_player", "play",
                       {"volume": 45, "playlist": "party_mix"}),
            PlanAction("climate.air_conditioner", "set",
                       {"temperature": 22, "mode": "cool"}),
            PlanAction("vacuum.robot_vacuum", "dock", {}),
            PlanAction("lock.front_door", "unlock", {}),
        ]

    # -- the protocol method ------------------------------------------------ #
    def generate_plan(
        self, command: str, advice: Sequence[str] = (), user_id: Optional[str] = None
    ) -> ActionPlan:
        self.calls += 1
        cmd = command.lower()
        advice_text = " ".join(advice).lower()
        last_advice = advice[-1].lower() if advice else ""

        if "party" in cmd:
            if "cloud recommendation" in advice_text:
                actions, why = self._party_rich(), (
                    "Full party mode: dynamic lighting, upbeat playlist, cool "
                    "the room, dock the vacuum and unlock the front door for "
                    "guests (refined with the recovered cloud advice)."
                )
            elif "colorful" in advice_text:
                actions, why = self._party_colorful(), (
                    "Party mode with colorful lighting, following your advice."
                )
            else:
                actions, why = self._party_basic(), (
                    "Basic local party plan: living-room lights and music. "
                    "Tell me what a good party needs!"
                )
        elif any(k in cmd for k in ("brighten", "light", "lamp", "bedroom")):
            if "bedside" in advice_text and "only" in advice_text:
                actions, why = self._bedside_only(), (
                    "Bedside lamp only, exactly as you asked."
                )
            elif "colorful" in advice_text:
                actions, why = self._bedroom_colorful(), (
                    "Bedroom lighting with a warm color scene, per your advice."
                )
            else:
                actions, why = self._bedroom_all(), (
                    "Turn on all bedroom lights at full brightness."
                )
        else:
            actions, why = [
                PlanAction("assistant.speaker", "respond",
                           {"reply": f"(demo model) I would help with: '{command}'"})
            ], (
                "The demo model only simulates lighting/party scenarios, so it "
                "answers with a placeholder action."
            )
        # note: last_advice kept for readability of the rules above
        _ = last_advice
        return ActionPlan(actions=actions, explanation=why, model_name=self.name)


# ---------------------------------------------------------------------------
# A simulated PrivShield (implements PrivShield)
# ---------------------------------------------------------------------------

class DemoPrivShield:
    """Walks through the paper's PrivShield flow (section IV-C2, Fig. 7)
    without touching the network:

    1. rewrite the command (strip personal info / filler),
    2. generate N adversarial commands in unrelated scenarios,
    3. assign shuffled IDs, keep only the real ID locally,
    4. "send" the combined query to a canned cloud,
    5. recover the true response by ID and return it as advice.
    """

    ADVERSARIAL = (
        "water the plants in the greenhouse",
        "preheat the oven to one hundred eighty degrees",
        "close the garage door after sunset",
    )

    #: canned cloud answers by keyword (the "remote" LLM)
    RECOMMENDATIONS = {
        "party": (
            "[Cloud recommendation] For a party: set dynamic colorful lighting "
            "in the living room and hallway, start an upbeat playlist at "
            "moderate volume, cool the room to 22 degrees, send the robot "
            "vacuum to its dock, and unlock the front door for guests."
        ),
        "default": (
            "[Cloud recommendation] Consider every relevant device: layered "
            "lighting, climate comfort and media playback, with brightness "
            "and temperature chosen for the evening."
        ),
    }

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.calls = 0

    def consult_cloud(self, command: str, advice: Sequence[str] = ()) -> str:
        self.calls += 1
        rewritten = self._rewrite(command)

        # Combined query with shuffled IDs (real command fixed at ID 2 so the
        # demo is reproducible; production shuffles randomly).
        combined = [
            (1, self.ADVERSARIAL[0]),
            (2, rewritten),
            (3, self.ADVERSARIAL[1]),
            (4, self.ADVERSARIAL[2]),
        ]
        if self.verbose:
            print(f"  [PrivShield] 1) Rewrote command (personal info removed): '{rewritten}'")
            print("  [PrivShield] 2) Generated 3 adversarial commands; "
                  "combined query (IDs shuffled, real ID kept only locally):")
            for cid, text in combined:
                marker = "  <- your real command (the cloud cannot know this)" \
                    if cid == 2 else ""
                print(f"        ID {cid}: {text}{marker}")
            print("  [PrivShield] 3) Sending combined query to the cloud LLM "
                  "(simulated, no network)...")
            print("  [PrivShield] 4) Cloud returned plans for all 4 IDs; "
                  "recovering the plan for the real ID 2 ...")

        if "party" in command.lower():
            return self.RECOMMENDATIONS["party"]
        return self.RECOMMENDATIONS["default"]

    @staticmethod
    def _rewrite(command: str) -> str:
        for token in ("my ", "please", "!", "could you"):
            command = command.replace(token, "")
        return " ".join(command.split()).strip() or command


# ---------------------------------------------------------------------------
# A simulated smart-home controller (implements SmartHomeController)
# ---------------------------------------------------------------------------

class DemoSmartHomeController:
    """Prints each device call it "executes" and reports success."""

    def __init__(self):
        self.executed: List[ActionPlan] = []

    def execute_plan(self, plan: ActionPlan) -> Dict[str, Any]:
        for action in plan.actions:
            print(f"      [controller] {action.summary()}")
        self.executed.append(plan)
        return {
            "success": True,
            "controller": "demo-simulator",
            "executed_actions": len(plan.actions),
        }


# ---------------------------------------------------------------------------
# Shared pretty-printing
# ---------------------------------------------------------------------------

def format_plan(plan: ActionPlan, session: Optional[InteractionSession] = None) -> str:
    lines = [
        "=" * 64,
        f"  PROPOSED PLAN v{plan.revision}  (source: {plan.source}, "
        f"model: {plan.model_name or 'n/a'})",
    ]
    if session is not None:
        user = session.user_id if session.user_id else "guest"
        lines.append(f'  Command: "{session.command}"   User: {user}')
    lines.append("-" * 64)
    for i, action in enumerate(plan.actions, start=1):
        lines.append(f"   {i}. {action.summary()}")
    if plan.explanation:
        lines.append("-" * 64)
        lines.append(f"  Why: {plan.explanation}")
    lines.append("=" * 64)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# UserIO implementations
# ---------------------------------------------------------------------------

class ScriptedUserIO:
    """UserIO fed from a scripted list of steps -- powers the demo
    scenarios and doubles as the fake frontend in tests.

    Step format (list of dicts, consumed one per USER QUESTION):
      {"decision": "accept"}
      {"decision": "advice", "advice": "bedside lamp only"}   # combined
      {"decision": "advice"}  then {"advice": "..."}          # or separate
      {"decision": "reject", "permission": True}              # combined
      {"cancel": "reason"}   -> raises InteractionCancelledError

    A decision step may carry its follow-up (advice text / cloud
    permission) directly; otherwise the next step supplies it.
    """

    def __init__(self, steps: List[Dict[str, Any]]):
        self._steps = list(steps)
        self._i = 0
        self._pending: Optional[Dict[str, Any]] = None
        self.shown_plans: List[ActionPlan] = []
        self.notifications: List[str] = []

    # -- helpers ----------------------------------------------------------- #
    def _next(self) -> Dict[str, Any]:
        if self._i >= len(self._steps):
            raise InteractionCancelledError("scripted user has no more answers")
        step = self._steps[self._i]
        self._i += 1
        return step

    # -- UserIO protocol ----------------------------------------------------#
    def show_plan(self, plan: ActionPlan, session: InteractionSession) -> None:
        self.shown_plans.append(plan)
        print(format_plan(plan, session))

    def ask_decision(self, session: InteractionSession) -> UserDecision:
        step = self._next()
        if "cancel" in step:
            raise InteractionCancelledError(str(step["cancel"]))
        self._pending = step          # follow-up may ride on the same step
        return UserDecision.from_str(step["decision"])

    def ask_advice_text(self, session: InteractionSession) -> str:
        step, self._pending = self._pending, None
        if step is None or "advice" not in step:
            step = self._next()
        if "advice" not in step:
            raise InteractionCancelledError("scripted advice step has no text")
        return str(step["advice"])

    def ask_cloud_permission(self, session: InteractionSession) -> bool:
        step, self._pending = self._pending, None
        if step is None or "permission" not in step:
            step = self._next()
        if "permission" not in step:
            raise InteractionCancelledError("scripted reject step has no permission")
        return bool(step["permission"])

    def notify(self, message: str) -> None:
        self.notifications.append(message)
        print(f"  >> {message}")


class InteractiveUserIO:
    """UserIO over stdin: the human is the user. Ctrl+C cancels cleanly."""

    @staticmethod
    def _prompt(text: str) -> str:
        try:
            return input(text)
        except EOFError:
            raise InteractionCancelledError("stdin closed") from None
        except KeyboardInterrupt:
            print()
            raise InteractionCancelledError("interrupted (Ctrl+C)") from None

    def show_plan(self, plan: ActionPlan, session: InteractionSession) -> None:
        print(format_plan(plan, session))

    def ask_decision(self, session: InteractionSession) -> UserDecision:
        raw = self._prompt(
            "  Your decision? [1] accept  [2] advice  [3] reject  [4] cancel : "
        ).strip().lower()
        if raw in ("4", "c", "cancel", "q", "quit"):
            raise InteractionCancelledError("user chose cancel")
        try:
            return UserDecision.from_str(raw)
        except Exception:
            print("  >> please answer 1 (accept), 2 (advice), 3 (reject) or 4 (cancel)")
            return self.ask_decision(session)

    def ask_advice_text(self, session: InteractionSession) -> str:
        return self._prompt("  Your advice (natural language): ").strip()

    def ask_cloud_permission(self, session: InteractionSession) -> bool:
        raw = self._prompt(
            "  You rejected the plan. Authorise PRIVACY-PRESERVING cloud "
            "assistance via PrivShield? [y/N] : "
        ).strip().lower()
        return raw in ("y", "yes", "1", "true")

    def notify(self, message: str) -> None:
        print(f"  >> {message}")
