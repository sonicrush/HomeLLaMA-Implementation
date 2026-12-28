"""Module 5's UserIO in the terminal: shows each plan and asks accept / advice / reject.

The answer works like the old chat: [y] or Enter runs it, typing anything else is a
correction (Module 5's ADVICE), "cloud" asks a cloud model through PrivShield straight away,
[n] rejects it (Module 5 then asks whether PrivShield may ask the cloud, showing the disguised
query first), [c] cancels and nothing runs.
"""
from ..display import show_plan

ACCEPT_WORDS = ("y", "yes", "", "ok", "1", "accept")
REJECT_WORDS = ("n", "no", "reject", "3")
CANCEL_WORDS = ("c", "cancel", "q", "quit", "stop", "4")
CLOUD_WORDS = ("cloud", "use the cloud", "ask the cloud")
_MODEL_FAILED = "HomeLLaMAModel.generate_plan failed: "


class TerminalUI:
    def __init__(self, home, planner_bridge, verbose=True, auto_accept=False, shield=None,
                 input_fn=None, print_fn=None):
        self.home, self.bridge, self.shield = home, planner_bridge, shield
        self.verbose, self.auto_accept = verbose, auto_accept
        self.input = input_fn or (lambda prompt="": input(prompt))
        self.print = print_fn or (lambda *a: print(*a))
        self._pending_advice = None
        self._cloud_now = False
        self._last_note = ""

    def _ask(self, prompt):
        from interaction_manager import InteractionCancelledError
        try:
            return self.input(prompt).strip()
        except EOFError:
            raise InteractionCancelledError("input closed") from None
        except KeyboardInterrupt:
            self.print()
            raise InteractionCancelledError("interrupted (Ctrl+C)") from None

    # --- UserIO -----------------------------------------------------------------------
    def show_plan(self, plan, session):
        r = self.bridge.results.get(plan.plan_id)
        if r is not None:
            show_plan(self.home, r, verbose=self.verbose)
        else:
            for i, a in enumerate(plan.actions, 1):
                self.print(f"    {i}. {a.summary()}")
        if plan.revision and session.cloud_consulted and self.shield is not None and self.shield.last:
            self.print(f"  (revision {plan.revision}, using the cloud's suggestion: {self.shield.last['suggestion']})")
        elif plan.revision:
            self.print(f"  (revision {plan.revision}, from your corrections)")

    def ask_decision(self, session):
        from interaction_manager import InteractionCancelledError, UserDecision
        if self.auto_accept:
            return UserDecision.ACCEPT
        answer = self._ask("  Run it? [y] yes / [n] no / [c] cancel / [cloud] / or type a correction: ")
        low = answer.lower()
        if low in CLOUD_WORDS:
            self._cloud_now = True               # saying so is the go-ahead: no second question
            return UserDecision.REJECT
        if low in ACCEPT_WORDS:
            return UserDecision.ACCEPT
        if low in REJECT_WORDS:
            return UserDecision.REJECT
        if low in CANCEL_WORDS:
            raise InteractionCancelledError("you chose cancel")
        self._pending_advice = answer
        return UserDecision.ADVICE

    def ask_advice_text(self, session):
        text, self._pending_advice = self._pending_advice, None
        return text or self._ask("  Your correction: ")

    def ask_cloud_permission(self, session):
        now, self._cloud_now = self._cloud_now, False
        if now and self.shield is not None and self.shield.available:
            return True
        if self.shield is None or not self.shield.available:
            status = self.shield.status() if self.shield is not None else "Cloud help is off."
            self.print(f"  {status} So this stays on your computer.")
            return False
        from ..privshield import CloudError
        try:
            d = self.shield.prepare(session.command, session.advice_texts())
        except CloudError as e:
            self.print(f"  PrivShield stopped: {e}")
            return False
        self.print(f"  PrivShield would send this to {self.shield.cloud.label} (yours is hidden among "
                   f"{len(d.decoys)} made-up commands; no profile or home setup goes with it):")
        for cid, text in d.lines:
            self.print(f"    [{cid}] {text}" + ("   <- yours (only this computer knows)" if cid == d.real_id else ""))
        return self._ask("  Send it? [y/N]: ").lower() in ("y", "yes")

    def ask_offer(self, question):
        """Module 7's one-time offer to save a personal setting. None means it wasn't asked
        (with --yes), so nothing is saved and it may be asked another time."""
        if self.auto_accept:
            return None
        try:
            return self.input(f"  {question}").strip()
        except (EOFError, KeyboardInterrupt):
            return None

    def notify(self, message):
        if message.startswith("Plan generation failed:") and self.bridge.last is not None and not self.bridge.last["actions"]:
            show_plan(self.home, self.bridge.last, verbose=self.verbose)   # the planner's own explanation
            return
        if message.startswith("Interaction cancelled:") and self._last_note.startswith("Interaction cancelled ("):
            return                                    # Module 5 says it twice; once is enough
        self._last_note = message
        self.print(f"  >> {message.replace(_MODEL_FAILED, '')}")
