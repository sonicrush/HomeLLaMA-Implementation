"""One turn of the conversation, with every module in its place.

  "remember that ..."   Module 7 saves the preference straight away
  a question            answered straight away (it changes nothing, so nothing to approve)
  an instruction        Module 5 runs the interaction: our planner proposes (Module 3),
                        you accept / correct / reject, our controller executes (Module 4),
                        Module 5 records it, and Module 7 learns from that record; if the plan
                        had to use a generic default (no favourite playlist yet), a registered
                        user is asked once whether to save a personal setting instead

Who is speaking comes from Module 1 (voice) or, when typing, from /user.

The terminal chat calls handle(), which lets Module 5 run its own loop. A page (homellama.ui)
drives the same steps itself: quick() for preferences and questions, Module 5's
start_interaction / submit_decision for instructions, then finish().
"""
import logging
from datetime import datetime

from ..config import DUPLICATE_WINDOW_SECONDS
from ..display import log_interaction, show_plan, show_results
from ..preferences import answer_offer, offer_for
from ..slm.prompts import PREFERENCE, QUESTION, command_kind
from .module5 import ControllerBridge, PlanBridge, learn_from_record, safe_user_id
from .terminal import TerminalUI

RECORDS_PATH = "interaction_data/interaction_records.jsonl"   # Module 5's default


class LinkedAssistant:
    def __init__(self, app, manager, bridge, ui, log_path=None, print_fn=None, controller=None):
        self.app, self.manager, self.bridge, self.ui = app, manager, bridge, ui
        self.log_path, self.controller = log_path, controller
        self.display = True          # print plans and results in the terminal (off for the page)
        self.print = print_fn or (lambda *a: print(*a))

    @classmethod
    def build(cls, app, log_path=None, verbose=True, auto_accept=False, records_path=RECORDS_PATH,
              input_fn=None, print_fn=None, manager_config=None, terminal=True, privshield=None):
        """terminal=False: no terminal UI; the caller drives Module 5 step by step (the page)."""
        try:
            from interaction_manager import InteractionManager
        except ImportError as e:
            raise SystemExit(f"Module 5 (interaction_manager) isn't installed in this environment: {e}\n"
                             "Install it, or run with --simple for the built-in chat.")
        # Module 5 also logs what it tells the user; the terminal UI already shows it, so keep the
        # log quiet unless the app configures logging itself.
        logging.getLogger("interaction_manager").addHandler(logging.NullHandler())
        bridge = PlanBridge(app)
        privshield = privshield if privshield is not None else getattr(app, "privshield", None)
        ui = TerminalUI(app.home, bridge, verbose=verbose, auto_accept=auto_accept,
                        input_fn=input_fn, print_fn=print_fn, shield=privshield)
        controller = ControllerBridge(app, bridge, ask=input_fn, show=show_results if terminal else None)
        config = {"records_path": records_path, "duplicate_window_seconds": DUPLICATE_WINDOW_SECONDS,
                  **(manager_config or {})}
        manager = InteractionManager(config=config, model=bridge, controller=controller,
                                     priv_shield=privshield, user_io=ui if terminal else None)
        linked = cls(app, manager, bridge, ui, log_path, print_fn, controller)
        linked.display = terminal
        return linked

    def handle(self, command, user_id=None):
        """Handle one command from one person (user_id None = guest). Returns a short summary."""
        user = safe_user_id(user_id)
        kind = command_kind(command)
        if kind in (PREFERENCE, QUESTION):
            return self.quick(command, user)
        self.bridge.last = None
        session = self.manager.run_interaction(command, user)
        return self.finish(command, session)

    def quick(self, command, user_id=None):
        """A preference or a question: no approval needed, so no Module 5 session."""
        user = safe_user_id(user_id)
        kind = command_kind(command)
        r = self.app.plan(command, user=user)
        if self.display:
            show_plan(self.app.home, r, verbose=self.ui.verbose)
        results = []
        if kind == QUESTION and r["actions"]:
            results = self.app.execute(r["actions"], allow_confirm=False)
            if self.display:
                show_results(results)
        decision = "preference saved" if kind == PREFERENCE else ("answered" if results else "nothing to run")
        summary = {"kind": kind, "decision": decision, "actions": r["actions"], "results": results,
                   "advice": [], "user": r["user"], "matched": [m["id"] for m in r["matched"]],
                   "step1_types": r["step1_types"], "problems": r.get("problems", []),
                   "note": r.get("note", ""), "preference_saved": r.get("preference_saved")}
        return self._log(command, summary)

    def finish(self, command, session, ask_offers=True):
        """After a Module 5 session ends: learn from its record (Module 7), the one-time offer
        (asked here, or with ask_offers=False returned as summary["offer_pending"]), and the log."""
        user = session.user_id
        kind = command_kind(command)
        record = session.record
        results = (record.execution_result or {}).get("results", []) if record else []
        r = self.bridge.last or {}
        ok = bool(record and record.is_success)
        offer = offer_for(self.app.prefs, self.app.home, r.get("user"), r.get("actions", [])) if ok else None
        # A plan that only used a generic default (no favourite playlist yet) is not a personal
        # choice, so it isn't learned: otherwise "repeat your past choice" would override the
        # favourite saved a moment later.
        learned = learn_from_record(self.app, record) if offer is None else None
        if learned and self.display:
            self.print(f"  (saved to {r.get('user', user or 'guest')}'s profile)")
        offered = pending = None
        if offer is not None and ask_offers:
            offered = self._offer(r.get("user"), offer)
        elif offer is not None:
            pending = {"name": offer["name"], "question": offer["question"]}
        state = session.state.value
        decision = {"completed": "accepted", "cancelled": "cancelled"}.get(state, state)
        if state == "failed" and session.current_plan is None:
            decision = "nothing to run"
        summary = {"kind": kind, "decision": decision, "results": results,
                   "actions": r.get("actions", []) if session.current_plan else [],
                   "advice": [e.text for e in session.advice_history if e.source == "user"],
                   "user": r.get("user", user), "matched": [m["id"] for m in r.get("matched", [])],
                   "step1_types": r.get("step1_types", []), "problems": r.get("problems", []),
                   "session_id": session.session_id, "record_id": record.record_id if record else None,
                   "learned": bool(learned), "offer": offered, "offer_pending": pending,
                   "note": r.get("note", "")}
        return self._log(command, summary)

    def _offer(self, user, offer):
        """Ask once to save a personal setting the plan had to do without (Module 7 offers)."""
        answer = self.ui.ask_offer(offer["question"])
        if answer is None:
            return {"name": offer["name"], "answer": "not asked"}
        reply = answer_offer(self.app.prefs, user, offer, answer)
        self.print(f"  {reply}" if reply else "  OK, I won't ask again.")
        return {"name": offer["name"], "answer": answer or "skipped"}

    def _log(self, command, summary):
        if self.log_path is not None:
            log_interaction(self.log_path, {"time": datetime.now().isoformat(timespec="seconds"),
                                            "command": command, **summary,
                                            "executed": self.app.ha is not None})
        return summary
