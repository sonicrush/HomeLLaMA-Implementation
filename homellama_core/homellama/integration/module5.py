"""Our planner and device controller, in the shape Module 5 (the interaction manager) expects.

Module 5's contract (interaction_manager/interfaces.py):
  generate_plan(command, advice, user_id) -> ActionPlan with at least one action
  execute_plan(plan) -> {"success": True, ...}

Plans cross the boundary as PlanAction(device, action, params); our "value" travels as
params["value"]. The controller checks every action again before it runs, so a plan that
was changed on the way can never do more than the planner allowed.
"""
import re

from ..devices.checks import enforce_guest, validate
from ..preferences import GUEST

MODEL_NAME = "llama3-8b-4bit + homellama lora"
_BAD_ID_CHARS = re.compile(r"[^A-Za-z0-9_-]")


def safe_user_id(user_id):
    """Module 1 user ids as profile names: None stays None (the guest); other characters
    become "_" ("Mohamed M" -> "Mohamed_M"), at most 64."""
    if user_id is None or not str(user_id).strip():
        return None
    return _BAD_ID_CHARS.sub("_", str(user_id).strip())[:64]


def to_plan_actions(actions):
    from interaction_manager import PlanAction
    return [PlanAction(device=a["device"], action=a["action"],
                       params={"value": a["value"]} if "value" in a else {}) for a in actions]


def from_plan_actions(plan_actions):
    """PlanAction list (or the dicts saved in a record) -> our action dicts."""
    out = []
    for pa in plan_actions:
        d = pa if isinstance(pa, dict) else pa.to_dict()
        act = {"device": d["device"], "action": d["action"]}
        params = d.get("params") or {}
        if "value" in params:
            act["value"] = params["value"]
        out.append(act)
    return out


class NoPlan(Exception):
    """The planner found nothing to do (unknown device, guest rule, ...). Module 5 treats any
    exception from generate_plan as a failed generation and executes nothing."""

    def __init__(self, result):
        self.result = result
        details = "; ".join(result.get("problems", []))
        super().__init__((result.get("note") or "No action planned.") + (f" ({details})" if details else ""))


class PlanBridge:
    """Module 3 for Module 5: command + advice + who is speaking -> ActionPlan."""

    def __init__(self, app):
        self.app = app
        self.results = {}       # plan_id -> the planner's full result (steps, user, problems)
        self.last = None        # the latest result, also when it produced no plan
        self.shown = {}         # (command, user) -> the actions of the plan on show

    def generate_plan(self, command, advice=(), user_id=None):
        from interaction_manager import ActionPlan
        corrections = [a for a in advice if a and a.strip()]
        key = (command.strip().lower(), safe_user_id(user_id))
        # Module 5 keeps the plan on show when a revision fails, so the latest plan made for this
        # command is the one the user is correcting.
        previous = self.shown.get(key) if corrections else None
        r = self.app.plan(command, advice=corrections or None, user=safe_user_id(user_id), previous=previous)
        self.last = r
        if not r["actions"]:
            raise NoPlan(r)
        self.shown[key] = r["actions"]
        plan = ActionPlan(actions=to_plan_actions(r["actions"]),
                          explanation="; ".join(self.app.home.describe_planned(a) for a in r["actions"]),
                          model_name=MODEL_NAME)
        self.results[plan.plan_id] = r
        return plan


class ControllerBridge:
    """Module 4 for Module 5: runs an approved plan, after checking it again.

    ask(question) -> answer is used for the extra "type yes" on unlocking and the garage.
    """

    def __init__(self, app, planner_bridge, ask=None, show=None):
        self.app, self.planner_bridge, self.show = app, planner_bridge, show
        self.ask = ask or (lambda question: input(question))

    def execute_plan(self, plan):
        r = self.planner_bridge.results.get(plan.plan_id)
        user = r["user"] if r else GUEST          # a plan we didn't make gets the strictest rules
        allowed = {m["id"] for m in r["matched"]} if r else None
        actions, problems = validate(self.app.home, allowed, from_plan_actions(plan.actions))
        actions, blocked = enforce_guest(self.app.home, actions, user == GUEST)
        problems += blocked
        if problems or len(actions) != len(plan.actions):
            return {"success": False, "problems": problems, "results": []}
        results = self.app.execute(actions, allow_confirm=True, ask=self.ask)
        if self.show is not None:
            self.show(results)
        return {"success": not any(res["status"] == "error" for res in results),
                "controller": "dry run" if self.app.ha is None else "home assistant",
                "user": user, "results": results}


def learn_from_record(app, record):
    """Module 7 learns from Module 5's record of an accepted plan (paper section IV-D).
    Returns the saved example, or None when there is nothing to learn."""
    if record is None or not record.is_success:
        return None
    actions = from_plan_actions(record.plan.get("actions", []))
    if not actions or any(a["action"] == "get_state" for a in actions):
        return None
    advice = [e["text"] for e in record.advice_history if e.get("source") in ("user", "cloud")]
    return app.prefs.learn(safe_user_id(record.user_id), record.command, actions, advice)
