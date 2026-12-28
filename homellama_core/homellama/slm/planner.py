"""Module 3: the planner. One command in, checked device actions out, for one user.

Term paper: Section IV-B 6 (the four-step inference); see CODE_GUIDE.md.

  step 1  the fine-tuned adapter names the relevant device types   {smart light, smart tv}
  step 2  code matches them to the devices in home.json             (Module 4)
  step 3  the same LLaMA (adapter off) writes JSON actions,         [{"device": ..., "action": ...}]
          using the speaker's preferences and past choices          (Module 7)
  step 4  code checks every action; guests can't unlock doors or open the garage (Module 4)
"""
import time

from ..devices.checks import enforce_guest, validate
from ..devices.registry import match_devices
from ..preferences import GUEST, GUEST_CANT_SAVE, PreferenceStore, canonical, preference_text
from .parsing import parse_actions, parse_set
from .shortcuts import esp_off
from .prompts import (INSTRUCTION, PREFERENCE, QUESTION, RETRY_NOTE, SAME_PLAN_NOTE, command_kind,
                      step3_user_message)


def enforce_kind(actions, kind):
    """A question never changes a device; an instruction never only checks one."""
    kept, problems = [], []
    for a in actions:
        if kind == QUESTION and a["action"] != "get_state":
            problems.append(f"dropped {a['device']} {a['action']}: the command is a question")
        elif kind == INSTRUCTION and a["action"] == "get_state":
            problems.append(f"dropped {a['device']} get_state: the command is an instruction")
        else:
            kept.append(a)
    return kept, problems


def same_plan(a, b):
    """True when two plans do the same thing (order and confirm flags aside)."""
    key = lambda acts: sorted((x["device"], x["action"], str(x.get("value", ""))) for x in acts)
    return key(a) == key(b)


WARMUP_COMMAND = "Turn off the kitchen lights"


class Planner:
    def __init__(self, home, step1, step3, devices, prefs=None):
        self.home, self.step1, self.step3, self.devices = home, step1, step3, devices
        self.prefs = prefs if prefs is not None else PreferenceStore()

    def warm_up(self):
        """Read the fixed prompts once and run the cache check, so the first real command is fast."""
        t = time.perf_counter()
        self.plan(WARMUP_COMMAND, user=GUEST)
        return round(time.perf_counter() - t, 1)

    def plan(self, command, advice=None, user=None, previous=None):
        """Plan one command for one user (None = guest). Saves 'remember ...' statements.

        advice: the user's correction(s), a string or a list (oldest first).
        previous: the plan being corrected. With it, the model is shown that plan and told the
        correction wins; without it, the correction is added as one line (the older way)."""
        corrections = [advice] if isinstance(advice, str) else [c for c in (advice or []) if c and c.strip()]
        advice = "; ".join(corrections) or None
        correcting = previous is not None and bool(corrections)
        uid = self.prefs.resolve(user)
        kind = command_kind(command)
        r = {"command": command, "advice": advice, "kind": kind, "user": uid}
        if correcting:
            r["previous"] = [{k: a[k] for k in ("device", "action", "value") if k in a} for a in previous]
        t0 = time.perf_counter()

        if kind == PREFERENCE:
            text = self.prefs.add_preference(uid, canonical(preference_text(command)))
            r.update(step1_raw=None, step1_types=[], step1_s=0.0, matched=[], step3_raw=None,
                     step3_s=0.0, actions=[], problems=[], preference_saved=text,
                     note=f"Saved to {uid}'s preferences: {text}" if text else GUEST_CANT_SAVE)
            r["total_s"] = round(time.perf_counter() - t0, 2)
            return r

        shortcut = esp_off(self.home, command) if kind == INSTRUCTION and not correcting else None
        if shortcut:                     # a fixed command: code writes the plan, step 4 still checks it
            ids = [a["device"] for a in shortcut]
            r.update(step1_raw=None, step1_types=[], step1_s=0.0, step3_raw=None, step3_s=0.0,
                     matched=[{"id": i, "why": ["shortcut"]} for i in ids], shortcut="esp_off", profile_used="")
            r["actions"], r["problems"] = self._check(shortcut, None, ids, kind, uid)
            r["note"] = "" if r["actions"] else "No action planned."
            r["total_s"] = round(time.perf_counter() - t0, 2)
            return r

        r["step1_raw"] = self.step1(command)
        types = parse_set(r["step1_raw"]) or set()
        r["step1_types"] = sorted(types)
        r["step1_s"] = round(time.perf_counter() - t0, 2)

        matched = match_devices(self.home, types, command, advice)
        known = {m["id"] for m in matched}
        for ex in self.prefs.similar_examples(uid, command):
            for a in ex["actions"]:
                if a["device"] in self.home.devices and a["device"] not in known:
                    matched.append({"id": a["device"], "why": ["history"]})
                    known.add(a["device"])
        for a in (previous or []) if correcting else []:       # the plan being corrected
            if a["device"] in self.home.devices and a["device"] not in known:
                matched.append({"id": a["device"], "why": ["previous plan"]})
                known.add(a["device"])
        r["matched"] = matched
        if not matched:
            r.update(step3_raw=None, actions=[], problems=[], step3_s=0.0,
                     note="No device in this home fits that command.")
            r["total_s"] = round(time.perf_counter() - t0, 2)
            return r

        ids = [m["id"] for m in matched]
        # past choices for this command are what is being corrected, so a re-plan shows only preferences
        profile = self.prefs.prompt_section(uid, command, examples=not correcting)
        r["profile_used"] = profile
        t1 = time.perf_counter()
        user_msg = step3_user_message(self.home, command, matched, self.devices.current_states(ids),
                                      advice, kind, profile, previous if correcting else None, corrections)
        r["step3_raw"] = self.step3(user_msg)
        parsed, err = parse_actions(r["step3_raw"])
        if parsed is None:
            r["step3_first_raw"] = r["step3_raw"]
            r["step3_raw"] = self.step3(user_msg + "\n" + RETRY_NOTE)
            parsed, err = parse_actions(r["step3_raw"])
        checked = self._check(parsed, err, ids, kind, uid)
        if correcting and checked[0] and same_plan(checked[0], previous):
            # the model ignored the correction: ask once more, pointing at it
            r["step3_ignored_raw"] = r["step3_raw"]
            r["step3_raw"] = self.step3(user_msg + "\n" + SAME_PLAN_NOTE.format(correction=corrections[-1]))
            again = self._check(*parse_actions(r["step3_raw"]), ids, kind, uid)
            if again[0]:
                checked = again
            r["unchanged"] = same_plan(checked[0], previous)
        r["step3_s"] = round(time.perf_counter() - t1, 2)
        r["actions"], r["problems"] = checked
        r["note"] = "" if r["actions"] else "No action planned."
        r["total_s"] = round(time.perf_counter() - t0, 2)
        return r

    def _check(self, parsed, err, ids, kind, uid):
        """Step 4: (actions, problems) from a parsed step 3 answer."""
        if parsed is None:
            return [], [f"step 3 answer unusable: {err}"]
        actions, problems = validate(self.home, set(ids), parsed)
        actions, more = enforce_kind(actions, kind)
        actions, blocked = enforce_guest(self.home, actions, uid == GUEST)
        return actions, problems + more + blocked

    def learn(self, r, advice=()):
        """Remember an accepted plan for this user (Module 7)."""
        if r.get("kind") == INSTRUCTION and r.get("actions") and not r.get("shortcut"):
            return self.prefs.learn(r["user"], r["command"], r["actions"], advice)
        return None
