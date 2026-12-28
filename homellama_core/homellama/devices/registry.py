"""Module 4: the home's devices (home.json) and step 2, matching device types to them.

Term paper: Section IV-B 6, step 2.
"""
import json
import re
import sys
from pathlib import Path


def norm(label):
    s = label.strip().strip("\"'`").strip().rstrip(".").strip()
    return re.sub(r"\s+", " ", s).lower()


class Home:
    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.domains = data["domains"]
        self.devices = {}
        for raw in data["devices"]:
            dev = dict(raw)
            dom = self.domains.get(dev["domain"])
            if dom is None:
                sys.exit(f"home.json: unknown domain {dev['domain']} for {dev['id']}")
            dev["actions"] = dev.get("actions") or list(dom.keys())
            bad = [a for a in dev["actions"] if a not in dom]
            if bad:
                sys.exit(f"home.json: {dev['id']} lists actions its domain lacks: {bad}")
            dev["categories"] = {norm(c) for c in dev.get("categories", [])}
            dev["aliases"] = [a.lower() for a in dev.get("aliases", [])]
            dev["confirm"] = set(dev.get("confirm", []))
            dev["guest_blocked"] = set(dev.get("guest_blocked", []))
            self.devices[dev["id"]] = dev

    def spec(self, dev_id, action):
        return self.domains[self.devices[dev_id]["domain"]][action]

    def describe_action_option(self, dev_id, action):
        sp = self.spec(dev_id, action)
        if sp.get("text"):
            return f"{action}(name)"
        if "choices" in sp:
            return f"{action}({'/'.join(sp['choices'])})"
        if "min" in sp:
            return f"{action}({sp['min']}-{sp['max']}{sp.get('unit', '')})"
        return action

    def describe_planned(self, act):
        dev = self.devices[act["device"]]
        words = act["action"].replace("_", " ")
        if "value" in act:
            sp = self.spec(act["device"], act["action"])
            if sp.get("text"):
                words += f" \"{act['value']}\""
            elif "min" in sp:
                words += f" to {act['value']}{sp.get('unit', '')}"
            else:
                words += f" to {act['value']}"
        flag = "   (needs your confirmation)" if act.get("confirm") else ""
        return f"{dev['name']} -> {words}{flag}"


def match_devices(home, step1_types, command, extra_text=""):
    """Devices whose type step 1 named, or that the command (or the user's correction) names."""
    cmd = (command + " " + (extra_text or "")).lower()
    matched = []
    for dev in home.devices.values():
        why = []
        if step1_types & dev["categories"]:
            why.append("model")
        if any(re.search(r"(?<![a-z])" + re.escape(a) + r"(?![a-z])", cmd) for a in dev["aliases"]):
            why.append("named")
        if why:
            matched.append({"id": dev["id"], "why": why})
    return matched
