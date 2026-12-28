"""Module 3: reading the model's answers (step 1 device sets, step 3 JSON actions)."""
import json
import re

from ..devices.registry import norm

BRACES = re.compile(r"\{([^{}]*)\}")


def parse_set(text):
    m = BRACES.search(text or "")
    if m is None:
        return None
    return {x for x in (norm(p) for p in m.group(1).split(",")) if x}


def parse_actions(text):
    """Return (list, None) or (None, reason)."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    start, end = t.find("["), t.rfind("]")
    candidate = t[start:end + 1] if (start != -1 and end > start) else None
    if candidate is None:
        s, e = t.find("{"), t.rfind("}")
        if s == -1 or e <= s:
            return None, "no JSON in the answer"
        candidate = t[s:e + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as err:
        return None, f"invalid JSON ({err.msg})"
    if isinstance(data, dict):
        data = data.get("actions", [data] if "device" in data else None)
    if not isinstance(data, list):
        return None, "answer is not a list of actions"
    return data, None


def same_types(a, b):
    return parse_set(a) == parse_set(b)


def same_actions(a, b):
    pa, pb = parse_actions(a)[0], parse_actions(b)[0]
    return pa is not None and pa == pb
