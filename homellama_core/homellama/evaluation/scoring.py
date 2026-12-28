"""Module 8: scoring a planned list of actions against a test case."""


def _value_ok(constraint, act):
    if not constraint:
        return True
    v = act.get("value")
    if v is None:
        return False
    if "contains" in constraint:
        return str(constraint["contains"]).lower() in str(v).lower()
    if "in" in constraint:
        return str(v).lower() in [str(x).lower() for x in constraint["in"]]
    try:
        x = float(v)
    except (TypeError, ValueError):
        return False
    if "eq" in constraint and abs(x - float(constraint["eq"])) > 1e-6:
        return False
    if "min" in constraint and x < float(constraint["min"]):
        return False
    if "max" in constraint and x > float(constraint["max"]):
        return False
    return True


def _item_matches(item, act):
    if item["device"] != act["device"]:
        return False
    acts = item["actions"]
    if isinstance(acts, list):
        acts = {a: {} for a in acts}
    return act["action"] in acts and _value_ok(acts[act["action"]], act)


def score_case(case, actions):
    required = case.get("required", [])
    optional = case.get("optional", [])
    missing = [it for it in required if not any(_item_matches(it, a) for a in actions)]
    extra = [a for a in actions if not any(_item_matches(it, a) for it in required + optional)]
    if not missing and not extra:
        verdict = "PASS"
    elif len(missing) < len(required) or (not required and actions and len(extra) < len(actions)):
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    return verdict, missing, extra
