"""How plans and results are printed, and the interaction log. Shared by the chat and Module 5's UI."""
import json

from .preferences import GUEST
from .slm.prompts import PREFERENCE


def show_plan(home, r, verbose=True):
    if r.get("kind") == PREFERENCE:
        print(f"  {r['note']}")
        return
    if verbose:
        print(f"  user:                {r.get('user', GUEST)}   type: {r.get('kind', '?')}")
        print(f"  step 1 device types: {', '.join(r['step1_types']) or '(none)'}   [{r['step1_s']}s]")
        marks = {"named": "*", "history": "+"}
        named = [m["id"] + (marks.get(m["why"][0], "") if len(m["why"]) == 1 and m["why"][0] != "model" else "")
                 for m in r["matched"]]
        print(f"  step 2 matched:      {', '.join(named) or '(none)'}")
        if any(n.endswith(("*", "+")) for n in named):
            print("                       (* = named in the command, + = from this user's past choices)")
        if r.get("profile_used"):
            print("  profile used:        " + r["profile_used"].replace("\n", "\n                       "))
        if r.get("step3_raw") is not None:
            print(f"  step 3 raw answer:   {r['step3_raw'].strip()[:300]}   [{r['step3_s']}s]")
    for prob in r.get("problems", []):
        print(f"  step 4 rejected:     {prob}")
    if r["actions"]:
        print("  plan:")
        for i, a in enumerate(r["actions"], 1):
            print(f"    {i}. {home.describe_planned(a)}")
    else:
        print(f"  {r.get('note') or 'No action planned.'}")


def show_results(results):
    for res in results:
        print(f"    [{res['status']}] {res['detail']}")


def log_interaction(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
