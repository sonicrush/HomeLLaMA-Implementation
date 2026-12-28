"""Module 8: the test runner (python -m homellama --test commands / --test users)."""
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from ..config import CASES_DIR
from ..preferences import PreferenceStore
from ..slm.prompts import prompt_fingerprint
from .scoring import score_case

BUILT_IN = {"commands": "test_commands.json", "users": "test_users.json", "corrections": "test_corrections.json"}


def load_cases(name_or_path, limit=None):
    """A test file by path, or a built-in one by name: "commands" (44 cases), "users" (18) or
    "corrections" (10: a command, then a correction to its plan, as in a conversation)."""
    path = Path(name_or_path)
    if not path.exists() and str(name_or_path) in BUILT_IN:
        path = CASES_DIR / BUILT_IN[str(name_or_path)]
    cases = json.loads(path.read_text(encoding="utf-8"))
    if limit:
        if isinstance(cases, dict):
            cases["cases"] = cases["cases"][:limit]
        else:
            cases = cases[:limit]
    return cases


def prompt_fingerprints(assistant):
    out = {}
    for name in ("step1", "step3"):
        fixed = getattr(getattr(assistant, name, None), "fixed", None)
        out[name] = prompt_fingerprint(fixed) if fixed else None
    return out


TEST_USER = "tester"   # cases without a "user" run as this registered user, with an empty profile


def run_tests(assistant, cases, name, out_dir, execute, store_factory=None):
    """Score a test file. It is either a list of cases, or a dict with "cases" plus
    "preferences" ({user: [texts]}) to set up first. Cases may carry "user",
    "advice" (a correction given with the command), "correction" (planned first without it, then
    corrected, as in a conversation; the corrected plan is scored) and "accept": true (learn the plan).
    Multi-user tests use their own fresh profiles folder, so your real profiles are untouched."""
    out_dir.mkdir(parents=True, exist_ok=True)
    setup = {}
    if isinstance(cases, dict):
        setup, cases = cases.get("preferences", {}), cases["cases"]
    test_profiles = out_dir / f"profiles_{name}"
    if test_profiles.exists():
        shutil.rmtree(test_profiles)
    assistant.prefs = (store_factory or PreferenceStore)(test_profiles)
    for user, texts in setup.items():
        for t in texts:
            assistant.prefs.add_preference(user, t)
    if setup:
        print(f"Test profiles in {test_profiles}: " + ", ".join(f"{u} ({len(t)} preferences)" for u, t in setup.items()))
    rows, by_type = [], defaultdict(Counter)
    for i, case in enumerate(cases, 1):
        advice, first = case.get("advice"), None
        r = assistant.plan(case["command"], advice=advice, user=case.get("user", TEST_USER))
        if case.get("correction") and r["actions"]:
            first = r["actions"]
            r = assistant.plan(case["command"], advice=[case["correction"]], user=case.get("user", TEST_USER),
                               previous=first)
            r["first_actions"] = first
            advice = case["correction"]
        verdict, missing, extra = score_case(case, r["actions"])
        r["test_id"], r["type"], r["verdict"] = case["id"], case["type"], verdict
        r["missing"] = [m["device"] for m in missing]
        r["extra"] = [f"{a['device']} {a['action']}" + (f" {a['value']}" if "value" in a else "") for a in extra]
        if case.get("accept"):
            assistant.learn(r, [advice] if advice else [])
        if execute and r["actions"]:
            r["results"] = assistant.execute(r["actions"], allow_confirm=False)
        rows.append(r)
        by_type[case["type"]][verdict] += 1
        plan_txt = "; ".join(assistant.home.describe_planned({**a, "confirm": False}) for a in r["actions"]) or "(no action)"
        who = f" ({r['user']})" if "user" in case else ""
        print(f"{i:3d}. {verdict:7s} [{case['type']}]{who} {case['command']}" + (f"  + correction: {advice}" if advice else ""))
        if first is not None:
            print("       first plan: " + "; ".join(assistant.home.describe_planned({**a, "confirm": False}) for a in first)
                  + ("   (the correction left it unchanged)" if r.get("unchanged") else ""))
        print(f"       plan: {plan_txt}   [{r['total_s']}s]")
        if r["missing"]:
            print(f"       missing: {', '.join(r['missing'])}")
        if r["extra"]:
            print(f"       not expected: {', '.join(r['extra'])}")
        for prob in r.get("problems", []):
            print(f"       rejected: {prob}")
        if case.get("accept"):
            print("       (accepted: saved to this user's profile)")

    total = Counter(r["verdict"] for r in rows)
    n = len(rows)
    print(f"\n=== {name}: {total['PASS']}/{n} pass, {total['PARTIAL']} partial, {total['FAIL']} fail ===")
    for t, c in by_type.items():
        k = sum(c.values())
        print(f"  {t:12s} {c['PASS']}/{k} pass, {c['PARTIAL']} partial, {c['FAIL']} fail")
    def median(key):
        v = sorted(r[key] for r in rows if r.get(key))
        return round(v[len(v) // 2], 2) if v else None
    times = [r["total_s"] for r in rows]
    speed = {"median_total_s": median("total_s"), "median_step1_s": median("step1_s"),
             "median_step3_s": median("step3_s"), "slowest_s": max(times),
             "step1_cache": getattr(assistant.step1, "cache_state", None),
             "step3_cache": getattr(assistant.step3, "cache_state", None)}
    print(f"  time per command: {speed['median_total_s']}s median (step 1 {speed['median_step1_s']}s, "
          f"step 3 {speed['median_step3_s']}s), {speed['slowest_s']:.1f}s slowest")
    print(f"  step 1 cache: {speed['step1_cache']}")
    print(f"  step 3 cache: {speed['step3_cache']}")
    with open(out_dir / f"assistant_{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"name": name, "n": n, "verdicts": dict(total),
               "by_type": {t: dict(c) for t, c in by_type.items()},
               "speed": speed, "prompts": prompt_fingerprints(assistant),
               "date": datetime.now().isoformat(timespec="seconds")}
    (out_dir / f"assistant_{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved results/assistant_{name}.jsonl and _summary.json")
