#!/usr/bin/env python3
"""CLI demonstration of the complete HomeLLaMA interaction cycle
(Module 5, paper section IV-C, Fig. 6).

Runs the InteractionManager against simulated collaborators (a rule-based
SLM, a simulated PrivShield and a simulated device controller -- see
``demos/demo_modules.py``), so the full multi-party flow works offline.

Scenarios (each one complete cycle):

    accept           user approves the first plan -> executed + recorded
    advice           user refines with natural language -> revised -> accepted
    reject-cloud-yes user rejects, authorises cloud -> PrivShield -> revised -> accepted
    reject-cloud-no  user rejects, declines cloud -> stays local -> advised -> accepted
    cancel           user aborts -> nothing executed, nothing recorded
    duplicate        same plan accepted twice -> blocked by the fingerprint
                     guard, then re-executed with force=True
    all              plays every scenario above in one run

Usage::

    python demos/cli_demo.py                     # interactive (you decide)
    python demos/cli_demo.py --scenario all      # every scripted scenario
    python demos/cli_demo.py --scenario advice   # one scenario
    python demos/cli_demo.py --records           # show saved records
    python demos/cli_demo.py --records-dir DIR   # where records are stored
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Make the package importable no matter where the demo is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interaction_manager import (  # noqa: E402
    DuplicatePlanExecutionError,
    InteractionManager,
    InteractionManagerConfig,
    InteractionRecordStore,
    UserDecision,
)
from demos.demo_modules import (  # noqa: E402
    DemoHomeLLaMAModel,
    DemoPrivShield,
    DemoSmartHomeController,
    InteractiveUserIO,
    ScriptedUserIO,
)

# --- the scripted scenarios -------------------------------------------------

SCENARIOS = {
    "accept": {
        "title": "ACCEPT -- user approves the first proposed plan",
        "command": "brighten the bedroom for reading",
        "user_id": "alice",
        "steps": [{"decision": "accept"}],
    },
    "advice": {
        "title": "ADVICE -- user refines the plan, then accepts the revision",
        "command": "brighten the bedroom",
        "user_id": "alice",
        "steps": [
            {"decision": "advice", "advice": "bedside lamp only, please"},
            {"decision": "accept"},
        ],
    },
    "reject-cloud-yes": {
        "title": "REJECT + cloud allowed -- PrivShield recovers advice, "
                 "SLM regenerates locally, user accepts",
        "command": "let the party begin",
        "user_id": "alice",
        "steps": [
            {"decision": "reject", "permission": True},
            {"decision": "accept"},
        ],
    },
    "reject-cloud-no": {
        "title": "REJECT + cloud denied -- assistant stays local, user "
                 "advises instead, then accepts",
        "command": "let the party begin",
        "user_id": "alice",
        "steps": [
            {"decision": "reject", "permission": False},
            {"decision": "advice", "advice": "at least make the lights colorful"},
            {"decision": "accept"},
        ],
    },
    "cancel": {
        "title": "CANCEL -- user aborts: nothing executed, nothing recorded",
        "command": "brighten the bedroom",
        "user_id": None,  # guest (ties into Module 1's unknown speaker)
        "steps": [{"cancel": "user walked away"}],
    },
}


def make_manager(config: InteractionManagerConfig, user_io) -> InteractionManager:
    return InteractionManager(
        config=config,
        model=DemoHomeLLaMAModel(),
        controller=DemoSmartHomeController(),
        priv_shield=DemoPrivShield(),
        user_io=user_io,
    )


def banner(text: str) -> None:
    print("\n" + "#" * 70)
    print(f"# {text}")
    print("#" * 70)


def summarize(session) -> None:
    rec = session.record
    print(f"\n  FINAL STATE : {session.state.value}")
    if session.cancellation_reason:
        print(f"  CANCEL REASON: {session.cancellation_reason}")
    if rec is not None:
        print(f"  RECORD      : {rec.record_id} (status={rec.status}, "
              f"user={rec.user_id or 'guest'}, revisions={rec.revision_count}, "
              f"cloud_consulted={rec.cloud_consulted}, "
              f"fingerprint={rec.plan_fingerprint[:12]}...)")
    else:
        print("  RECORD      : none (cancelled interactions are never recorded)")


def run_scenario(name: str, config: InteractionManagerConfig) -> None:
    spec = SCENARIOS[name]
    banner(f"Scenario: {name} -- {spec['title']}")
    print(f'  Command: "{spec["command"]}"   User: {spec["user_id"] or "guest"}\n')
    io = ScriptedUserIO(spec["steps"])
    mgr = make_manager(config, io)
    session = mgr.run_interaction(spec["command"], user_id=spec["user_id"])
    summarize(session)


def run_duplicate_scenario(config: InteractionManagerConfig) -> None:
    """Uses the step-by-step API (not the autonomous loop) to demonstrate
    the duplicate-execution guard and its force=True escape hatch."""
    banner("Scenario: duplicate -- the same accepted plan cannot run twice "
           "(fingerprint guard)")
    io = ScriptedUserIO([])  # driven API below; user_io unused
    mgr = make_manager(config, io)

    # NOTE: "let the party begin" -> the basic party plan was proposed but
    # never EXECUTED in earlier scenarios (they executed revised plans),
    # so this is a clean first execution.
    print('  Command: "let the party begin"   User: alice   (1st time)\n')
    s1 = mgr.start_interaction("let the party begin", user_id="alice")
    io.show_plan(s1.current_plan, s1)
    mgr.submit_decision(UserDecision.ACCEPT)
    summarize(s1)

    print("\n  --- the same command is issued again within the guard window ---\n")
    s2 = mgr.start_interaction("let the party begin", user_id="alice")
    io.show_plan(s2.current_plan, s2)
    try:
        mgr.submit_decision(UserDecision.ACCEPT)
    except DuplicatePlanExecutionError as e:
        print(f"  >> BLOCKED by the duplicate guard: {e}")
    print("\n  --- user insists (force=True) -> deliberate re-execution ---\n")
    mgr.submit_decision(UserDecision.ACCEPT, force=True)
    summarize(s2)
    print("\n  (Layer 1 of the guard: a single session is COMPLETED-terminal and")
    print("   can never execute twice; Layer 2: identical fingerprints within")
    print(f"   the {config.duplicate_window_seconds:.0f}s window need force=True.)")


def run_interactive(config: InteractionManagerConfig) -> None:
    banner("Interactive mode -- you are the user (Ctrl+C cancels cleanly)")
    samples = ["brighten the bedroom", "let the party begin"]
    print("  Sample commands:")
    for i, s in enumerate(samples, start=1):
        print(f"    {i}. {s}")
    print("    3. type your own command")
    try:
        choice = input("  Choose [1/2/3]: ").strip()
    except EOFError:
        choice = "1"  # non-interactive stdin: fall back to a scripted answer
    if choice == "1":
        command = samples[0]
    elif choice == "2":
        command = samples[1]
    else:
        try:
            command = input("  Your command: ").strip() or "make the evening cosy"
        except EOFError:
            command = "make the evening cosy"
    mgr = make_manager(config, InteractiveUserIO())
    session = mgr.run_interaction(command, user_id="alice")
    summarize(session)


def print_records(config: InteractionManagerConfig) -> None:
    store = InteractionRecordStore(config.records_path)
    records = store.load_all()
    print(f"\nAccepted-interaction records in {store.path}: "
          f"{len(records)} record(s)\n")
    for r in records:
        print(f"  [{r.created_at}] {r.status:16s} user={r.user_id or 'guest'} "
              f"rev={r.revision_count} cloud={'Y' if r.cloud_consulted else 'N'} "
              f"fp={r.plan_fingerprint[:10]}.. cmd='{r.command}' "
              f"({len(r.plan.get('actions', []))} actions)")
    if not records:
        print("  (none yet -- run a scenario first)")
    print("\n  These records are the input for User Preference Learning (Module 7):")
    print("  each carries user_id + original command + final approved plan.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--scenario",
        choices=[*SCENARIOS, "duplicate", "all"],
        help="which scripted scenario to play (default: interactive)",
    )
    parser.add_argument(
        "--records-dir", default="interaction_data",
        help="directory for interaction records (default: ./interaction_data)",
    )
    parser.add_argument(
        "--records", action="store_true",
        help="print the saved interaction records and exit",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="also log every state-machine transition",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="  [%(name)s] %(message)s",
    )

    config = InteractionManagerConfig(
        records_path=str(Path(args.records_dir) / "interaction_records.jsonl")
    )

    if args.records:
        print_records(config)
        return 0

    if args.scenario in (None, "interactive"):
        run_interactive(config)
    elif args.scenario == "all":
        for name in SCENARIOS:
            run_scenario(name, config)
        run_duplicate_scenario(config)
    elif args.scenario == "duplicate":
        run_duplicate_scenario(config)
    else:
        run_scenario(args.scenario, config)

    print_records(config)
    print("\nTry:  python demos/cli_demo.py --scenario all   # every path in one run")
    print("      python demos/cli_demo.py                  # you decide live")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
