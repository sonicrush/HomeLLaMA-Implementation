"""
HomeLLaMA assistant prototype: a command in, device actions out, per user.

Run inside the training folder with the .venv active.

  python -m homellama                                              chat as the guest, dry run
  python -m homellama --user user_1                                chat as user_1
  python -m homellama --voice                                      speak: Module 1 says who you are
  python -m homellama --execute --voice                            ... and control Home Assistant
  python -m homellama --command "Turn off the kitchen lights"      one command, dry run
  python -m homellama --test commands --name dry_v8                score the 44 test commands
  python -m homellama --test users --name users_v5                 score the multi-user tests
  python -m homellama --test corrections --name corr_v1            score corrections to a plan
  python -m homellama --check-ha                                   compare home.json with Home Assistant
  python -m homellama --home esp --check-ha                        the same for the ESP32 LED demo devices
  python -m homellama --ui                                         the app page in your browser
  python -m homellama --ui --execute                               ... controlling Home Assistant
  python -m homellama --ui --remote --execute --home esp           ... plus the phone page for your team (REMOTE.md)

The chat runs every instruction through Module 5 (the interaction manager): it shows the
plan, and you accept it, type a correction, reject it, or cancel. Accepted plans are run,
recorded by Module 5 (interaction_data/), and learned into that user's profile (profiles/).
Questions are answered straight away, and "remember that ..." saves a preference.
--simple uses the built-in chat instead, without Module 5.

With --voice, press Enter on an empty line and speak; Module 1 transcribes the command and
recognises the speaker (an unknown voice is the guest). Typed commands still work too.

Chat commands: /user NAME (who is typing), /guest, /profile, /users, /forget N, /reset, /help.
Every interaction is also logged to logs/interactions.jsonl.

Home Assistant settings: HA_URL (default http://localhost:8123) and the token,
read from HA_TOKEN or from the file ~/.homellama/ha_token. The token is never printed.
"""

import argparse
import os
from datetime import datetime

from .app import HomeLLaMA
from .config import (PHONE_PORT, CLOUD_PROVIDER, DECOYS, DECOYS_LIVE, DEFAULT_ADAPTER, DEFAULT_HOME, DEFAULT_MODEL, HOME_SHORTCUTS, HA_URL, LOG_FILE, PROFILES_DIR, RESULTS_DIR,
                     TOKEN_FILE, VOICE_THRESHOLD)
from .devices import Home, check_ha, connect
from .display import log_interaction, show_plan, show_results
from .evaluation import load_cases, run_tests
from .preferences import GUEST, answer_offer, offer_for
from .privshield import CHOICES as CLOUD_CHOICES
from .slm.prompts import INSTRUCTION, PREFERENCE, QUESTION


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m homellama", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--command", help="run one command and stop")
    ap.add_argument("--test", help="score test cases: commands, users, corrections, or a test file")
    ap.add_argument("--name", default="run", help="name for test result files")
    ap.add_argument("--limit", type=int, help="only the first N test commands")
    ap.add_argument("--execute", action="store_true", help="send actions to Home Assistant")
    ap.add_argument("--yes", action="store_true", help="skip the run-it question (sensitive actions still ask)")
    ap.add_argument("--check-ha", action="store_true", help="compare home.json with Home Assistant and stop")
    ap.add_argument("--home", default=str(DEFAULT_HOME),
                    help="the device list: a file, or 'esp' for the ESP32 LED demo (default: the demo home)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--data-dir", default=None,
                    help="read the step 1 prompt from this folder's train.jsonl (default: the copy in the package)")
    ap.add_argument("--step3-adapter", choices=["on", "off"], default="off",
                    help="use the fine-tuned adapter for step 3 too (default off)")
    ap.add_argument("--no-cache", action="store_true", help="don't reuse prompt caches (slower)")
    ap.add_argument("--ha-url", default=os.environ.get("HA_URL", HA_URL))
    ap.add_argument("--token-file", default=TOKEN_FILE)
    ap.add_argument("--quiet", action="store_true", help="hide the step-by-step details")
    ap.add_argument("--user", default=None, help="who is typing; leave out for the guest")
    ap.add_argument("--profiles", default=str(PROFILES_DIR), help="folder of user profiles")
    ap.add_argument("--simple", action="store_true", help="use the built-in chat instead of Module 5")
    ap.add_argument("--voice", action="store_true", help="speak commands (Module 1 recognises who is speaking)")
    ap.add_argument("--seconds", type=float, default=5, help="recording length for --voice (default 5)")
    ap.add_argument("--voice-models", default=None, help="Module 1's models folder (default: next to its package)")
    ap.add_argument("--voice-data", default=None, help="Module 1's voiceprint folder (default: next to its package)")
    ap.add_argument("--cloud", default=CLOUD_PROVIDER, choices=CLOUD_CHOICES,
                    help="PrivShield's cloud model after you reject a plan (default auto: Z.ai if its key "
                         "file exists, then Gemini, else off)")
    ap.add_argument("--cloud-model", default=None, help="another model name at that provider")
    ap.add_argument("--decoys", type=int, default=DECOYS, help=f"made-up commands hiding yours (default {DECOYS})")
    ap.add_argument("--live-decoys", type=int, default=DECOYS_LIVE,
                    help=f"how many of them the local model writes fresh; the rest come from a file "
                         f"(default {DECOYS_LIVE}; 0 is fastest)")
    ap.add_argument("--ui", action="store_true", help="open the app page instead of the terminal chat")
    ap.add_argument("--port", type=int, default=8765, help="port for --ui (default 8765)")
    ap.add_argument("--no-voice", action="store_true", help="with --ui: don't load Module 1")
    ap.add_argument("--no-browser", action="store_true", help="with --ui: don't open the browser")
    ap.add_argument("--remote", action="store_true",
                    help="also start the phone page for testing from other phones (REMOTE.md); implies --ui")
    ap.add_argument("--phone-port", type=int, default=PHONE_PORT, help=f"port for --remote (default {PHONE_PORT})")
    ap.add_argument("--voice-threshold", type=float, default=VOICE_THRESHOLD,
                    help=f"how alike a voice must be to be recognised (default {VOICE_THRESHOLD}; see config.py)")
    return ap


def ask_cloud(shield, command, advice):
    """The built-in chat's cloud step: typing "cloud" is the go-ahead, so PrivShield sends the
    disguised query at once. Returns the cloud's advice, or None if nothing came back."""
    from .privshield import CloudError
    if shield is None or not shield.available:
        print(f"  {shield.status() if shield else 'Cloud help is off.'} So this stays on your computer.")
        return None
    try:
        advice_text = shield.consult_cloud(command, advice)
    except CloudError as e:
        print(f"  The cloud couldn't help: {e}. The plan stays as it was.")
        return None
    print(f"  Cloud suggestion ({shield.last['seconds']}s): {shield.last['suggestion']}")
    return advice_text


def simple_turn(assistant, command, user, args, ha):
    """The built-in chat (--simple): plan, then run it, correct it, or cancel it."""
    home = assistant.home
    r = assistant.plan(command, user=user)
    show_plan(home, r, verbose=not args.quiet)
    decision, results, advice_given = "nothing to run", [], []
    if r["kind"] == PREFERENCE:
        decision = "preference saved"
    elif r["kind"] == QUESTION and r["actions"]:
        results = assistant.execute(r["actions"], allow_confirm=False)
        show_results(results)
        decision = "answered"
    while r["kind"] == INSTRUCTION and r["actions"]:
        answer = "y" if args.yes else input("  Run it? [y] yes / [n] no / [cloud] ask the cloud / "
                                            "or type a correction: ").strip()
        if answer.lower() in ("y", "yes", ""):
            results = assistant.execute(r["actions"], allow_confirm=True, ask=input)
            show_results(results)
            decision = "accepted"
            offer = offer_for(assistant.prefs, home, r["user"], r["actions"])
            if offer is None and assistant.learn(r, advice_given):     # generic-default plans aren't learned
                print(f"  (saved to {r['user']}'s profile)")
            if offer is not None and not args.yes:
                reply = answer_offer(assistant.prefs, r["user"], offer, input(f"  {offer['question']}"))
                print(f"  {reply}" if reply else "  OK, I won't ask again.")
            break
        if answer.lower() in ("n", "no"):
            decision = "rejected"
            print("  Cancelled.")
            break
        if answer.lower() in ("cloud", "ask the cloud", "r", "reject"):
            answer = ask_cloud(assistant.privshield, command, advice_given)
            if not answer:
                continue
        advice_given.append(answer)
        new = assistant.plan(command, advice=list(advice_given), user=user, previous=r["actions"])
        if new.get("unchanged"):
            print("  That leaves the plan the same. Try saying the change another way.")
        r = new if new["actions"] else r
        if not new["actions"]:
            print("  That correction gave no plan, so the previous one stands.")
        show_plan(home, r, verbose=not args.quiet)
    log_interaction(LOG_FILE, {
        "time": datetime.now().isoformat(timespec="seconds"), "user": r["user"], "command": command,
        "kind": r["kind"], "advice": advice_given, "step1_types": r["step1_types"],
        "matched": [m["id"] for m in r["matched"]], "actions": r["actions"],
        "problems": r.get("problems", []), "decision": decision,
        "results": results, "executed": ha is not None})


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.home = str(HOME_SHORTCUTS.get(args.home, args.home))

    ha = None
    if args.check_ha:
        check_ha(Home(args.home), connect(args.ha_url, args.token_file))
        return
    if args.execute:
        ha = connect(args.ha_url, args.token_file)
        print(f"Connected to Home Assistant at {args.ha_url}")
    else:
        print("Dry run: nothing will be controlled (add --execute to control Home Assistant).")

    if args.ui or args.remote:
        from .ui.server import run_ui
        run_ui(args, ha)
        return

    print(f"Loading {args.model} with adapter {args.adapter} ...")
    assistant = HomeLLaMA.load(args.model, args.adapter, args.home, ha, args.profiles,
                               args.step3_adapter, not args.no_cache, args.data_dir)
    print(f"  LoRA layers found: {len(assistant.lm.lora)}   step 3 adapter: {args.step3_adapter}")
    print(f"  PrivShield (Module 6): {assistant.setup_privshield(args.cloud, args.cloud_model, args.decoys, live_decoys=args.live_decoys).status()}")
    prefs, step1, step3 = assistant.prefs, assistant.step1, assistant.step3
    print("Warming up (reads the fixed prompts once) ...")
    secs = assistant.warm_up()
    print(f"  ready in {secs}s   step 1 cache: {step1.cache_state}   step 3 cache: {step3.cache_state}")

    if args.test:
        cases = load_cases(args.test, args.limit)
        run_tests(assistant, cases, args.name, RESULTS_DIR, args.execute)
        return

    state = {"user": prefs.resolve(args.user)}

    if args.simple:
        def handle(command, user):
            simple_turn(assistant, command, user, args, ha)
    else:
        from .integration.assistant import LinkedAssistant
        linked = LinkedAssistant.build(assistant, LOG_FILE, verbose=not args.quiet, auto_accept=args.yes)
        print("Module 5 (interaction manager) connected: plans wait for your decision, accepted ones are recorded.")

        def handle(command, user):
            linked.handle(command, None if user == GUEST else user)

    voice = None
    if args.voice:
        from .integration.voice import VoiceInput, tidy
        print("Loading Module 1 (speech recognition and speaker ID) ...")
        voice = VoiceInput.create(args.voice_models, args.voice_data, args.seconds, args.voice_threshold)
        enrolled = voice.enrolled_users()
        print("  enrolled voices: " + (", ".join(enrolled) if enrolled else
              "none yet (enroll with Module 1: python demos/mic_demo.py --enroll NAME); everyone is the guest")
              + f"   (recognised from a match of {voice.threshold:.2f})")

    def slash(command):
        """Chat commands that manage who is typing and their profile."""
        parts = command.split()
        name = parts[0].lower()
        if name == "/user" and len(parts) == 2:
            try:
                state["user"] = prefs.resolve(parts[1])
            except ValueError as e:
                print(f"  {e}")
                return
            print(f"  Now typing: {state['user']}")
        elif name == "/guest":
            state["user"] = GUEST
            print("  Now typing: guest")
        elif name == "/profile":
            print(prefs.describe(state["user"]))
        elif name == "/users":
            print("  profiles: " + (", ".join(prefs.list_users()) or "(none yet)"))
        elif name == "/forget" and len(parts) == 2 and parts[1].isdigit():
            removed = prefs.remove_preference(state["user"], int(parts[1]))
            print(f"  Removed: {removed}" if removed else "  No preference with that number (see /profile)")
        elif name == "/reset":
            if input(f"  Delete everything saved for {state['user']}? Type yes: ").strip().lower() == "yes":
                prefs.reset(state["user"])
                print("  Profile deleted.")
        else:
            print("  /user NAME   switch who is typing (spoken commands use the recognised voice)\n"
                  "  /guest       type as an unrecognised person\n"
                  "  /profile     show what is saved for the current user\n"
                  "  /users       list profiles\n"
                  "  /forget N    delete preference number N\n"
                  "  /reset       delete the current user's profile")

    def speak():
        print(f"  ● listening for {args.seconds:g}s: say your command now ...")
        try:
            heard = voice.listen()
        except Exception as e:      # Module 1's typed audio errors: no speech, too noisy, no microphone
            print(f"  could not process the audio: {e}")
            return
        if heard.is_known_speaker:
            who = f"{heard.user_id} (match {heard.speaker_confidence:.2f})"
        else:
            who = f"guest (voice not recognised: best match {heard.speaker_confidence:.2f}, needs {voice.threshold:.2f})"
        text = tidy(heard.transcript)
        print(f'  heard: "{text}"   speaker: {who}')
        if text:
            handle(text, heard.user_id if heard.is_known_speaker else GUEST)
        else:
            print("  (no words recognised)")

    if args.command:
        handle(args.command, state["user"])
        return

    print("\nType a command" + (", or press Enter on an empty line and speak" if voice else "")
          + ". /help for user commands, 'quit' to stop.")
    while True:
        try:
            prompt = f"\nYou ({state['user']}{', Enter to speak' if voice else ''}): "
            command = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if command.lower() in ("quit", "exit", "q"):
            break
        if command.startswith("/"):
            slash(command)
        elif command:
            handle(command, state["user"])
        elif voice is not None:
            speak()


if __name__ == "__main__":
    main()
