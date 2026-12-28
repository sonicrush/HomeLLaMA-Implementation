#!/usr/bin/env python3
"""Simple microphone demo for HomeLLaMA Module 1 (speech + user identification).

Run from the project root (the folder containing ``voice_recognition/``)::

    python demos/mic_demo.py                          # recognise one command
    python demos/mic_demo.py --seconds 6              # longer recording window
    python demos/mic_demo.py --loop                   # continuous mode (Ctrl+C stops)
    python demos/mic_demo.py --enroll alice           # register your voice (2 passes)
    python demos/mic_demo.py --enroll alice --utterances 3 --seconds 6
    python demos/mic_demo.py --identify-only          # who spoke? (no transcription)
    python demos/mic_demo.py --list-users             # show enrolled users
    python demos/mic_demo.py --delete alice           # remove a user
    python demos/mic_demo.py --reset-db               # wipe all voiceprints
    python demos/mic_demo.py --no-stt                  # speaker ID only

Privacy: this demo records from the microphone, keeps samples in memory,
prints the UserSession and discards the audio. Only 192-float voice
embeddings are persisted (``--data-dir``), never the recordings.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Allow running straight from the repo without `pip install -e .`:
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from voice_recognition import (               # noqa: E402
    SpeakerMatch,
    VoiceRecognition,
    VoiceRecognitionConfig,
    VoiceRecognitionError,
)
from voice_recognition.audio_utils import record_microphone  # noqa: E402

LOG = logging.getLogger("mic_demo")


def build_config(args: argparse.Namespace) -> VoiceRecognitionConfig:
    """Wire the CLI options into the module configuration."""
    models_root = Path(
        os.environ.get("HOMELLAMA_MODELS_DIR", args.models_dir)
    ).resolve()
    data_dir = Path(args.data_dir).resolve()

    cfg = VoiceRecognitionConfig()
    cfg.stt.model_dir = str(models_root / "asr")
    cfg.speaker_id.model_dir = str(models_root / "spkrec-ecapa-voxceleb")
    cfg.speaker_id.db_path = str(data_dir / "speaker_db.json")
    if args.threshold is not None:
        cfg.speaker_id.threshold = args.threshold
    return cfg


def prompt_and_record(seconds: int, sample_rate: int = 16000) -> "object":
    """Small UX helper: countdown, record, return samples."""
    input(f"  Press ENTER to start a {seconds}s recording, then SPEAK.")
    print(f"  ● recording {seconds}s ...")
    samples = record_microphone(seconds, sample_rate)
    print("  ● done.")
    return samples


def print_session(session) -> None:
    print("\n" + str(session))


def print_match(match: SpeakerMatch) -> None:
    print(f"\n  speaker: {match.label}  (cosine={match.score:.3f}, "
          f"threshold={match.threshold:.3f}, enrolled={match.num_enrolled_users})")
    for user, score in sorted(match.scores.items(), key=lambda kv: -kv[1]):
        print(f"    - {user:<12} {score:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--enroll", metavar="USER_ID",
                        help="register this user's voice (default 2 passes)")
    parser.add_argument("--utterances", type=int, default=2,
                        help="number of recordings used for --enroll (default 2)")
    parser.add_argument("--seconds", type=int, default=4,
                        help="recording length per pass in seconds (default 4)")
    parser.add_argument("--loop", action="store_true",
                        help="keep recognising until Ctrl+C")
    parser.add_argument("--identify-only", action="store_true",
                        help="only identify the speaker, do not transcribe")
    parser.add_argument("--no-stt", action="store_true",
                        help="disable the ASR model entirely")
    parser.add_argument("--list-users", action="store_true")
    parser.add_argument("--delete", metavar="USER_ID",
                        help="delete a user's voiceprints")
    parser.add_argument("--reset-db", action="store_true",
                        help="delete ALL stored voiceprints")
    parser.add_argument("--threshold", type=float, default=None,
                        help="cosine similarity threshold (default: config 0.55)")
    parser.add_argument("--models-dir", default=str(PROJECT_ROOT / "models"),
                        help="root folder of the downloaded models")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "voice_data"),
                        help="folder for the speaker embedding database")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(name)s %(levelname)s: %(message)s",
    )

    cfg = build_config(args)
    use_stt = None if (args.no_stt or args.identify_only) else "auto"

    # DB-only commands do not need to load the ASR model at all.
    db_only = args.list_users or args.delete or args.reset_db
    vr = VoiceRecognition(cfg, stt=(None if db_only else use_stt))

    try:
        if args.list_users:
            users = vr.list_users()
            print("Enrolled users:" if users else "No users enrolled yet.")
            for u in users:
                print(f"  - {u}")
            return 0

        if args.reset_db:
            n = vr.remove_all_users()
            print(f"Removed {n} user(s).")
            return 0

        if args.delete:
            ok = vr.remove_user(args.delete)
            print(f"Deleted {args.delete!r}." if ok else f"No user named {args.delete!r}.")
            return 0

        if args.enroll:
            for i in range(args.utterances):
                print(f"\n[Enrollment {i + 1}/{args.utterances}] for user "
                      f"'{args.enroll}'")
                samples = prompt_and_record(args.seconds)
                try:
                    info = vr.register_user(args.enroll, samples)
                    print(f"  stored voiceprint #{info['num_embeddings']} "
                          f"({info['speech_seconds']}s speech detected)")
                except VoiceRecognitionError as e:
                    print(f"  enrollment pass failed: {e}")
            print("\nDone. Now try: python demos/mic_demo.py --identify-only")
            return 0

        # default action: recognise (optionally in a loop)
        while True:
            print("\n[Recognize] say a smart-home command, e.g. "
                  "'turn on the bedroom lights'")
            samples = prompt_and_record(args.seconds)
            try:
                if args.identify_only:
                    print_match(vr.identify_only(samples))
                else:
                    print_session(vr.recognize(samples))
            except VoiceRecognitionError as e:
                print(f"  could not process audio: {e}")
            if not args.loop:
                break
    except KeyboardInterrupt:
        print("\nbye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
