"""Build PrivShield's decoy pool once: training-set commands rewritten by the local model, exactly as
a user's command is rewritten before it goes to the cloud, so the decoys read like the real command.

    cd ~/Projects/HomeLLaMA/training
    python -m homellama.privshield.build_decoys            # about 15 minutes for 1,000

The pool is saved to DECOY_POOL (~/.homellama/decoys_rewritten.txt) and used from then on by the app
and the evaluation. Only training commands are used, never the test split.
"""
import argparse
import json
from pathlib import Path

from ..config import DEFAULT_ADAPTER, DEFAULT_HOME, DEFAULT_MODEL
from .disguise import build_matched_pool


def training_commands(data_dir="data"):
    rows = (Path(data_dir) / "train.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(l)["messages"][1]["content"] for l in rows if l.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER)
    ap.add_argument("--home", default=DEFAULT_HOME)
    args = ap.parse_args(argv)
    from ..app import HomeLLaMA
    commands = training_commands(args.data_dir)
    print(f"Loading the model to rewrite {args.size} of {len(commands)} training commands ...")
    app = HomeLLaMA.load(args.model, args.adapter, args.home)
    path, n = build_matched_pool(app.disguise_stages[0], commands, args.size)
    print(f"Saved {n} decoys to {path}. PrivShield uses them from now on.")


if __name__ == "__main__":
    main()
