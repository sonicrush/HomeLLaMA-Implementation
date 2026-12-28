"""python -m homellama.remote link        show the link to send to your team
python -m homellama.remote link --local   the same link for this Mac's own browser (http://127.0.0.1)
python -m homellama.remote new-link    make a new secret: the old link stops working, and phones that
                                       used it need the new one
python -m homellama.remote allow-voice NAME
                                       for the next 10 minutes, NAME (already set up on the Mac) may record
                                       phone samples of their own voice in the phone page's setup

The link holds the secret, so send it only to the people who should test (not in a public group or
a screenshot). The address part comes from Tailscale (REMOTE.md).
"""
import argparse

from ..config import PHONE_PORT, PHONE_VOICE_ALLOW_FILE
from .access import AccessKey
from .hub import allow_phone_voice
from .tailscale import funnel_address


def allow_voice(ap, args):
    if not args.name:
        ap.error("allow-voice needs the person's name, as the Mac page shows it")
    allow_phone_voice(args.name, args.minutes, PHONE_VOICE_ALLOW_FILE)
    print(f"For the next {args.minutes:g} minutes, {args.name} can add phone samples of their voice: on the phone, "
          f"tap New person and type {args.name}. It works once.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m homellama.remote", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["link", "new-link", "allow-voice"])
    ap.add_argument("name", nargs="?", help="with allow-voice: the person's name")
    ap.add_argument("--minutes", type=float, default=10, help="with allow-voice: how long (default 10)")
    ap.add_argument("--local", action="store_true", help="the link for this Mac's own browser")
    ap.add_argument("--port", type=int, default=PHONE_PORT, help=f"the phone page's port (default {PHONE_PORT})")
    args = ap.parse_args(argv)
    if args.what == "allow-voice":
        return allow_voice(ap, args)
    key = AccessKey()
    if args.what == "new-link":
        key.new()
        print("Made a new secret. The old link no longer works; phones that used it need this one.")
    secret = key.secret
    if args.local:
        print(f"\nOn this Mac, open:\n\n  http://127.0.0.1:{args.port}/?k={secret}\n")
        return
    address = funnel_address()
    if address is None:
        print("\nTailscale isn't running or set up on this Mac yet, so there's no public address (see REMOTE.md).")
        print(f"On this Mac you can already open:\n\n  http://127.0.0.1:{args.port}/?k={secret}\n")
        return
    print(f"\nSend this link to your team (only to them: it holds the secret):\n\n  {address}/?k={secret}\n")
    print("It works while HomeLLaMA runs with --remote and Funnel is on (tailscale funnel status).")


if __name__ == "__main__":
    main()
