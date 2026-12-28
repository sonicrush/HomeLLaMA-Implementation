"""The phone page: teammates test HomeLLaMA from their phones through one secret link.

python -m homellama --ui --remote --execute --home esp   starts it (port 8766) beside the Mac page
python -m homellama.remote link                          shows the link to send
See REMOTE.md for sharing it with Tailscale Funnel.
"""
from .access import AccessKey, Limiter
from .hub import SETUP_SENTENCES, RemoteHub, led_level
from .server import PhoneServer

__all__ = ["AccessKey", "Limiter", "PhoneServer", "RemoteHub", "SETUP_SENTENCES", "led_level"]
