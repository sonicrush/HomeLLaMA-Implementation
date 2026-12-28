"""What Tailscale says about this Mac: its public address and whether Funnel shares the phone page.
Both ask the Tailscale app's command-line tool and return None when it isn't installed or running."""
import json
import subprocess

TAILSCALE = ("tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale")


def _run(*args, timeout=8):
    for exe in TAILSCALE:
        try:
            out = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if out.returncode == 0:
            return out.stdout
    return None


def funnel_address():
    """This Mac's https://<name>.<tailnet>.ts.net address, or None."""
    text = _run("status", "--json")
    if text is None:
        return None
    try:
        name = (json.loads(text).get("Self") or {}).get("DNSName", "").rstrip(".")
    except (ValueError, AttributeError):
        return None
    return f"https://{name}" if name else None


def funnel_on(port):
    """True when Funnel shares http://127.0.0.1:<port> with the internet, False when it doesn't,
    None when Tailscale can't be asked."""
    text = _run("funnel", "status", "--json") or _run("serve", "status", "--json")
    if text is None:
        return None
    try:
        conf = json.loads(text) if text.strip() else {}
    except ValueError:
        return None
    if not isinstance(conf, dict):
        return None
    web, allow = conf.get("Web") or {}, conf.get("AllowFunnel") or {}
    for host, on in allow.items():
        handlers = ((web.get(host) or {}).get("Handlers") or {}).values()
        if on and any(str(h.get("Proxy", "")).rstrip("/").endswith(f":{port}") for h in handlers if isinstance(h, dict)):
            return True
    return False
