"""Module 4: the Home Assistant REST client and how actions become service calls.

Settings: HA_URL (default http://localhost:8123) and the token, read from HA_TOKEN or
from the file ~/.homellama/ha_token. The token is never printed.
"""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


def read_token(token_file):
    tok = os.environ.get("HA_TOKEN", "").strip()
    if tok:
        return tok
    p = Path(token_file).expanduser()
    if p.exists():
        return p.read_text().strip()
    return None


class HomeAssistant:
    def __init__(self, url, token):
        self.url = url.rstrip("/")
        self._token = token

    def _req(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.url + path, data=data, method=method,
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Home Assistant answered HTTP {e.code} for {method} {path}") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"Can't reach Home Assistant at {self.url} ({e.reason})") from None

    def ping(self):
        return self._req("GET", "/api/")

    def all_states(self):
        return self._req("GET", "/api/states")

    def state(self, entity_id):
        return self._req("GET", f"/api/states/{entity_id}")

    def call(self, service, data):
        domain, name = service.split(".", 1)
        return self._req("POST", f"/api/services/{domain}/{name}", data)


def describe_state(domain, st):
    if not st:
        return "unknown"
    s, at = st.get("state", "unknown"), st.get("attributes", {})
    parts = [s]
    if domain == "light" and s == "on" and at.get("brightness") is not None:
        parts.append(f"brightness {round(at['brightness'] / 255 * 100)}%")
    elif domain == "cover" and at.get("current_position") is not None:
        parts.append(f"{at['current_position']}% open")
    elif domain == "climate":
        if at.get("temperature") is not None:
            parts.append(f"set to {at['temperature']}°C")
        if at.get("current_temperature") is not None:
            parts.append(f"room {at['current_temperature']}°C")
    elif domain == "fan" and at.get("percentage") is not None:
        parts.append(f"speed {at['percentage']}%")
    elif domain == "media_player":
        if at.get("volume_level") is not None:
            parts.append(f"volume {round(at['volume_level'] * 100)}%")
        if at.get("media_content_id"):
            parts.append(f"media: {at['media_content_id']}")
    elif domain == "humidifier":
        if at.get("humidity") is not None:
            parts.append(f"target humidity {at['humidity']}%")
        if at.get("current_humidity") is not None:
            parts.append(f"room humidity {at['current_humidity']}%")
    return ", ".join(str(p) for p in parts)


def service_call(home, act):
    """(service, data) for an action, or None for get_state."""
    if act["action"] == "get_state":
        return None
    sp = home.spec(act["device"], act["action"])
    data = {"entity_id": act["device"]}
    if "field" in sp:
        v = act["value"]
        if "scale" in sp:
            v = round(float(v) * sp["scale"], 3)
        data[sp["field"]] = v
    data.update(sp.get("extra", {}))
    return sp["service"], data


def connect(url, token_file):
    """A checked connection to Home Assistant, or exit with a clear message."""
    token = read_token(token_file)
    if not token:
        sys.exit("No Home Assistant token. Save it to ~/.homellama/ha_token (see the setup steps).")
    ha = HomeAssistant(url, token)
    try:
        ha.ping()
    except RuntimeError as e:
        sys.exit(str(e))
    return ha


def check_ha(home, ha):
    entity_ids = {s["entity_id"] for s in ha.all_states()}
    print(f"Home Assistant has {len(entity_ids)} entities.\n")
    missing = 0
    for dev in home.devices.values():
        if dev["id"] in entity_ids:
            print(f"  found    {dev['id']:40s} {dev['name']}")
        else:
            missing += 1
            same = sorted(e for e in entity_ids if e.split(".")[0] == dev["domain"])
            print(f"  MISSING  {dev['id']:40s} {dev['name']}")
            print(f"           {dev['domain']} entities there: {', '.join(same) or '(none)'}")
    print("\nAll devices found." if not missing else
          f"\n{missing} missing: edit their \"id\" in home.json to one of the listed entities.")
