"""Module 6: the cloud models PrivShield can ask, and a simulated one for offline demos.

Z.ai and Gemini both speak the OpenAI chat-completions format, so one small client covers
both (no extra packages: it uses urllib). The API key is read from its file at the moment
of the call, sent only to that provider's own host over HTTPS, never printed, and never
sent after a redirect.
"""
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from ..config import CLOUD_KEY_DIR

PROVIDERS = {
    "zai": {"label": "Z.ai GLM-4.7-Flash", "spoken": "GLM", "base_url": "https://api.z.ai/api/paas/v4",
            "model": "glm-4.7-flash", "key_file": "zai_key", "key_page": "https://z.ai/manage-apikey/apikey-list",
            "pace": 1.2,         # seconds between requests in long runs (the free tier allows about 1 a second)
            # answer straight away instead of "thinking" first: faster, and the task is simple
            "extra": {"thinking": {"type": "disabled"}}},
    "gemini": {"label": "Google Gemini API", "spoken": "Gemini",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "model": "gemini-flash-latest", "key_file": "gemini_key",
               "key_page": "https://aistudio.google.com/apikey", "extra": {"reasoning_effort": "low"},
               "pace": 6.5},     # the free tier allows about 10 requests a minute
}
CHOICES = ("auto", "zai", "gemini", "simulated", "off")


class CloudError(RuntimeError):
    """The cloud couldn't be asked or gave no usable answer. The message is safe to show.

    kind says whether waiting can help: "rate" (too many requests: slow down), "busy" (the
    service is overloaded), "network" (no connection), "stop" (a daily or plan limit, or a
    blocked account: waiting a few minutes won't help), or "other" (wrong key, bad answer...).
    retry_after is the provider's suggested wait in seconds, when it gives one."""

    def __init__(self, message, kind="other", code=None, retry_after=None):
        super().__init__(message)
        self.kind, self.code, self.retry_after = kind, code, retry_after


# Z.ai's own codes inside an HTTP 429 (docs.z.ai/api-reference/api-code)
RATE_CODES = {"1302", "1303"}                                  # too many requests
BUSY_CODES = {"1305", "1312"}                                  # the model is overloaded right now
STOP_CODES = {"1113", "1304", "1308", "1309", "1310", "1311", "1313"}   # quota used up, plan, balance, policy


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None          # never follow a redirect: the key would travel with it


def key_path(provider, key_dir=CLOUD_KEY_DIR):
    return Path(key_dir).expanduser() / PROVIDERS[provider]["key_file"]


class OpenAICompatibleCloud:
    def __init__(self, provider, model=None, key_dir=CLOUD_KEY_DIR, timeout=45, base_url=None):
        info = PROVIDERS[provider]
        self.name, self.label, self.spoken = provider, info["label"], info["spoken"]
        self.base_url, self.model = (base_url or info["base_url"]).rstrip("/"), model or info["model"]
        self.key_file, self.extra, self.timeout = key_path(provider, key_dir), info["extra"], timeout
        self.pace = info.get("pace", 0.0)
        self.host = urlsplit(self.base_url).hostname
        if model and model != info["model"]:
            self.label = f"{info['label']} ({model})"

    @property
    def available(self):
        return self.key_file.is_file()

    def status(self):
        if self.available:
            return f"{self.label}: ready"
        return f"{self.label}: no key yet (save it to {_home_relative(self.key_file)})"

    def ask(self, system, user, temperature=0.3):
        """Send one chat request and return the reply text."""
        url = self.base_url + "/chat/completions"
        parts = urlsplit(url)
        local = parts.hostname in ("127.0.0.1", "localhost")      # only for tests on this computer
        if (parts.scheme != "https" and not local) or parts.hostname != self.host or parts.username:
            raise CloudError(f"refusing to send the key to {parts.hostname}")
        body = {"model": self.model, "temperature": temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        try:
            data = self._post(url, {**body, **self.extra})
        except CloudError as e:
            if not (self.extra and "HTTP 400" in str(e)):
                raise
            data = self._post(url, body)       # the provider didn't accept the speed setting
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise CloudError(f"{self.label} sent an answer in an unexpected format") from None
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    def _post(self, url, body):
        if not self.available:
            raise CloudError(f"no API key for {self.label} (save it to {_home_relative(self.key_file)})")
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.key_file.read_text(encoding="utf-8").strip()})
        opener = urllib.request.build_opener(_NoRedirect)
        try:
            with opener.open(req, timeout=self.timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise self._http_error(e) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise CloudError(f"couldn't reach {self.host} (is the Mac online?)", kind="network") from None
        except ValueError:
            raise CloudError(f"{self.label} sent something that isn't JSON") from None


    def _http_error(self, e):
        """Turn an HTTP error into a CloudError that says why, using the provider's own code."""
        code, said = None, ""
        try:
            info = json.loads(e.read(4096).decode("utf-8", "replace"))
            info = info[0] if isinstance(info, list) and info else info
            err = info.get("error", {}) if isinstance(info, dict) else {}
            if isinstance(err, dict):
                code = str(err.get("code")) if err.get("code") not in (None, "") else None
                said = str(err.get("message") or err.get("status") or "")
        except Exception:
            pass
        key = self.key_file.read_text(encoding="utf-8").strip() if self.available else ""
        said = re.sub(r"[\x00-\x1f\x7f]+", " ", said).strip()
        if key:
            said = said.replace(key, "[key]")
        said = said[:200]
        status = e.code
        if code in STOP_CODES or (status == 429 and re.search(r"per day|daily|quota exceeded for .*day", said, re.I)):
            kind = "stop"
        elif code in BUSY_CODES or status in (500, 502, 503, 504, 529):
            kind = "busy"
        elif code in RATE_CODES or status == 429:
            kind = "rate"
        else:
            kind = "other"
        hint = {401: "check the key", 403: "the key isn't allowed to use this model", 404: "unknown model name",
                429: "rate limit reached; wait a moment"}.get(status, "")
        retry_after = None
        try:
            retry_after = float(e.headers.get("Retry-After")) if e.headers and e.headers.get("Retry-After") else None
        except (TypeError, ValueError):
            retry_after = None
        text = f"{self.label} answered HTTP {status}" + (f" (code {code})" if code and code != str(status) else "")
        text += f": {said or hint}" if (said or hint) else ""
        return CloudError(text, kind=kind, code=code, retry_after=retry_after)


class SimulatedCloud:
    """No network: answers every command in the query with a generic plan from keywords.
    For practising the demo offline, and for the tests."""

    name, label, spoken, available = "simulated", "Simulated cloud (offline)", "the simulated cloud", True
    RULES = [
        (("movie", "film", "tv", "show"), "Turn on the TV, dim the lights to about 20% and close the blinds."),
        (("party", "guests", "guest"), "Turn on the lights at 80%, play upbeat music at 50% volume and set the AC to 23 °C."),
        (("cozy", "cosy", "relax", "read"), "Set a lamp to 30% brightness, close the blinds and play soft music at 20% volume."),
        (("sleep", "bed", "night", "goodnight"), "Turn off the lights, lock the front door and set the AC to 24 °C."),
        (("hot", "warm", "cool"), "Set the AC to 22 °C and turn on the fan."),
        (("cold", "chilly", "heat"), "Set the AC to heat at 24 °C."),
        (("music", "song", "playlist"), "Play music on the speaker at 40% volume."),
        (("light", "lights", "lamp", "dark", "bright"), "Turn on the lights at 70% brightness."),
        (("blind", "blinds", "curtain", "sun"), "Open the blinds."),
        (("door", "lock", "leave", "leaving"), "Lock the doors and turn off the lights."),
    ]

    def status(self):
        return f"{self.label}: ready (nothing leaves this Mac)"

    def ask(self, system, user, temperature=0.3):
        out = {}
        for cid, text in re.findall(r"^\[(\d+)\]\s*(.+)$", user, flags=re.M):
            low = text.lower()
            out[cid] = next((plan for words, plan in self.RULES if any(w in low for w in words)),
                            "Adjust the lights and climate to suit the request.")
        return json.dumps(out)


def make_cloud(choice="auto", model=None, key_dir=CLOUD_KEY_DIR):
    """The cloud for a setting: "zai", "gemini", "simulated", "off", or "auto" (a provider whose
    key file exists, Z.ai first). Returns None for "off", or for "auto" when no key is saved."""
    choice = (choice or "off").lower()
    if choice == "off":
        return None
    if choice == "simulated":
        return SimulatedCloud()
    if choice == "auto":
        for name in ("zai", "gemini"):
            if key_path(name, key_dir).is_file():
                return OpenAICompatibleCloud(name, None, key_dir)
        return None
    if choice not in PROVIDERS:
        raise ValueError(f"unknown cloud {choice!r}; choose one of {', '.join(CHOICES)}")
    return OpenAICompatibleCloud(choice, model, key_dir)


def cloud_options(key_dir=CLOUD_KEY_DIR):
    """Each choice with whether it's ready, for the settings panel (never the key itself)."""
    opts = [{"name": "off", "label": "Off", "ready": True, "note": "Nothing ever leaves this Mac"}]
    for name, info in PROVIDERS.items():
        ready = key_path(name, key_dir).is_file()
        opts.append({"name": name, "label": info["label"], "ready": ready,
                     "note": "Key saved" if ready else f"Save a key to {_home_relative(key_path(name, key_dir))}"})
    opts.append({"name": "simulated", "label": SimulatedCloud.label, "ready": True,
                 "note": "Canned answers, no internet"})
    return opts


def _home_relative(path):
    try:
        return "~/" + str(Path(path).relative_to(Path.home()))
    except ValueError:
        return str(path)
