"""Who may open the phone page: whoever has the secret link.

The secret lives in ~/.homellama/remote_key (readable only by you). The link to send is
    https://<your Funnel address>/?k=<secret>
Opening it once gives that browser an access cookie and takes the secret out of the address bar,
so later the plain address works on that phone. The cookie holds a value derived from the secret,
not the secret itself, and a new secret (python -m homellama.remote new-link) makes every old link
and cookie stop working.

Wrong secrets are counted: after MAX_BAD tries in WINDOW seconds, every secret is refused until the
window has passed. Phones that already have the cookie keep working meanwhile.
"""
import hashlib
import hmac
import os
import secrets
import time
from pathlib import Path

from ..config import REMOTE_KEY_FILE

COOKIE = "homellama_access"
COOKIE_DAYS = 30
MAX_BAD = 10
WINDOW = 600


class AccessKey:
    def __init__(self, path=REMOTE_KEY_FILE):
        self.path = Path(path).expanduser()
        self._secret = None

    @property
    def secret(self):
        if self._secret is None:
            self._secret = self._read() or self.new()
        return self._secret

    def exists(self):
        return self.path.exists()

    def _read(self):
        try:
            text = self.path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        return text if len(text) >= 16 else None

    def new(self):
        """Make a new secret (the old link and every access cookie stop working) and save it."""
        value = secrets.token_urlsafe(18)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(value + "\n")
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o600)
        self._secret = value
        return value

    def cookie_value(self):
        return hmac.new(self.secret.encode(), b"homellama-phone-page-v1", hashlib.sha256).hexdigest()

    def check_secret(self, value):
        return isinstance(value, str) and hmac.compare_digest(value.encode(), self.secret.encode())

    def check_cookie(self, value):
        return isinstance(value, str) and hmac.compare_digest(value.encode(), self.cookie_value().encode())


class Limiter:
    """Counts wrong secrets; refuses all secrets for a while after too many."""

    def __init__(self, max_bad=MAX_BAD, window=WINDOW, clock=time.monotonic):
        self.max_bad, self.window, self.clock = max_bad, window, clock
        self.bad = []

    def _recent(self):
        now = self.clock()
        self.bad = [t for t in self.bad if now - t < self.window]
        return self.bad

    def blocked(self):
        return len(self._recent()) >= self.max_bad

    def failed(self):
        self._recent().append(self.clock())


def cookie_header(value, secure, max_age=COOKIE_DAYS * 86400):
    parts = [f"{COOKIE}={value}", "Path=/", f"Max-Age={max_age}", "HttpOnly", "SameSite=Lax"]
    if secure:
        parts.append("Secure")
    return "; ".join(parts)


def read_cookie(header):
    for part in (header or "").split(";"):
        name, _, value = part.strip().partition("=")
        if name == COOKIE:
            return value
    return None
