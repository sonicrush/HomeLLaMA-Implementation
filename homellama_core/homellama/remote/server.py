"""The phone page's web server: python -m homellama --ui --remote  ->  http://127.0.0.1:8766

It listens on this computer only (127.0.0.1); Tailscale Funnel carries it to the internet over HTTPS.
Because Funnel's visitors arrive from this computer too, the server never trusts where a request comes
from: every page and API call needs the access cookie, which only the secret link gives (access.py).
It shares the Mac page's worker thread, so the model still runs one request at a time.

The Mac page (port 8765) is a separate server and is never shared: settings and deleting people stay there.
"""
import json
import re
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .access import AccessKey, Limiter, cookie_header, read_cookie
from .audio import MAX_BYTES, wav_to_samples

STATIC = Path(__file__).parent / "static"
FILES = {"/": ("phone.html", "text/html; charset=utf-8"),
         "/phone.js": ("phone.js", "text/javascript; charset=utf-8")}
SECURITY_HEADERS = {
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
    "Content-Security-Policy": ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' "
                                "https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
                                "img-src 'self' data:; connect-src 'self'; media-src 'self' blob:; "
                                "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
}
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")

# (method, path, hub method, what the body is: "json" keys, "wav", or None)
ROUTES = {
    ("GET", "/api/status"): ("status", None),
    ("POST", "/api/voice"): ("voice_command", "wav"),
    ("POST", "/api/text"): ("text_command", ["text"]),
    ("POST", "/api/decide"): ("decide", ["decision", "text"]),
    ("POST", "/api/setup/name"): ("setup_name", ["name"]),
    ("POST", "/api/setup/voice"): ("setup_voice", "wav"),
}


class PhoneServer:
    def __init__(self, worker, access=None, port=8766, host="127.0.0.1", limiter=None):
        self.worker = worker
        self.access = access or AccessKey()
        self.limiter = limiter or Limiter()
        self.hub = None
        self.status = {"ready": False, "message": "The home is waking up. This takes about half a minute."}
        self.httpd = ThreadingHTTPServer((host, port), self._handler())
        self.url = f"http://{host}:{self.httpd.server_address[1]}"
        self.access.secret        # make the secret now, so `python -m homellama.remote link` can show it

    def start(self):
        threading.Thread(target=self.httpd.serve_forever, name="homellama-phone-http", daemon=True).start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def ready(self, hub):
        self.hub = hub
        self.status = {"ready": True, "message": "Ready"}

    def failed(self, message):
        self.status = {"ready": False, "error": True, "message": message}

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, body, kind="application/json; charset=utf-8", headers=()):
                data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                for k, v in SECURITY_HEADERS.items():
                    self.send_header(k, v)
                for k, v in headers:
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            def _secure(self):
                host = (self.headers.get("Host") or "").lower()
                return not any(host == h or host.startswith(h + ":") for h in LOCAL_HOSTS)

            def _allowed(self):
                return server.access.check_cookie(read_cookie(self.headers.get("Cookie")))

            def _gate(self, code=401):
                return self._send(code, (STATIC / "gate.html").read_bytes(), "text/html; charset=utf-8")

            def _page(self, path, query):
                key = parse_qs(query).get("k", [None])[0]
                if path == "/" and key is not None:          # the secret link: swap it for the cookie
                    if server.limiter.blocked():
                        return self._gate(429)
                    if not server.access.check_secret(key):
                        server.limiter.failed()
                        return self._gate()
                    cookie = cookie_header(server.access.cookie_value(), self._secure())
                    return self._send(303, b"", "text/plain", [("Location", "/"), ("Set-Cookie", cookie)])
                if not self._allowed():
                    return self._gate()
                name, kind = FILES[path]
                return self._send(200, (STATIC / name).read_bytes(), kind)

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BYTES:
                    raise OverflowError
                return self.rfile.read(n) if n else b""

            def _api(self, method, path):
                if not self._allowed():
                    return self._send(401, {"error": "This link has expired. Ask for a new one."})
                if (method, path) == ("GET", "/api/devices"):
                    if server.hub is None:
                        return self._send(503, {"error": server.status["message"]})
                    return self._send(200, server.hub.devices())
                route = ROUTES.get((method, path))
                if route is None:
                    return self._send(404, {"error": "Not found."})
                fn, body_kind = route
                try:
                    raw = self._body() if method == "POST" else b""
                except OverflowError:
                    self.close_connection = True
                    return self._send(413, {"error": "That recording is too long."})
                if fn == "status" and server.hub is None:
                    return self._send(200, server.status)
                if server.hub is None:
                    return self._send(503, {"error": server.status["message"]})
                chat = self.headers.get("X-Chat")
                try:
                    if body_kind == "wav":
                        args = [wav_to_samples(raw)]
                    elif body_kind:
                        body = json.loads(raw or b"{}")
                        if not isinstance(body, dict):
                            raise ValueError("Expected a JSON object.")
                        args = [body.get(k) for k in body_kind]
                    else:
                        args = []
                    out = server.worker.run(getattr(server.hub, fn), chat, *args)
                    if fn == "status":
                        out = {**server.status, **out}
                    return self._send(200, out)
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
                except Exception as e:
                    traceback.print_exc()
                    return self._send(500, {"error": f"Something went wrong: {type(e).__name__}"})

            def _route(self, method):
                parts = urlsplit(self.path)
                path = re.sub(r"/{2,}", "/", parts.path)
                if path.startswith("/api/"):
                    return self._api(method, path)
                if method in ("GET", "HEAD") and path in FILES:
                    return self._page(path, parts.query)
                if method == "GET" and path == "/favicon.ico":
                    return self._send(204, b"", "image/x-icon")
                return self._send(404, {"error": "Not found."})

            def do_GET(self):
                self._route("GET")

            def do_HEAD(self):
                self._route("HEAD")

            def do_POST(self):
                self._route("POST")

        return Handler
