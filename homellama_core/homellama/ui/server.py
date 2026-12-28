"""The local page: python -m homellama --ui  ->  http://127.0.0.1:8765

Only this computer can open it (it listens on 127.0.0.1). Everything that touches the model,
the microphone or Module 5 runs on one worker thread, one request at a time, so MLX is only
ever used from a single thread. The page itself is static/index.html.
"""
import json
import queue
import re
import threading
import time
import traceback
import webbrowser
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

PAGE = Path(__file__).parent / "static" / "index.html"


class Worker:
    """One thread that runs jobs in order."""

    def __init__(self):
        self.jobs = queue.Queue()
        threading.Thread(target=self._loop, name="homellama-worker", daemon=True).start()

    def _loop(self):
        while True:
            fn, args, fut = self.jobs.get()
            try:
                fut.set_result(fn(*args))
            except BaseException as e:            # SystemExit from loading included
                fut.set_exception(e)

    def run(self, fn, *args):
        fut = Future()
        self.jobs.put((fn, args, fut))
        return fut.result()

    def submit(self, fn, *args):
        fut = Future()
        self.jobs.put((fn, args, fut))
        return fut


# (method, path pattern, service method, argument names taken from the path, body keys)
ROUTES = [
    ("POST", r"/api/command", "command", [], ["text", "user"]),
    ("POST", r"/api/listen", "listen", [], []),
    ("POST", r"/api/decide", "decide", [], ["decision", "text", "confirmed"]),
    ("POST", r"/api/cloud", "ask_cloud", [], []),
    ("POST", r"/api/offer", "answer_offer", [], ["user", "name", "answer"]),
    ("GET", r"/api/people", "people", [], []),
    ("POST", r"/api/people", "add_person", [], ["name"]),
    ("GET", r"/api/people/([^/]+)", "person", ["name"], []),
    ("DELETE", r"/api/people/([^/]+)", "remove_person", ["name"], []),
    ("POST", r"/api/people/([^/]+)/voice", "record_voice", ["name"], []),
    ("DELETE", r"/api/people/([^/]+)/voice", "remove_voice", ["name"], []),
    ("PUT", r"/api/people/([^/]+)/fields/([^/]+)", "set_field", ["name", "key"], ["value"]),
    ("POST", r"/api/people/([^/]+)/preferences", "add_preference", ["name"], ["text"]),
    ("DELETE", r"/api/people/([^/]+)/preferences/(\d+)", "remove_preference", ["name", "number"], []),
    ("DELETE", r"/api/people/([^/]+)/learned/(\d+)", "forget_plan", ["name", "number"], []),
    ("GET", r"/api/settings", "settings", [], []),
    ("POST", r"/api/settings", "update_settings", [], ["threshold", "seconds", "cloud", "decoys", "live_decoys"]),
]
ROUTES = [(m, re.compile("^" + p + "$"), fn, names, keys) for m, p, fn, names, keys in ROUTES]


class UIServer:
    def __init__(self, port=8765, host="127.0.0.1"):
        self.worker = Worker()
        self.service = None
        self.phone = None                  # the phone page's server, with --remote
        self._link = (0.0, None)           # phone_link() cache: (time, answer)
        self.status = {"ready": False, "message": "Loading the model. This takes about half a minute."}
        self.httpd = ThreadingHTTPServer((host, port), self._handler())
        self.url = f"http://{host}:{self.httpd.server_address[1]}"

    def start(self):
        threading.Thread(target=self.httpd.serve_forever, name="homellama-http", daemon=True).start()
        return self

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def load(self, build):
        """Run build() on the worker thread; it returns the UIService. The page polls /api/status."""
        def job():
            try:
                self.service = build()
                self.status = {"ready": True, "message": "Ready"}
            except BaseException as e:
                traceback.print_exc()
                self.status = {"ready": False, "error": True, "message": f"Couldn't start: {e}"}
        return self.worker.submit(job)

    def phone_link(self, fresh=False):
        """The link (and its QR code) that opens the phone page from a phone, for the Mac page. Only the
        Mac can open the Mac page, so showing the secret here is safe; Tailscale is asked at most every 15 s."""
        if self.phone is None:
            return {"on": False}
        now = time.monotonic()
        stamp, cached = self._link
        if cached is not None and not fresh and now - stamp < 15:
            return cached
        from ..remote.qr import qr_svg
        from ..remote.tailscale import funnel_address, funnel_on
        port, secret = self.phone.httpd.server_address[1], self.phone.access.secret
        out = {"on": True, "local": f"http://127.0.0.1:{port}/?k={secret}"}
        address = funnel_address()
        if address is None:
            out["note"] = ("Tailscale isn't running on this Mac, so phones can't reach the page yet. "
                           "Open the Tailscale app, then press Check again.")
        else:
            link = f"{address}/?k={secret}"
            out.update(link=link, qr=qr_svg(link, title="QR code for the phone link"), funnel=funnel_on(port))
            if out["funnel"] is False:
                out["note"] = f"Funnel is off, so the link won't open yet. Run: tailscale funnel --bg --https=443 {port}"
        self._link = (now, out)
        return out

    def new_phone_link(self):
        """A new secret: the old link and every phone that used it stop working."""
        if self.phone is None:
            raise ValueError("The phone page isn't running (start with --remote).")
        self.phone.access.new()
        return self.phone_link(fresh=True)

    def allow_phone_voice(self, user):
        """The Mac page's "Add voice from a phone": for 10 minutes, this person may add phone samples."""
        from ..remote.hub import ALLOW_MINUTES, allow_phone_voice
        if self.phone is None:
            raise ValueError("The phone page isn't running (start with --remote).")
        if self.service is None:
            raise ValueError(self.status["message"])
        app, voice = self.service.app, self.service.voice
        known = set(app.prefs.list_users()) | set(voice.enrolled_users() if voice else [])
        if not isinstance(user, str) or user not in known or user.lower() == "guest":
            raise ValueError("Choose a person who is already set up.")
        hub = self.phone.hub
        allow_phone_voice(user, ALLOW_MINUTES, *([hub.allow_file] if hub is not None else []))
        return {"name": user, "minutes": ALLOW_MINUTES,
                "message": (f"For the next {ALLOW_MINUTES} minutes, {user} can add phone samples: on the phone or iPad, "
                            f"tap New person, type {user} and read the three sentences. The voice samples "
                            "already saved, the preferences and the learned plans all stay. It works once; "
                            "press again for another phone.")}

    def call(self, name, *args):
        if self.service is None:
            raise ValueError(self.status["message"])
        return self.worker.run(getattr(self.service, name), *args)

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body, kind="application/json; charset=utf-8"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def _route(self, method):
                path = self.path.split("?", 1)[0]
                if method == "GET" and path in ("/", "/index.html"):
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if method == "GET" and path == "/api/status":
                    return self._send(200, server.status)
                if method == "GET" and path == "/api/phone-link":
                    return self._send(200, server.phone_link(fresh="fresh=1" in self.path))
                if method == "POST" and path == "/api/phone-voice/allow":
                    if self.headers.get("X-HomeLLaMA") != "1":       # only this page's own script sends it
                        return self._send(403, {"error": "Not allowed."})
                    try:
                        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                        return self._send(200, server.allow_phone_voice(body.get("user") if isinstance(body, dict) else None))
                    except ValueError as e:
                        return self._send(400, {"error": str(e)})
                if method == "POST" and path == "/api/phone-link/new":
                    if self.headers.get("X-HomeLLaMA") != "1":       # only this page's own script sends it
                        return self._send(403, {"error": "Not allowed."})
                    try:
                        return self._send(200, server.new_phone_link())
                    except ValueError as e:
                        return self._send(400, {"error": str(e)})
                for m, pattern, fn, names, keys in ROUTES:
                    match = pattern.match(path)
                    if m != method or not match:
                        continue
                    try:
                        body = {}
                        if method in ("POST", "PUT"):
                            n = int(self.headers.get("Content-Length") or 0)
                            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                            if not isinstance(body, dict):
                                raise ValueError("Expected a JSON object.")
                        args = [unquote(g) for g in match.groups()] + [body.get(k) for k in keys]
                        return self._send(200, server.call(fn, *args))
                    except ValueError as e:
                        return self._send(400, {"error": str(e)})
                    except Exception as e:
                        traceback.print_exc()
                        return self._send(500, {"error": f"Something went wrong: {e}"})
                return self._send(404, {"error": "Not found."})

            def do_GET(self):
                self._route("GET")

            def do_POST(self):
                self._route("POST")

            def do_PUT(self):
                self._route("PUT")

            def do_DELETE(self):
                self._route("DELETE")

        return Handler


def run_ui(args, ha):
    """Start the page, load everything on the worker thread, and serve until Ctrl+C."""
    from ..app import HomeLLaMA
    from ..config import LOG_FILE
    from ..integration.assistant import LinkedAssistant
    from .service import UIService

    server = UIServer(args.port).start()
    print(f"HomeLLaMA: open {server.url} (only this computer can). Ctrl+C stops it.")
    phone = None
    if getattr(args, "remote", False):
        from ..remote import PhoneServer
        phone = PhoneServer(server.worker, port=args.phone_port).start()
        server.phone = phone
        print(f"Phone page: {phone.url} (share it with Tailscale Funnel; "
              "python -m homellama.remote link shows the link to send).")

    def build():
        print(f"Loading {args.model} with adapter {args.adapter} ...")
        app = HomeLLaMA.load(args.model, args.adapter, args.home, ha, args.profiles,
                             args.step3_adapter, not args.no_cache, args.data_dir)
        print("Warming up (reads the fixed prompts once) ...")
        print(f"  ready in {app.warm_up()}s   step 1 cache: {app.step1.cache_state}")
        print(f"  PrivShield (Module 6): {app.setup_privshield(args.cloud, args.cloud_model, args.decoys, live_decoys=args.live_decoys).status()}")
        linked = LinkedAssistant.build(app, LOG_FILE, verbose=False, terminal=False)
        voice, note = None, ""
        if not args.no_voice:
            try:
                from ..integration.voice import VoiceInput
                print("Loading Module 1 (speech recognition and speaker ID) ...")
                voice = VoiceInput.create(args.voice_models, args.voice_data, args.seconds, args.voice_threshold)
            except (SystemExit, Exception) as e:
                note = f"Voice is off: {e}"
                print(f"  {note}")
        else:
            note = "Voice is off (started with --no-voice)."
        mode = "home assistant" if ha is not None else "dry run"
        if phone is not None:
            from ..remote import RemoteHub
            phone.ready(RemoteHub(app, voice, note, mode,
                                  lambda: LinkedAssistant.build(app, LOG_FILE, verbose=False, terminal=False)))
        print("Ready.")
        return UIService(app, linked, voice, note, mode)

    loading = server.load(build)
    if phone is not None:
        loading.add_done_callback(lambda _: None if server.status.get("ready") else phone.failed(server.status["message"]))
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\nStopping.")
        server.stop()
