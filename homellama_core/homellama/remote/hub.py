"""What the phone page can do, one conversation per open page.

Each page that is open (a "chat", named by a random id the page makes when it loads) gets its own
conversation: its own Module 5 session and its own open question, so two teammates testing at the
same time don't cancel each other's plans. They share the model, which runs one request at a time.

Who is speaking always comes from the voice (Module 1), never from the phone: nothing about the
person is kept on the phone, so a second person using the same phone is recognised as themselves.
A typed command uses the voice of whoever last spoke on that page within TYPED_AS_SPEAKER_SECONDS,
else the guest. A yes to unlocking or opening the garage only counts when spoken, by the person who
asked: the plan's own question asks for it ("yes, I confirm that"), and that one answer runs it.

What the phone page can't do: delete people, change anyone else's voice or preferences, or change
settings. Those stay on the Mac page. New people set themselves up: a name that isn't taken, then
SETUP_SAMPLES spoken sentences. Someone already set up on the Mac adds phone samples to their own
voice only after `python -m homellama.remote allow-voice NAME` on the Mac (allow_voice()). Their preferences change by voice ("my favourite playlist is ...",
"change my usual AC temperature to 24").

Every method runs on the worker thread except devices(), which only reads Home Assistant.
ValueError means the request was wrong; its message is shown on the phone as it is.
"""
import json
import os
import re
import time
from pathlib import Path

from ..config import PHONE_VOICE_ALLOW_FILE, TYPED_AS_SPEAKER_SECONDS
from ..preferences import GUEST
from ..ui.service import UIService

SETUP_SENTENCES = [
    "Turn on the kitchen lights and set the living room lights to sixty percent.",
    "Good morning. Please open the blinds and play my favourite playlist.",
    "I'm setting up my voice so the home knows it's me when I speak.",
]
SETUP_SAMPLES = len(SETUP_SENTENCES)
SAY_YES = ("Approve this with your voice: say \"yes, I confirm that\". "
           "Only the person who asked can approve it.")
_NAME_OK = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_CHAT_OK = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


ALLOW_MINUTES = 10


def allow_phone_voice(name, minutes=ALLOW_MINUTES, path=PHONE_VOICE_ALLOW_FILE, wall=time.time):
    """For the next few minutes, `name` (already set up) may add phone samples to their own voice in the
    phone page's setup. Written only by the Mac (the Mac page's button or the allow-voice command);
    used once. A new allowance replaces the last one."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"name": name, "until": wall() + minutes * 60}, f)
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    return path


def voice_error(e):
    """Module 1's typed errors (no speech, too noisy, ...) as a message for the phone."""
    name = type(e).__name__
    if "NoSpeech" in name:
        return "I couldn't hear any speech. Try again a little closer to the phone."
    if "Noisy" in name:
        return "It was too noisy to hear you clearly. Try again somewhere quieter."
    if "TooShort" in name:
        return "That was too short. Say a whole sentence."
    return f"That recording couldn't be used: {e}"


def is_voice_error(e):
    return type(e).__module__.startswith("voice_recognition")


def led_level(state):
    """A device's state text -> how bright its LED is (0-100), or None when it can't be reached.
    Lights and fans: their level; the lock: lit while unlocked (the ESP demo's rule)."""
    s = (state or "").lower().strip()
    first = s.split(",")[0].strip()
    if first in ("", "unknown", "unavailable"):
        return None
    m = re.search(r"(?:brightness|speed) (\d+)%", s)
    if first == "on" and m:
        return int(m.group(1))
    return 100 if first in ("on", "unlocked", "open", "playing") else 0


class Chat:
    def __init__(self, service, now):
        self.service, self.seen = service, now
        self.speaker, self.speaker_at = None, 0.0
        self.setup = None            # {"name", "done"} while someone is setting up their voice


class RemoteHub:
    def __init__(self, app, voice, voice_note, mode, make_linked, max_chats=12, idle_seconds=1800,
                 clock=time.monotonic, allow_file=PHONE_VOICE_ALLOW_FILE, wall=time.time):
        self.app, self.voice, self.voice_note, self.mode = app, voice, voice_note, mode
        self.make_linked, self.max_chats, self.idle, self.clock = make_linked, max_chats, idle_seconds, clock
        self.allow_file, self.wall = Path(allow_file).expanduser(), wall
        self.chats = {}
        self._states = (0.0, None)   # devices() cache: (time, result)

    # ------------------------------------------------------------------ chats
    def _chat(self, chat_id):
        if not isinstance(chat_id, str) or not _CHAT_OK.match(chat_id):
            raise ValueError("Reload the page.")
        now = self.clock()
        for cid in [c for c, ch in self.chats.items() if now - ch.seen > self.idle and c != chat_id]:
            self._close(cid, "the phone page was closed")
        chat = self.chats.get(chat_id)
        if chat is None:
            if len(self.chats) >= self.max_chats:
                oldest = min(self.chats, key=lambda c: self.chats[c].seen)
                self._close(oldest, "too many phone pages were open")
            service = UIService(self.app, self.make_linked(), self.voice, self.voice_note, self.mode)
            chat = self.chats[chat_id] = Chat(service, now)
        chat.seen = now
        return chat

    def _close(self, chat_id, reason):
        chat = self.chats.pop(chat_id, None)
        if chat is not None:
            chat.service._drop_pending(reason)

    def typing_as(self, chat):
        if chat.speaker and self.clock() - chat.speaker_at <= TYPED_AS_SPEAKER_SECONDS:
            return chat.speaker
        return GUEST

    def _heard_from(self, chat, user):
        chat.speaker = None if user in (None, GUEST) else user
        chat.speaker_at = self.clock()

    def _finish(self, chat, out):
        out["typing_as"] = self.typing_as(chat)
        out["waiting_for"] = chat.service.awaiting
        return out

    # ------------------------------------------------------------------ status
    def status(self, chat_id):
        chat = self._chat(chat_id)
        return {"typing_as": self.typing_as(chat), "voice": self.voice is not None, "voice_note": self.voice_note,
                "mode": self.mode, "setup_sentences": SETUP_SENTENCES, "waiting_for": chat.service.awaiting,
                "board": any(d.get("esp_led") for d in self.app.home.devices.values())}

    # ------------------------------------------------------------------ talking
    def voice_command(self, chat_id, samples):
        """A recording: a new command, or an answer to what the home just asked."""
        chat = self._chat(chat_id)
        if self.voice is None:
            raise ValueError(self.voice_note or "Voice isn't available, so type instead.")
        answering = chat.service.awaiting
        try:
            out = chat.service.listen(samples)
        except Exception as e:
            if is_voice_error(e):
                raise ValueError(voice_error(e)) from None
            raise
        heard = out.get("heard") or {}
        if answering is None and heard.get("transcript"):
            self._heard_from(chat, heard.get("user") if heard.get("recognised") else None)
            out["new_voice"] = not heard.get("recognised") and not heard.get("too_short")
        elif heard.get("recognised") and not heard.get("taken_as"):
            self._heard_from(chat, heard["user"])
        return self._finish(chat, out)

    def text_command(self, chat_id, text):
        """Typed: a new command, or an answer to an open question (not a yes to a risky action)."""
        chat = self._chat(chat_id)
        text = " ".join((text or "").split())
        if not text:
            raise ValueError("Type a command first.")
        if len(text) > 500:
            raise ValueError("That is too long (500 characters at most).")
        service, user = chat.service, self.typing_as(chat)
        if service.awaiting == "confirm":
            raise ValueError(SAY_YES)
        if service.awaiting in ("decision", "offer"):
            info = {"transcript": text, "recognised": user != GUEST, "user": user, "score": None,
                    "needs": None, "answering": service.awaiting, "too_short": False, "typed": True}
            out = service._reply(info)
        else:
            out = service.command(text, user, heard={"transcript": text, "typed": True, "user": user,
                                                     "recognised": user != GUEST})
        if out.get("expects") == "confirm":
            out["message"] = SAY_YES
        return self._finish(chat, out)

    def decide(self, chat_id, decision, text=None):
        """The plan's buttons: run it, ask the cloud, cancel (a correction is typed or spoken)."""
        chat = self._chat(chat_id)
        service = chat.service
        if service.pending is None:
            raise ValueError("There is no plan waiting. Say or type a command.")
        if decision == "accept":
            actions = service.pending.get("actions", [])
            if any(a.get("confirm") for a in actions):
                raise ValueError(SAY_YES)          # a tap can't show whose voice it is
            out = service.decide("accept")
        elif decision == "cloud":
            out = service.ask_cloud()
        elif decision == "cancel":
            out = service.decide("cancel")
        elif decision == "correct":
            out = service.decide("correct", text)
        else:
            raise ValueError(f"Unknown choice {decision!r}.")
        return self._finish(chat, out)

    # ------------------------------------------------------------------ setting up a new person
    def _existing(self, uid):
        """The registered name this one matches, ignoring case (the Mac's disk ignores it), or None."""
        names = set(self.app.prefs.list_users()) | set(self.voice.enrolled_users() if self.voice else [])
        return next((n for n in sorted(names) if n.lower() == uid.lower()), None)

    def _taken(self, uid):
        return uid.lower() == GUEST or self._existing(uid) is not None

    def _allowed(self, uid):
        """True while `python -m homellama.remote allow-voice NAME` lets this name add phone samples."""
        try:
            allow = json.loads(self.allow_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (isinstance(allow, dict) and str(allow.get("name", "")).lower() == uid.lower()
                and float(allow.get("until", 0)) > self.wall())

    def _used_allowance(self):
        try:
            os.remove(self.allow_file)
        except OSError:
            pass

    def setup_name(self, chat_id, name):
        chat = self._chat(chat_id)
        if self.voice is None:
            raise ValueError(self.voice_note or "Voice isn't available, so setup can't record you.")
        uid = "_".join((name or "").split())
        if not uid:
            raise ValueError("Type your name first.")
        if not _NAME_OK.match(uid):
            raise ValueError("Use English letters and numbers for your name (spaces are fine, 32 at most).")
        existing = self._existing(uid)
        if existing is not None and uid.lower() != GUEST and self._allowed(uid):
            chat.setup = {"name": existing, "done": 0, "adding": True}     # their own voice, from this phone
            return {"name": existing, "done": 0, "needed": SETUP_SAMPLES, "sentence": SETUP_SENTENCES[0],
                    "adding": True}
        if self._taken(uid):
            raise ValueError(f"{uid} is already set up. If that's you and the home doesn't recognise you on this "
                             "phone, open your name on the Mac page (under Household), press \"Add voice from a "
                             "phone\", then type your name here again. Your preferences stay as they are.")
        chat.setup = {"name": uid, "done": 0}
        return {"name": uid, "done": 0, "needed": SETUP_SAMPLES, "sentence": SETUP_SENTENCES[0]}

    def setup_voice(self, chat_id, samples):
        """One spoken sentence of setup. The profile is made with the first good sample."""
        chat = self._chat(chat_id)
        st = chat.setup
        if st is None:
            raise ValueError("Start by typing your name.")
        uid = st["name"]
        if st.get("adding") and not self._allowed(uid) and st["done"] == 0:
            chat.setup = None
            raise ValueError("Adding to that voice is no longer allowed. Ask whoever runs the Mac to allow it again.")
        if st["done"] == 0 and not st.get("adding") and self._taken(uid):
            chat.setup = None
            raise ValueError(f"{uid} was set up a moment ago on another phone. Choose another name.")
        try:
            info = self.voice.enroll(uid, samples=samples)
        except Exception as e:
            if is_voice_error(e) or isinstance(e, (ValueError, RuntimeError)):
                raise ValueError(voice_error(e)) from None
            raise
        if not self.app.prefs.exists(uid):
            self.app.prefs.create(uid)
        st["done"] += 1
        finished = st["done"] >= SETUP_SAMPLES
        out = {"name": uid, "done": st["done"], "needed": SETUP_SAMPLES, "finished": finished,
               "speech_seconds": info.get("speech_seconds") if isinstance(info, dict) else None}
        if finished:
            chat.setup = None
            if st.get("adding"):
                self._used_allowance()
            self._heard_from(chat, uid)
            out["say"] = (f"You're all set, {uid.replace('_', ' ')}. Talk to me any time and I'll know it's you.")
        else:
            out["sentence"] = SETUP_SENTENCES[st["done"]]
        out["typing_as"] = self.typing_as(chat)
        return out

    # ------------------------------------------------------------------ the board
    def devices(self, max_age=2.0):
        """The devices to show and what Home Assistant says they are doing now: the ESP board's LEDs
        when this home has them, else every device. Cached for max_age seconds."""
        now = self.clock()
        t, cached = self._states
        if cached is not None and now - t < max_age:
            return cached
        home = self.app.home
        board = [i for i, d in home.devices.items() if d.get("esp_led")]
        ids = sorted(board, key=lambda i: home.devices[i]["esp_led"]) if board else list(home.devices)
        states = self.app.devices.current_states(ids)
        out = {"board": bool(board), "live": self.app.ha is not None, "devices": [
            {"id": i, "name": home.devices[i]["name"], "led": home.devices[i].get("esp_led"),
             "state": states.get(i, "unknown"), "level": led_level(states.get(i))} for i in ids]}
        self._states = (now, out)
        return out
