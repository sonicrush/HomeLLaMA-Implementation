"""What the page can do, as plain methods that return dicts (the server only turns them into JSON).

Conversation: command() and listen() start an interaction, decide() answers a plan
(run it / correct it / reject it / cancel), answer_offer() replies to a one-time offer.
Household: people(), add_person(), remove_person(), record_voice(), remove_voice(), person(),
set_field(), add_preference(), remove_preference(), forget_plan().
Settings: settings(), update_settings().

Instructions go through Module 5 step by step (start_interaction / submit_decision), exactly as
its README describes for GUI frontends; questions and "remember that ..." are answered at once.

Voice conversation: every result carries "say" (what the home says out loud) and "expects"
("decision", "confirm", "offer", "cloud" or None: what the home is now listening for). listen()
routes a spoken answer to whatever the home is waiting for, so "yes", "no" or a correction work
by voice. A spoken "yes" to unlocking or the garage only counts from the person who asked.

Cloud help (Module 6): saying "use the cloud" (or pressing the button) is the go-ahead, so
ask_cloud() sends PrivShield's disguised query right away; Module 5 consults PrivShield and the
local model writes a new plan from the cloud's suggestion.

A spoken answer too short for Module 1 to recognise the voice (under ~0.8 s, like "yes") is taken
as the asker's own answer, except a yes to unlocking or the garage, which asks for a longer one.
ValueError means the request was wrong; its message is shown to the user as it is.
"""
import re

from ..integration.module5 import safe_user_id
from ..integration.replies import classify_reply, offer_answer
from ..integration.voice import tidy
from . import speech
from ..preferences import FIELDS, GUEST, OFFERS, answer_offer, field_values, set_field, subject
from ..privshield import cloud_options, make_cloud
from ..slm.prompts import PREFERENCE, QUESTION, command_kind

REVISION_FAILED = "I couldn't change that, so the plan stays the same."
CLOUD_FAILED = "The cloud couldn't help, so the plan stays the same."
UNCHANGED = "That correction left the plan the same. Try saying the change another way."
# A yes to a risky action, said in more words than classify_reply knows ("yes I'm sure").
_SURE = re.compile(r"^\s*(?:yes|yeah|yep|yup|sure|confirm(?:ed)?|i'?m sure|i am sure|do it|go ahead)\b", re.I)
_BUT = re.compile(r"\b(?:but|don'?t|do not|not|no|cancel|stop|wait|instead)\b", re.I)
CLOUD_OFF = ("Cloud help is off, so this stays on your computer. Correct the plan, run it anyway, "
             "or cancel. (Choose a cloud model in Settings to turn it on.)")


class UIService:
    def __init__(self, app, linked, voice=None, voice_note="", mode="dry run"):
        self.app, self.linked, self.voice = app, linked, voice
        self.voice_note, self.mode = voice_note, mode
        self.pending = None          # the open Module 5 session: {"session", "command", "seen"}
        self.awaiting = None         # what a spoken answer is for: "decision", "confirm", "offer"
        self.offer_state = None      # {"user", "name"} while a one-time offer waits for an answer
        self.misses = 0              # spoken answers in a row that weren't understood

    # ------------------------------------------------------------------ conversation
    def command(self, text, user=None, heard=None):
        return self._finalise(self._command(text, user, heard))

    def _command(self, text, user=None, heard=None):
        text = (text or "").strip()
        if not text:
            raise ValueError("Say or type a command first.")
        if len(text) > 500:
            raise ValueError("That command is too long (500 characters at most).")
        user = safe_user_id(None if user in (None, "", GUEST) else user)
        self._drop_pending("a new command was given")
        self.awaiting, self.offer_state, self.misses = None, None, 0
        kind = command_kind(text)
        if kind in (PREFERENCE, QUESTION):
            s = self.linked.quick(text, user)
            if kind == PREFERENCE:
                state = "saved" if s["preference_saved"] else "refused"
                message = s["note"]
            else:
                state = "answered" if s["results"] else "nothing"
                message = s["note"] if not s["results"] else ""
            return self._out(kind=kind, state=state, user=s["user"], message=message, heard=heard,
                             results=self._results(s["results"]), problems=s["problems"])
        from interaction_manager import ModelGenerationError
        self.linked.bridge.last = None
        try:
            session = self.linked.manager.start_interaction(text, user)
        except ModelGenerationError:
            session = self.linked.manager.active_session
            s = self.linked.finish(text, session, ask_offers=False)
            r = self.linked.bridge.last or {}
            return self._out(kind=kind, state="nothing", user=s["user"], heard=heard,
                             message=r.get("note") or "No action planned.", problems=r.get("problems", []))
        self.pending = {"session": session, "command": text, "seen": len(session.notices)}
        return self._out(kind=kind, state="awaiting", user=self._user_of(session), heard=heard,
                         plan=self._plan(session))

    def listen(self, samples=None):
        """Record and recognise one utterance: a new command, or an answer to the open question.
        samples: a clip the phone page already recorded (16 kHz); None records from this computer."""
        if self.voice is None:
            raise ValueError(self.voice_note or "Voice isn't available.")
        answering = self.awaiting
        seconds = None if answering in (None, "decision") else min(self.voice.seconds, 4)
        heard = self.voice.listen(seconds, samples=samples)
        info = {"transcript": tidy(heard.transcript), "recognised": bool(heard.is_known_speaker),
                "user": heard.user_id if heard.is_known_speaker else GUEST,
                "score": round(float(heard.speaker_confidence or 0.0), 2), "needs": self.voice.threshold,
                "answering": answering, "too_short": self.voice.too_short(heard)}
        if answering is not None:
            return self._reply(info)
        if not info["transcript"]:
            out = self._out(kind=None, state="nothing", user=info["user"], heard=info,
                            message="No words were recognised. Try again a little closer to the microphone.")
            out["say"] = "I didn't catch that. Press the microphone and try again."
            return out
        return self.command(info["transcript"], info["user"], heard=info)

    def _reply(self, info):
        """A spoken answer to the question the home just asked."""
        text, waiting = info["transcript"], self.awaiting
        risky = (waiting == "decision" and self.pending is not None
                 and any(a.get("confirm") for a in self.pending.get("actions", [])))
        if info.get("too_short") and waiting in ("decision", "offer") and not risky:
            # too short to tell voices apart: it's an answer to whoever was just asked
            asker = self.offer_state["user"] if waiting == "offer" else self._user_of(self.pending["session"])
            info["user"] = info["taken_as"] = asker
        if waiting == "offer":
            ok, name = offer_answer(text)
            if ok is None:
                return self._missed(info, speech.OFFER_NAME)
            st = self.offer_state
            if info["user"] != st["user"]:
                self.awaiting, self.offer_state = None, None
                out = self._out(state="nothing", user=info["user"], heard=info,
                                message=f"That question was for {st['user']}, so nothing was saved.")
                out["say"] = out["message"]
                return out
            out = self.answer_offer(st["user"], st["name"], name if ok else "")
            out["heard"] = info
            return out
        kind, cleaned = classify_reply(text)
        if kind == "empty":
            return self._missed(info, speech.NOT_CAUGHT if waiting == "decision"
                                else "Sorry, I didn't catch that. Say yes to confirm, or no to cancel.")
        self.misses = 0
        session = self.pending["session"]
        if waiting == "confirm":
            if kind != "accept" and _SURE.match(text) and not _BUT.search(text):
                kind = "accept"                    # "yes I'm sure", "sure, go ahead"
            asked_by = self._user_of(session)
            if kind == "accept" and info.get("too_short"):
                out = self._out(kind="instruction", state="confirm", user=asked_by, heard=info,
                                plan=self._plan(session), message="That was too short to recognise the voice.")
                out["say"], out["expects"] = speech.CONFIRM_LONGER, "confirm"
                self.awaiting = "confirm"
                return out
            if kind == "accept" and (info["user"] != asked_by or asked_by == GUEST):
                out = self.decide("cancel", heard=info)
                out["message"] = out["say"] = f"Only {asked_by} can confirm this, so it was cancelled."
                return out
            return self.decide("accept" if kind == "accept" else "cancel", confirmed=kind == "accept", heard=info)
        if risky and kind != "accept" and _SURE.match(text) and not _BUT.search(text):
            kind = "accept"                        # "yes, I confirm that", "yes I'm sure"
        if kind == "accept":
            if risky:                              # unlocking or the garage: this yes is the one approval
                asked_by = self._user_of(session)
                if info.get("typed") or info.get("too_short"):
                    why = ("A typed yes can't show whose voice it is." if info.get("typed")
                           else "That was too short to recognise the voice.")
                    out = self._out(kind="instruction", state="awaiting", user=asked_by, heard=info,
                                    plan=self._plan(session), message=why)
                    out["say"] = speech.VOICE_ONLY if info.get("typed") else speech.CONFIRM_LONGER
                    self.awaiting = out["expects"] = "decision"
                    return out
                if info["user"] != asked_by or asked_by == GUEST:
                    out = self.decide("cancel", heard=info)
                    out["message"] = out["say"] = f"Only {asked_by} can approve this, so it was cancelled."
                    return out
                return self.decide("accept", confirmed=True, heard=info)
            return self.decide("accept", heard=info)
        if kind == "reject":
            return self.ask_cloud(heard=info)
        if kind == "cancel":
            return self.decide(kind, heard=info)
        return self.decide("correct", cleaned, heard=info)

    def ask_cloud(self, heard=None):
        """Use the cloud now: saying so is the go-ahead. PrivShield sends the disguised query."""
        return self.decide("cloud", heard=heard)

    def _missed(self, info, again):
        """An answer that wasn't understood: ask once more, then wait for the microphone."""
        self.misses += 1
        out = self._out(state="missed", user=info["user"], heard=info, message="That wasn't clear.")
        if self.misses >= 2:
            out["say"], out["expects"] = speech.WAITING, None
        else:
            out["say"], out["expects"] = again, self.awaiting
        if self.pending is not None:
            out["plan"] = self._plan(self.pending["session"])
        return out

    def decide(self, decision, text=None, confirmed=False, heard=None):
        out = self._finalise(self._decide(decision, text, confirmed))
        out["heard"] = heard
        return out

    def _decide(self, decision, text=None, confirmed=False):
        from interaction_manager import (CloudConsultationError, ControllerExecutionError,
                                         DuplicatePlanExecutionError, InteractionLimitError,
                                         ModelGenerationError, UserDecision)
        if self.pending is None:
            raise ValueError("There is no plan waiting for a decision.")
        session, command = self.pending["session"], self.pending["command"]
        manager, message, cloud = self.linked.manager, "", None
        try:
            if decision == "accept":
                answer = "yes" if confirmed else "no"
                self.linked.controller.ask = lambda question: answer
                manager.submit_decision(UserDecision.ACCEPT)
            elif decision == "correct":
                text = (text or "").strip()
                if not text:
                    raise ValueError("Type the correction first.")
                manager.submit_decision(UserDecision.ADVICE, advice_text=text)
            elif decision in ("reject", "cloud"):
                shield = self.app.privshield
                if shield is None or not shield.available:
                    message = CLOUD_OFF
                else:
                    shield.prepared = None
                    manager.submit_decision(UserDecision.REJECT, cloud_permission=True)
                    cloud = {"suggestion": shield.last["suggestion"], "provider": shield.last["provider"],
                             "seconds": shield.last["seconds"], "sent": shield.last["disguise"]}
            elif decision == "cancel":
                manager.cancel("you chose cancel")
            else:
                raise ValueError(f"Unknown decision {decision!r}.")
        except DuplicatePlanExecutionError:
            message = "That exact plan ran a moment ago. Wait a few seconds, or change it."
        except (ModelGenerationError, InteractionLimitError) as e:
            message = f"{REVISION_FAILED} ({e})"
        except ControllerExecutionError as e:
            message = f"Running the plan failed: {e}"
        except CloudConsultationError as e:
            reason = re.sub(r"^PrivShield\.consult_cloud failed:\s*", "", str(e))
            message = f"{CLOUD_FAILED} ({reason})"
        if not session.is_terminal:
            return self._out(kind="instruction", state="awaiting", user=self._user_of(session),
                             plan=self._plan(session), message=message, notices=self._notices(session),
                             cloud=cloud)
        notices = self._notices(session)
        self.pending = None
        s = self.linked.finish(command, session, ask_offers=False)
        state = {"completed": "done", "cancelled": "cancelled"}.get(session.state.value, "failed")
        return self._out(kind="instruction", state=state, user=s["user"], message=message,
                         results=self._results(s["results"]), notices=notices,
                         learned=s["learned"], offer=self._offer_view(s["offer_pending"]))

    def answer_offer(self, user, name, answer):
        offer = next((o for o in OFFERS if o["name"] == name), None)
        if offer is None:
            raise ValueError(f"Unknown offer {name!r}.")
        uid = self._registered(user)
        reply = answer_offer(self.app.prefs, uid, offer, answer)
        self.awaiting, self.offer_state, self.misses = None, None, 0
        out = self._out(state="offer_saved" if reply else "offer_declined", user=uid,
                        message=reply or "OK. It won't be asked again.")
        out["saved"] = bool(reply)
        out["say"] = (f"Saved. Next time you ask for music, I'll play {answer.strip()}." if reply
                      else "OK, I won't ask again.")
        return out

    # ------------------------------------------------------------------ household
    def people(self):
        store = self.app.prefs
        voices = set(self.voice.enrolled_users()) if self.voice else set()
        names = sorted(set(store.list_users()) | voices)
        out = []
        for name in names:
            prof = store.load(name)
            out.append({"name": name, "voice": name in voices, "preferences": len(prof["preferences"]),
                        "learned": len(prof["examples"])})
        return {"people": out, "voice_available": self.voice is not None}

    def add_person(self, name):
        uid = self.app.prefs.create((name or "").strip())
        return {"name": uid}

    def remove_person(self, name):
        uid = self._registered(name)
        self._drop_pending("a person was removed")
        self.app.prefs.reset(uid)
        voice_removed = bool(self.voice and uid in self.voice.enrolled_users() and self.voice.remove(uid))
        return {"name": uid, "voice_removed": voice_removed}

    def record_voice(self, name):
        if self.voice is None:
            raise ValueError(self.voice_note or "Voice isn't available.")
        uid = self._registered(name)
        if not self.app.prefs.exists(uid):
            self.app.prefs.create(uid)
        try:
            info = self.voice.enroll(uid)
        except Exception as e:                 # Module 1's typed errors: too short, too noisy, no mic
            raise ValueError(f"That sample couldn't be used: {e}") from None
        return {"name": uid, "samples": info.get("num_embeddings"), "speech_seconds": info.get("speech_seconds")}

    def remove_voice(self, name):
        uid = self._registered(name)
        if self.voice is None:
            raise ValueError(self.voice_note or "Voice isn't available.")
        return {"name": uid, "removed": self.voice.remove(uid)}

    def person(self, name):
        uid = self._registered(name)
        store = self.app.prefs
        prof = store.load(uid)
        field_subjects = set().union(*(f["subjects"] for f in FIELDS))
        other = [{"n": i, "text": p["text"]} for i, p in enumerate(prof["preferences"], 1)
                 if subject(p["text"]) not in field_subjects]
        learned = []
        for i, e in enumerate(prof["examples"], 1):
            steps = "; ".join(self.app.home.describe_planned({**a, "confirm": False}) for a in e["actions"]
                              if a["device"] in self.app.home.devices)
            learned.append({"n": i, "command": e["command"], "plan": steps, "advice": e.get("advice", [])})
        voices = self.voice.enrolled_users() if self.voice else []
        return {"name": uid, "exists": store.exists(uid), "voice": uid in voices,
                "fields": field_values(store, uid), "other": other, "learned": learned,
                "declined_offers": prof.get("declined_offers", [])}

    def set_field(self, name, key, value):
        text = set_field(self.app.prefs, self._registered(name), key, value)
        return {"saved": text, "message": f"Saved: {text}" if text else "Cleared."}

    def add_preference(self, name, text):
        text = (text or "").strip().rstrip(".")
        if not text:
            raise ValueError("Type what to remember first.")
        if len(text) > 200:
            raise ValueError("That is too long (200 characters at most).")
        saved = self.app.prefs.add_preference(self._registered(name), text[0].upper() + text[1:])
        return {"saved": saved}

    def remove_preference(self, name, number):
        removed = self.app.prefs.remove_preference(self._registered(name), int(number))
        if removed is None:
            raise ValueError("That preference no longer exists.")
        return {"removed": removed}

    def forget_plan(self, name, number):
        removed = self.app.prefs.remove_example(self._registered(name), int(number))
        if removed is None:
            raise ValueError("That learned plan no longer exists.")
        return {"removed": removed}

    # ------------------------------------------------------------------ settings
    def settings(self):
        shield = self.app.privshield
        cloud = shield.cloud.name if shield is not None and shield.cloud is not None else "off"
        return {"mode": self.mode, "voice": self.voice is not None, "voice_note": self.voice_note,
                "threshold": self.voice.threshold if self.voice else None,
                "seconds": self.voice.seconds if self.voice else None,
                "fields": [f["key"] for f in FIELDS],
                "cloud": cloud, "cloud_status": shield.status() if shield else "Cloud help is off.",
                "cloud_options": cloud_options(), "decoys": shield.n_decoys if shield else None,
                "live_decoys": shield.live_decoys if shield else None}

    def update_settings(self, threshold=None, seconds=None, cloud=None, decoys=None, live_decoys=None):
        if cloud is not None or decoys is not None or live_decoys is not None:
            self._update_cloud(cloud, decoys, live_decoys)
        if threshold is None and seconds is None:
            return self.settings()
        if self.voice is None:
            raise ValueError(self.voice_note or "Voice isn't available.")
        if threshold is not None:
            t = float(threshold)
            if not 0.1 <= t <= 0.9:
                raise ValueError("The voice match must be between 0.10 and 0.90.")
            self.voice.set_threshold(round(t, 2))
        if seconds is not None:
            sec = float(seconds)
            if not 2 <= sec <= 10:
                raise ValueError("The recording length must be between 2 and 10 seconds.")
            self.voice.seconds = sec
        return self.settings()

    def _update_cloud(self, cloud, decoys, live_decoys=None):
        shield = self.app.privshield
        if shield is None:                       # started without one: make it, and tell Module 5
            shield = self.app.setup_privshield("off")
            self.linked.manager._priv_shield = shield
        if decoys is not None:
            n = int(decoys)
            if not 2 <= n <= 9:
                raise ValueError("Choose between 2 and 9 made-up commands.")
            shield.n_decoys = n
        if live_decoys is not None:
            n = int(live_decoys)
            if not 0 <= n <= 3:
                raise ValueError("The local model can write 0 to 3 of them.")
            shield.live_decoys = n
        if cloud is not None:
            shield.cloud = make_cloud(str(cloud))     # ValueError for an unknown name
            shield.prepared = None

    # ------------------------------------------------------------------ helpers
    def _finalise(self, out):
        """Decide what the home says and what it now listens for, from a conversation result."""
        home, state, msg = self.app.home, out["state"], out["message"]
        self.awaiting = None
        if state == "awaiting":
            self.awaiting = out["expects"] = "decision"
            if msg == CLOUD_OFF:
                out["say"] = f"{speech.CLOUD_NOT_SET} {speech.QUESTION}"
            elif msg.startswith((REVISION_FAILED, CLOUD_FAILED)):   # spoken without the technical detail
                out["say"] = f"{msg.split(' (')[0]} {speech.QUESTION}"
            elif msg:
                out["say"] = f"{msg} {speech.QUESTION}"
            else:
                actions = self.pending.get("actions", []) if self.pending else []
                if self._current_result().get("unchanged"):
                    out["message"] = ("The cloud's suggestion left the plan the same." if out.get("cloud")
                                      else UNCHANGED)
                    out["say"] = speech.unchanged(home, actions)
                else:
                    out["say"] = speech.plan(home, actions, out["user"], (out["plan"] or {}).get("revision", 0))
        elif state in ("done", "answered"):
            out["say"] = speech.done(home, out["results"], self.mode == "dry run")
            if out.get("offer"):
                self.awaiting = out["expects"] = "offer"
                self.offer_state = {"user": out["user"], "name": out["offer"]["name"]}
                out["say"] += " " + speech.offer(out["offer"]["prompt"])
        elif state == "cancelled":
            out["say"] = speech.CANCELLED
        elif state == "nothing":
            out["say"] = speech.nothing(msg, out["problems"])
        elif state == "saved":
            out["say"] = re.sub(r"^Saved to [^:]+: ", "Saved: ", msg)
        elif state == "refused":
            out["say"] = "Guests can't save preferences. Register your voice first, then say it again."
        elif state == "failed":
            out["say"] = msg or "Something went wrong, so the plan didn't run."
        return out

    def _registered(self, name):
        uid = self.app.prefs.resolve(name)
        if uid == GUEST:
            raise ValueError("The guest profile is blank and read-only.")
        return uid

    def _drop_pending(self, reason):
        if self.pending is not None:
            session = self.pending["session"]
            if not session.is_terminal:
                self.linked.manager.cancel(reason)
            self.pending = None

    def _current_result(self):
        """The planner's result for the plan on show (empty when there is none)."""
        if self.pending is None or self.pending["session"].current_plan is None:
            return {}
        return self.linked.bridge.results.get(self.pending["session"].current_plan.plan_id, {})

    def _user_of(self, session):
        r = self.linked.bridge.results.get(session.current_plan.plan_id) if session.current_plan else None
        return (r or {}).get("user") or (session.user_id or GUEST)

    def _plan(self, session):
        plan = session.current_plan
        r = self.linked.bridge.results.get(plan.plan_id, {})
        home = self.app.home
        if self.pending is not None:
            self.pending["actions"] = r.get("actions", [])
        actions = []
        for a in r.get("actions", []):
            dev = home.devices[a["device"]]
            actions.append({"text": home.describe_planned({**a, "confirm": False}), "confirm": bool(a.get("confirm")),
                            "warning": f"This will {a['action'].replace('_', ' ')} the {dev['name'].lower()}."
                            if a.get("confirm") else ""})
        return {"revision": plan.revision, "actions": actions, "problems": r.get("problems", []),
                "advice": [e.text for e in session.advice_history if e.source == "user"]}

    def _notices(self, session):
        """Module 5's messages since the page last asked."""
        seen = self.pending["seen"] if self.pending is not None else 0
        new = session.notices[seen:]
        if self.pending is not None:
            self.pending["seen"] = len(session.notices)
        return [n for n in new if not n.startswith("Interaction cancelled (you chose cancel)")]

    def _results(self, results):
        """Controller results for the page: which device, what happened, and the detail."""
        out, home = [], self.app.home
        for res in results or []:
            act = res.get("action") or {}
            dev = home.devices.get(act.get("device"), {})
            text = home.describe_planned({**act, "confirm": False}) if dev else ""
            out.append({"status": res["status"], "detail": res["detail"], "device": dev.get("name", ""),
                        "device_id": act.get("device"), "text": text})
        return out

    @staticmethod
    def _offer_view(pending):
        if not pending:
            return None
        offer = next((o for o in OFFERS if o["name"] == pending["name"]), {})
        return {"name": pending["name"], "prompt": offer.get("prompt", pending["question"]),
                "placeholder": offer.get("placeholder", "")}

    @staticmethod
    def _out(**kw):
        base = {"kind": None, "state": None, "user": GUEST, "message": "", "heard": None, "plan": None,
                "results": [], "problems": [], "notices": [], "learned": False, "offer": None,
                "say": "", "expects": None}
        base.update(kw)
        return base
