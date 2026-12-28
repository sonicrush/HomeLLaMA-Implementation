"""

Term paper: Section IV-E (user preference learning).

HomeLLaMA Module 7: user preferences, one profile per person plus a shared guest.

Who is speaking comes from Module 1 (voice recognition): a user id, or None for a
voice it doesn't recognise. None always means the guest profile.

A profile holds two things:
  preferences  what the user told the assistant to remember
               ("my favourite playlist is Lo-fi Beats", "I like the AC at 24 degrees")
  examples     plans the user accepted, with any corrections they gave on the way.
               When a similar command comes again, the closest past choices are shown
               to the model, so a correction made once is reused next time.

The guest is a blank, read-only profile: guests can use the home, but nothing they say
or accept is saved. Every registered user starts as a copy of that blank profile
(BLANK_PROFILE) and fills it in over time.

Profiles are JSON files in profiles/<user_id>.json. Nothing here calls a model or
the network, so it can be tested and reused by any module (Module 5 calls learn()
after an accepted plan).
"""

import copy
import json
import math
import re
from datetime import datetime
from pathlib import Path

GUEST = "guest"
GUEST_CANT_SAVE = ("Guests can't save preferences. Enroll your voice to get your own profile "
                   "(Module 1: python demos/mic_demo.py --enroll NAME), then say it again.")

# What every profile starts from, and what the guest always is. Shared house defaults would go here.
BLANK_PROFILE = {"preferences": [], "examples": [], "declined_offers": []}
_ID_OK = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_STOPWORDS = set("""
a an the to in on at of for and or but with from into onto by is are be am was were it its
this that these those me my mine i im i'm you your u can could would will please some any
just now up down make get set turn switch put let lets let's hey yo ok okay so there here
""".split())

_PREFERENCE_PATTERNS = [
    re.compile(r"^(?:please\s+)?remember(?:\s+that)?[\s,:]+(.+)$", re.I),
    re.compile(r"^(?:note that|fyi)[\s,:]+(.+)$", re.I),
    re.compile(r"^(my (?:favou?rite|usual|preferred) .+)$", re.I),
    re.compile(r"^(i (?:always |usually |really )?(?:like|prefer|love) .+)$", re.I),
]


# "change my favourite playlist to jazz" -> "My favourite playlist is jazz"
_CHANGE = re.compile(r"^(?:please\s+)?(?:change|set|update|switch|make)\s+my\s+"
                     r"((?:favou?rite|usual|preferred|default)\s+.+?)\s+(?:to|as|into)\s+(.+)$", re.I)


def preference_text(command):
    """The preference to save if the command is a 'remember this' statement, else None."""
    c = command.strip()
    c = re.sub(r"^(hey|hi|ok|okay|yo|so)\b[,!\s]*", "", c, flags=re.I)
    m = _CHANGE.match(c.rstrip(".!"))
    if m and m.group(2).strip():
        return f"My {m.group(1).strip()} is {m.group(2).strip()}"
    for pat in _PREFERENCE_PATTERNS:
        m = pat.match(c)
        if m:
            text = m.group(1).strip().rstrip(".!")
            if text:
                return text[0].upper() + text[1:]
    return None


def _tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in _STOPWORDS]


def similarity(a, b):
    """Cosine similarity of the two commands' content words (0 to 1)."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    ca, cb = {}, {}
    for w in ta:
        ca[w] = ca.get(w, 0) + 1
    for w in tb:
        cb[w] = cb.get(w, 0) + 1
    dot = sum(ca[w] * cb.get(w, 0) for w in ca)
    return dot / (math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values())))


def _now():
    return datetime.now().isoformat(timespec="seconds")


_SUBJECT_CUT = re.compile(r"\s(?:is|are|at|to|on|=)\s")


def subject(text):
    """What a preference is about: "My favourite playlist is X" -> "my favourite playlist",
    "I like the AC at 24 degrees" -> "i like the ac". None if it can't tell."""
    t = re.sub(r"\s+", " ", text.lower().strip())
    m = _SUBJECT_CUT.search(t)
    if not m:
        return None
    head = t[:m.start()].strip()
    return head if len(_tokens(head)) >= 1 and len(head.split()) >= 2 else None


class PreferenceStore:
    def __init__(self, folder="profiles", max_examples=200, max_preferences=50):
        self.folder = Path(folder)
        self.max_examples = max_examples
        self.max_preferences = max_preferences

    # -- users -------------------------------------------------------------------
    @staticmethod
    def resolve(user_id):
        """None or empty (an unrecognised voice) means the guest profile."""
        if user_id is None or str(user_id).strip() == "":
            return GUEST
        uid = str(user_id).strip()
        if not _ID_OK.match(uid):
            raise ValueError(f"user id {uid!r}: use letters, digits, _ or - only")
        return uid

    @staticmethod
    def is_guest(user_id):
        return PreferenceStore.resolve(user_id) == GUEST

    def _path(self, uid):
        return self.folder / f"{uid}.json"

    def list_users(self):
        """Registered users with a saved profile (the guest never has one)."""
        if not self.folder.exists():
            return []
        return sorted(p.stem for p in self.folder.glob("*.json") if p.stem != GUEST)

    def load(self, user_id):
        """The user's profile. The guest, and a user seen for the first time, get a fresh copy
        of BLANK_PROFILE (a guest.json left over from older versions is ignored)."""
        uid = self.resolve(user_id)
        p = self._path(uid)
        if uid != GUEST and p.exists():
            prof = json.loads(p.read_text(encoding="utf-8"))
            for key, value in BLANK_PROFILE.items():
                prof.setdefault(key, copy.deepcopy(value))
            return prof
        return {"user_id": uid, "registered": uid != GUEST, "created": _now(), **copy.deepcopy(BLANK_PROFILE)}

    def save(self, profile):
        if profile["user_id"] == GUEST:
            return False                     # the guest is read-only
        self.folder.mkdir(parents=True, exist_ok=True)
        p = self._path(profile["user_id"])
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        return True

    def exists(self, user_id):
        uid = self.resolve(user_id)
        return uid != GUEST and self._path(uid).exists()

    def create(self, user_id):
        """Register a new user with a fresh copy of the blank profile. Raises ValueError for the
        guest, a bad name, or a user who already exists."""
        uid = self.resolve(user_id)
        if uid == GUEST:
            raise ValueError("guest is reserved for unrecognised voices")
        if self.exists(uid):
            raise ValueError(f"{uid} already exists")
        self.save(self.load(uid))
        return uid

    def reset(self, user_id):
        p = self._path(self.resolve(user_id))
        if p.exists():
            p.unlink()

    # -- preferences ---------------------------------------------------------------
    def add_preference(self, user_id, text):
        """Save a preference. A newer one about the same subject replaces the older one.
        Returns the saved text, or None for the guest (nothing is saved)."""
        prof = self.load(user_id)
        if prof["user_id"] == GUEST:
            return None
        text = text.strip()
        subj = subject(text)
        prefs = [x for x in prof["preferences"]
                 if x["text"].lower() != text.lower() and (subj is None or subject(x["text"]) != subj)]
        prefs.append({"text": text, "time": _now()})
        prof["preferences"] = prefs[-self.max_preferences:]
        self.save(prof)
        return text

    def remove_preference(self, user_id, number):
        """Remove preference number `number` (1-based, as shown by describe())."""
        prof = self.load(user_id)
        if not 1 <= number <= len(prof["preferences"]):
            return None
        removed = prof["preferences"].pop(number - 1)
        self.save(prof)
        return removed["text"]

    def remove_preferences_about(self, user_id, subjects):
        """Remove every preference about one of these subjects. Returns how many."""
        prof = self.load(user_id)
        keep = [p for p in prof["preferences"] if subject(p["text"]) not in subjects]
        removed = len(prof["preferences"]) - len(keep)
        if removed:
            prof["preferences"] = keep
            self.save(prof)
        return removed

    def remove_example(self, user_id, number):
        """Forget learned plan number `number` (1-based, oldest first). Returns its command."""
        prof = self.load(user_id)
        if not 1 <= number <= len(prof["examples"]):
            return None
        removed = prof["examples"].pop(number - 1)
        self.save(prof)
        return removed["command"]

    def has_preference_about(self, user_id, subjects):
        """True if one of the user's preferences is about one of these subjects."""
        return any(subject(p["text"]) in subjects for p in self.load(user_id)["preferences"])

    def decline_offer(self, user_id, name):
        """Remember that the user said no to an offer (see offers.py), so it isn't asked again."""
        prof = self.load(user_id)
        if name not in prof["declined_offers"]:
            prof["declined_offers"].append(name)
        return self.save(prof)

    # -- learning from accepted plans -------------------------------------------------
    def learn(self, user_id, command, actions, advice=()):
        """Store an accepted plan. `actions` are dicts with device, action and maybe value."""
        clean = [{k: a[k] for k in ("device", "action", "value") if k in a} for a in actions]
        if not clean:
            return None
        prof = self.load(user_id)
        if prof["user_id"] == GUEST:
            return None                      # guests don't teach the assistant habits
        key = command.strip().lower()
        examples = [e for e in prof["examples"] if e["command"].strip().lower() != key]
        examples.append({"command": command.strip(), "actions": clean,
                         "advice": [a for a in advice if a], "time": _now()})
        prof["examples"] = examples[-self.max_examples:]
        self.save(prof)
        return examples[-1]

    def similar_examples(self, user_id, command, k=2, min_similarity=0.5):
        prof = self.load(user_id)
        scored = [(similarity(command, e["command"]), i, e) for i, e in enumerate(prof["examples"])]
        scored = [s for s in scored if s[0] >= min_similarity]
        scored.sort(key=lambda s: (s[0], len(s[2]["advice"]) > 0, s[1]), reverse=True)
        return [dict(e, similarity=round(sim, 2)) for sim, _, e in scored[:k]]

    # -- what the model sees ----------------------------------------------------------
    def prompt_section(self, user_id, command, max_prefs=8, examples=True):
        """Lines to add to the step 3 prompt, or "" when the profile has nothing useful."""
        prof = self.load(user_id)
        prefs = prof["preferences"]
        if len(prefs) > max_prefs:
            prefs = sorted(prefs, key=lambda p: similarity(command, p["text"]), reverse=True)[:max_prefs]
        lines = []
        if prefs:
            lines.append("This user's preferences:")
            lines += [f"- {p['text']}" for p in prefs]
        examples = self.similar_examples(user_id, command) if examples else []
        if examples:
            lines.append("This user's past choices for similar commands:")
            lines += [f'- "{e["command"]}" -> {json.dumps(e["actions"])}' for e in examples]
        return "\n".join(lines)

    def describe(self, user_id):
        prof = self.load(user_id)
        if prof["user_id"] == GUEST:
            return ("guest: a blank, read-only profile for every unrecognised voice.\n"
                    "  Nothing is saved for guests; enroll a voice to get a profile that learns.")
        out = [f"{prof['user_id']}: registered user"]
        if prof["preferences"]:
            out.append("  preferences:")
            out += [f"    {i}. {p['text']}" for i, p in enumerate(prof["preferences"], 1)]
        else:
            out.append("  preferences: (none yet)")
        out.append(f"  learned plans: {len(prof['examples'])}")
        for e in prof["examples"][-5:]:
            acts = ", ".join(f"{a['device']} {a['action']}" + (f" {a['value']}" if "value" in a else "")
                             for a in e["actions"])
            out.append(f'    "{e["command"]}" -> {acts}')
        return "\n".join(out)
