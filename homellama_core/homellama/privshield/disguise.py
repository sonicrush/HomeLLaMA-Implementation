"""Module 6, steps 1 and 2 of the paper's PrivShield (section IV-C2, Fig. 7):

Term paper: Section IV-D (Fig. 5); the fix described in Section VI-C.

  1. rewrite the command: the local model removes personal details and filler, and folds in
     the user's corrections, so the wording can't give the user away;
  2. adversarial commands: N other commands hide the real one. They come from the decoy pool:
     training-set commands rewritten once by the same local model, so they read exactly like a
     rewritten real command (built once by build_decoys.py; decoys.txt until then). Optionally a
     few are written fresh by the local model and rewritten the same way.

Every line is then written the same way (tidy) before it is sent: in our evaluation (0.8.4) the real
command was the only line ending with a full stop and usually the longest, so a simple rule found it.

Code checks both: known names, emails and phone numbers are removed before and after the
model, and anything unusable falls back to simple rules or more ready-made decoys.
"""
import random
import re
from pathlib import Path

from ..config import DECOY_POOL
from ..preferences import similarity

REWRITE_SYSTEM = """You rewrite smart-home commands before they are sent to a cloud service.
Rules:
- Keep what the user wants the home to do: the devices, rooms, settings and numbers.
- Remove anything personal: names of people or pets, addresses, places outside the home, dates, health or family details, and who is speaking.
- Remove filler and chat words ("um", "please", "could you", "actually", "I think").
- If corrections follow the command, fold them into one instruction; the latest correction wins.
- Reply with only the rewritten command, as one short sentence."""

DECOY_SYSTEM = """You invent commands that people say to a smart home. Write exactly one command for each situation you are given, one per line, in the same order, with no numbering or quotes. Each command must be about its own situation, unlike the command you are told to avoid, and under 15 words."""

SCENARIOS = [
    "waking up in the morning", "cooking dinner", "a guest arriving", "watering the garden",
    "going to bed", "a movie night", "working from home", "leaving for a trip", "a hot afternoon",
    "a cold night", "cleaning the house", "a baby napping", "a birthday party", "reading a book",
    "doing laundry", "a rainy day", "exercising at home", "feeding a pet", "coming home late",
    "saving energy in the evening", "a dinner party", "studying for exams", "a lazy weekend",
    "a storm warning",
]

DECOY_FILE = Path(__file__).resolve().parent / "decoys.txt"      # ~1,000 ready-made commands
_FALLBACK = ["Set the thermostat to 21 degrees", "Start the robot vacuum in the hallway",
             "Water the front garden for ten minutes", "Play relaxing music in the bathroom",
             "Open the garage door", "Close all the curtains upstairs", "Turn on the porch light until midnight",
             "Start the washing machine on the quick cycle", "Turn the fan on in the study",
             "Run the dishwasher at night", "Turn on the heater in the nursery"]
_pool_cache = {}


DISGUISE_VERSION = 2   # 1 (up to 0.8.4): the real command could be spotted by its full stop, units and length


def tidy(text):
    """One way of writing every line that is sent, so punctuation and units can't single out the
    real command: no end punctuation, "30%" -> "30 percent", "72°F" -> "72 degrees", one space."""
    t = re.sub(r"\s+", " ", text or "").strip().strip("\"'“”")
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*(?:[CF](?![A-Za-z]))?", r"\1 degrees", t)
    t = re.sub(r"\s*°\s*[CF](?![A-Za-z])", " degrees", t)
    t = re.sub(r"\s+([,;:])", r"\1", t)
    t = t.rstrip(" .!?;:,")
    return t[:1].upper() + t[1:] if t else t


def mixture(real, fake, rng):
    """The lines sent to the cloud: real and decoys written the same way (tidy), shuffled, each
    with a random 3-digit ID. Returns ([(id, text)], the real command's ID)."""
    texts = [tidy(t) for t in fake] + [tidy(real)]
    ids = [str(i) for i in rng.sample(range(100, 1000), len(texts))]
    order = list(range(len(texts)))
    rng.shuffle(order)
    lines = [(ids[k], texts[i]) for k, i in enumerate(order)]
    real_id = ids[order.index(len(texts) - 1)]
    return lines, real_id


MATCHED_DECOY_FILE = Path(DECOY_POOL).expanduser()


def decoy_source():
    """Which decoys are used: ("matched", path) once the rewritten pool exists, else ("ready-made", path)."""
    f = MATCHED_DECOY_FILE
    try:
        if f.exists() and any(l.strip() and not l.startswith("#") for l in f.read_text(encoding="utf-8").splitlines()):
            return "matched", f
    except OSError:
        pass
    return "ready-made", DECOY_FILE


def pool_id(path=None):
    """A short fingerprint of the decoy pool in use (which file and its contents)."""
    import hashlib
    kind, f = decoy_source() if path is None else ("given", Path(path))
    try:
        digest = hashlib.sha1(Path(f).read_bytes()).hexdigest()[:12]
    except OSError:
        digest = "built-in"
    return f"{kind}:{digest}"


def build_matched_pool(stage, commands, size=1000, path=None, rng=None, out=print):
    """Rewrite `size` commands with the rewrite stage, exactly as a user's command is rewritten, and
    save them as the decoy pool. Commands should come from the training set, never from the test set."""
    import time
    rng = rng or random.Random(2026)
    path = Path(path or MATCHED_DECOY_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    seen, lines, t0 = set(), [], time.perf_counter()
    for k, c in enumerate(rng.sample(list(commands), min(len(commands), int(size * 1.15) + 20))):
        if len(lines) >= size:
            break
        text, by = rewrite(stage, c)
        text = tidy(text)
        key = text.lower()
        if by == "local model" and key not in seen and not re.search(r"[{}\[\]:]", text) and 3 <= len(text.split()) <= 30:
            seen.add(key)
            lines.append(text)
        if (k + 1) % 50 == 0:
            el = time.perf_counter() - t0
            out(f"  decoy pool: {len(lines)}/{size}  elapsed {el / 60:.1f} min, about {el / (k + 1) * (size - len(lines)) / 60:.1f} min left")
    tmp = path.with_suffix(".tmp")
    tmp.write_text("# PrivShield decoys: training commands rewritten by the local model (made by build_decoys).\n"
                   + "\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)
    _pool_cache.pop(path, None)
    return path, len(lines)


def load_decoys(path=None):
    """The decoys (one per line, # for comments): the rewritten pool once built, else decoys.txt;
    a short built-in list if neither can be read."""
    path = Path(path) if path is not None else decoy_source()[1]
    if path not in _pool_cache:
        try:
            lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
            _pool_cache[path] = [l for l in lines if l and not l.startswith("#")] or list(_FALLBACK)
        except OSError:
            _pool_cache[path] = list(_FALLBACK)
    return _pool_cache[path]


def vary(command, rng):
    """Change the numbers in a ready-made decoy, so the same line rarely appears twice."""
    def deg(m):
        n = int(m.group(1))
        return f"{rng.choice(range(150, 230, 10)) if n >= 100 else rng.randint(18, 27)} degrees"
    c = re.sub(r"\b(\d+) degrees\b", deg, command)
    c = re.sub(r"\b\d+ percent\b", lambda m: f"{rng.choice([10, 20, 25, 30, 40, 50, 60, 70, 80])} percent", c)
    return re.sub(r"\b\d+ minutes\b", lambda m: f"{rng.choice([5, 10, 15, 20, 30, 45])} minutes", c)

_FILLER = re.compile(r"\b(?:um+|uh+|er+|hmm+|please|could you|can you|would you|will you|kindly|actually|"
                     r"i think|i want you to|i'd like you to|hey|ok(?:ay)?|so)\b[,]?\s*", re.I)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_PHONE = re.compile(r"\+?\d[\d\s().-]{6,}\d")
_USER_ID = re.compile(r"\buser_\d+\b", re.I)
_MY_NAME = re.compile(r"\b(?:my name is|this is|i am|i'm)\s+[A-Z][a-z]+\b")


def scrub(text, private_terms=()):
    """Remove known private words (registered names), emails, phone numbers and user ids."""
    t = _MY_NAME.sub("", text or "")
    t = _EMAIL.sub("", t)
    t = _PHONE.sub(lambda m: "" if _is_phone(m.group()) else m.group(), t)
    t = _USER_ID.sub("", t)
    for term in sorted({p for p in private_terms if p and len(p) > 1}, key=len, reverse=True):
        t = re.sub(r"(?<!\w)" + re.escape(term) + r"(?:'s)?(?!\w)", "", t, flags=re.I)
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    return re.sub(r"\s{2,}", " ", t).strip(" ,;")


def leaks(text, private_terms=()):
    """The private items still in a text (an empty list when it is clean)."""
    found = [p for p in private_terms if p and len(p) > 1
             and re.search(r"(?<!\w)" + re.escape(p) + r"(?!\w)", text, flags=re.I)]
    found += _EMAIL.findall(text) + [m for m in _PHONE.findall(text) if _is_phone(m)] + _USER_ID.findall(text)
    return found


def rule_rewrite(command, corrections=(), private_terms=()):
    """The fallback rewrite: scrub, drop filler, add the latest correction."""
    t = scrub(command, private_terms)
    t = _FILLER.sub("", t).strip(" ,.!?") or t
    if corrections:
        c = _FILLER.sub("", scrub(corrections[-1], private_terms)).strip(" ,.!?")
        if c:
            t = f"{t}, but {c}"
    return t[:1].upper() + t[1:] if t else t


def rewrite(stage, command, corrections=(), private_terms=()):
    """(rewritten command, "local model" | "rules")."""
    if stage is not None:
        msg = f"Command: {scrub(command, private_terms)}"
        if corrections:
            msg += "\nCorrections, oldest first:\n" + "\n".join(f"- {scrub(c, private_terms)}" for c in corrections)
        try:
            out = _first_line(stage(msg))
        except Exception:
            out = ""
        out = re.sub(r"^(?:rewritten command|command|rewritten)\s*:\s*", "", out, flags=re.I).strip(" \"'")
        out = scrub(out, private_terms)
        if 2 <= len(out.split()) <= 30 and not re.search(r"[{}\[\]]", out):
            return out, "local model"
    return rule_rewrite(command, corrections, private_terms), "rules"


def decoys(stage, rewritten, n, private_terms=(), rng=None, live=0, pool=None, rewrite_stage=None):
    """(N decoy commands, how many the local model wrote). `live` of them are written fresh by the
    local model (skipped when there is no model) and, with rewrite_stage, rewritten the same way as
    the real command; the rest come from the decoy pool."""
    rng = rng or random.Random()
    picked, live = [], min(live, n) if stage is not None else 0
    if live:
        situations = rng.sample(SCENARIOS, live)
        msg = (f"Command to avoid: {rewritten}\nSituations:\n"
               + "\n".join(f"{i}. {s}" for i, s in enumerate(situations, 1)))
        try:
            lines = (stage(msg) or "").splitlines()
        except Exception:
            lines = []
        for line in lines:
            c = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", line).strip(" \"'")
            c = re.sub(r"^(?:situation\s*\d*|command)\s*:\s*", "", c, flags=re.I).rstrip(".!")
            if rewrite_stage is not None and c:
                c = rewrite(rewrite_stage, c)[0]                 # same writer as the real command
            c = tidy(c)
            if _usable(c, rewritten, picked, private_terms):
                picked.append(c)
            if len(picked) == live:
                break
    from_model = len(picked)
    ready = list(pool if pool is not None else load_decoys())
    matched = pool is None and decoy_source()[0] == "matched"
    for c in rng.sample(ready, min(len(ready), 4 * n + 20)):
        if len(picked) == n:
            break
        c = tidy(c if matched else vary(c, rng))         # rewritten commands keep their own numbers
        if _usable(c, rewritten, picked, private_terms):
            picked.append(c)
    if matched and len(picked) < n:                       # a tiny pool: never send fewer decoys than asked
        spare = load_decoys(DECOY_FILE)
        for c in rng.sample(spare, min(len(spare), 4 * n + 20)):
            if len(picked) == n:
                break
            c = tidy(vary(c, rng))
            if _usable(c, rewritten, picked, private_terms):
                picked.append(c)
    return picked, from_model


def _usable(c, real, others, private_terms):
    words = c.split()
    return (3 <= len(words) <= 30 and not re.search(r"[{}\[\]:]", c)
            and similarity(c, real) < 0.5 and all(similarity(c, o) < 0.6 for o in others)
            and not leaks(c, private_terms))


def _is_phone(s):
    return sum(ch.isdigit() for ch in s) >= 7


def _first_line(text):
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""
