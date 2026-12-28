"""Understanding a spoken answer to the home's question ("yes", "no", or a correction).

Speech recognition gives plain words, often without punctuation and in capitals, so this works
on lower-cased words only. Short answers are matched against the lists below; anything else is
a correction to the plan ("only the lamp at thirty percent"). "No" followed by more words is a
correction too ("no, make it thirty percent").
"""
import re

ACCEPT = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "alright", "all right", "correct", "right",
    "do it", "run it", "go", "go ahead", "please do", "yes please", "sounds good", "confirm", "confirmed",
    "yes do it", "yes run it", "yes go ahead", "sure go ahead", "yeah do it", "ok do it", "okay do it",
    "that's right", "that is right", "that's fine", "fine", "perfect", "great", "affirmative", "of course",
}
CANCEL = {
    "no", "nope", "nah", "cancel", "cancel it", "stop", "never mind", "nevermind", "forget it", "don't",
    "do not", "don't do it", "no thanks", "no thank you", "not now", "leave it", "abort", "skip", "skip it",
    "no don't", "dont", "no dont", "no cancel", "cancel that", "never mind that",
}
# "Reject" means: don't run this, ask a cloud model through PrivShield instead (Module 6).
REJECT = {"reject", "reject it", "ask the cloud", "try the cloud", "use the cloud", "cloud", "ask cloud",
          "the cloud", "ask gemini", "ask glm", "send it to the cloud", "check with the cloud"}
_CLOUD = re.compile(r"\b(?:ask|try|use|check with|send it to)\b.*\bcloud\b")
# A longer yes ("yes please go ahead and unlock it") is still a yes when every word is one of
# these. Longer answers also help the voice check, since short clips score lower.
_YES_WORDS = {
    "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "alright", "all", "right", "go", "ahead", "and",
    "do", "it", "that", "please", "run", "i", "confirm", "confirmed", "sounds", "good", "fine", "correct",
    "absolutely", "definitely", "thanks", "thank", "you", "that's", "is", "proceed", "now", "this",
}
_STRONG_YES = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "alright", "confirm", "confirmed",
               "proceed", "absolutely", "definitely"}
_DO_IT = re.compile(r"\b(?:unlock|open|lock|close|start|play|turn) it\b")
_FILLERS = re.compile(r"^(?:um+|uh+|er+|hmm+|well|so|oh|hey|please)\b\s*")


def normalise(text):
    t = re.sub(r"[^a-z0-9' %]+", " ", (text or "").lower())
    t = re.sub(r"\s+", " ", t).strip()
    while True:
        new = _FILLERS.sub("", t)
        if new == t:
            break
        t = new
    return re.sub(r"\s+(?:please|thanks|thank you)$", "", t).strip()


def classify_reply(text):
    """("accept" | "cancel" | "reject" | "correct" | "empty", the text to use)."""
    t = normalise(text)
    if not t:
        return "empty", ""
    if t in ACCEPT:
        return "accept", t
    if t in CANCEL:
        return "cancel", t
    if t in REJECT or _CLOUD.search(t):
        return "reject", t
    words = _DO_IT.sub("do it", t).split()
    if set(words) <= _YES_WORDS and (_STRONG_YES & set(words) or "go ahead" in t or "do it" in t):
        return "accept", t
    m = re.match(r"^(?:no|nope|nah)\b\s*(.*)$", t)
    if m and len(m.group(1).split()) >= 2:          # "no, make it thirty percent"
        return "correct", m.group(1)
    return "correct", (text or "").strip()


_NAME_PREFIXES = re.compile(
    r"^(?:yes\s+)?(?:it'?s|it is|call it|add|use|set it to|make it|my (?:favou?rite )?playlist is|"
    r"my favou?rite is|the playlist is|playlist)\s+", re.I)


def offer_answer(text):
    """A spoken answer to "would you like to add a favourite playlist?": (False, "") for no,
    or (True, the name)."""
    kind, t = classify_reply(text)
    if kind in ("empty", "accept"):                 # "yes" alone: still need the name
        return None, ""
    if kind == "cancel" or normalise(text) in {"no i'm good", "i'm good", "not really", "no not now"}:
        return False, ""
    name = _NAME_PREFIXES.sub("", (text or "").strip()).strip(" .!?")
    if name.isupper() or name.islower():
        name = name.title()
    return (True, name) if name else (None, "")
