"""Module 7: preferences you can set directly (the page's preference form).

Each field is saved as an ordinary preference sentence, the same kind "remember that ..."
creates, so the planner uses it with no other changes. The sentences below are the ones the
real model was tested with (test_users.json). To add a field, add an entry:
  key, label, kind ("text" or "number"), unit, min/max for numbers, placeholder, hint,
  template   the preference sentence, with {value}
  subjects   what such a preference is about (see store.subject), any spelling
"""
import re

from .store import GUEST

FIELDS = [
    {"key": "playlist", "label": "Favourite playlist", "kind": "text", "placeholder": "Lo-fi Beats",
     "hint": '"Play some music" plays this', "template": "My favourite playlist is {value}",
     "subjects": {"my favourite playlist", "my favorite playlist"}},
    {"key": "ac", "label": "Usual AC temperature", "kind": "number", "unit": "°C", "min": 16, "max": 30,
     "placeholder": "22", "hint": '"Set the AC to my usual temperature"',
     "template": "I like the AC at {value} degrees", "subjects": {"i like the ac"}},
    {"key": "reading_light", "label": "Reading light", "kind": "number", "unit": "%", "min": 1, "max": 100,
     "placeholder": "20", "hint": '"I want to read in bed" sets the bed light to this',
     "template": "I like the bed light at {value}% when I read", "subjects": {"i like the bed light"}},
]
_BY_KEY = {f["key"]: f for f in FIELDS}


def _pattern(field):
    head, tail = field["template"].split("{value}")
    return re.compile("^" + re.escape(head) + r"(.+?)" + re.escape(tail) + "$", re.I)


def field_values(store, user_id):
    """Every field with this user's current value ("" when unset) and the sentence behind it."""
    from .store import subject
    prefs = store.load(user_id)["preferences"]
    out = []
    for f in FIELDS:
        current = next((p["text"] for p in prefs if subject(p["text"]) in f["subjects"]), None)
        value = ""
        if current:
            m = _pattern(f).match(current)
            value = m.group(1).strip() if m else current
        out.append({k: v for k, v in f.items() if k not in ("subjects", "template")} | {"value": value, "text": current})
    return out


def set_field(store, user_id, key, value):
    """Save a field (returns the sentence saved) or clear it with an empty value (returns None).
    Raises ValueError for an unknown field, a guest, or a number out of range."""
    if store.resolve(user_id) == GUEST:
        raise ValueError("The guest profile is read-only.")
    f = _BY_KEY.get(key)
    if f is None:
        raise ValueError(f"Unknown preference {key!r}.")
    value = str(value if value is not None else "").strip()
    if not value:
        store.remove_preferences_about(user_id, f["subjects"])
        return None
    if f["kind"] == "number":
        try:
            num = float(value.replace(",", "."))
        except ValueError:
            raise ValueError(f"{f['label']} needs a number.") from None
        if not f["min"] <= num <= f["max"]:
            raise ValueError(f"{f['label']} must be between {f['min']} and {f['max']}{f.get('unit', '')}.")
        value = str(int(num)) if num.is_integer() else str(num)
    elif len(value) > 100:
        raise ValueError(f"{f['label']} is too long (100 characters at most).")
    store.remove_preferences_about(user_id, f["subjects"])     # only once the new value is valid
    return store.add_preference(user_id, f["template"].format(value=value))


# How people say a field's name when they change it by voice ("change my usual AC temperature to 24").
_SPOKEN = [
    ("playlist", r"(?:favou?rite|usual|preferred|default) (?:music |song )?playlist"),
    ("ac", r"(?:usual|preferred|favou?rite|default) (?:ac|a\.c\.|air ?con(?:ditioning)?)(?: temperature| setting| temp)?"
           r"|(?:usual|preferred|favou?rite|default) temperature"),
    ("reading_light", r"(?:usual|preferred|favou?rite|default) (?:reading light|reading brightness|reading lamp)(?: level| brightness)?"),
]
_SPOKEN = [(key, re.compile(rf"^my ({pat}) is (.+)$", re.I)) for key, pat in _SPOKEN]


def canonical(text):
    """A spoken preference about one of the fields, in that field's own sentence, so it replaces
    the field's value: "My usual AC temperature is 24 degrees" -> "I like the AC at 24 degrees".
    Anything else (or a value the field can't take) comes back unchanged."""
    if not text:
        return text
    for key, pat in _SPOKEN:
        m = pat.match(text.strip().rstrip(".!"))
        if not m:
            continue
        f, value = _BY_KEY[key], m.group(2).strip()
        if f["kind"] == "number":
            num = re.match(r"^(\d+(?:[.,]\d+)?)\s*(?:%|percent|degrees?|°c?|c)?$", value, re.I)
            if not num:
                return text
            n = float(num.group(1).replace(",", "."))
            if not f["min"] <= n <= f["max"]:
                return text
            value = str(int(n)) if n.is_integer() else str(n)
        return f["template"].format(value=value)
    return text
