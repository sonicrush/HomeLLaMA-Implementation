"""Module 7: offering to save a personal setting the first time a user needs it.

When a registered user's command used a generic default because they have no personal
setting for it yet, the assistant asks once ("Would you like to add a favourite playlist?").
An answer is saved as an ordinary preference, so the planner uses it from then on; pressing
Enter skips it and the question isn't asked again. Guests are never asked: their profile is
blank and read-only.

To add another personal setting, add an entry to OFFERS:
  name      a short name (also what is remembered when the user declines)
  subjects  what a matching preference is about (see store.subject), any spelling
  applies   (home, actions) -> True when the actions that just ran used the generic default
  question  what to ask; save_as turns the answer into the preference text; saved is the reply
  prompt, placeholder   the same question as the app page shows it
"""
from .store import GUEST


def _played_generic_music(home, actions):
    """A speaker that can play named playlists was just started without one."""
    for a in actions:
        dev = home.devices.get(a["device"], {})
        if dev.get("domain") == "media_player" and a["action"] == "play" and "play_playlist" in dev.get("actions", []):
            return True
    return False


OFFERS = [
    {"name": "favourite playlist",
     "subjects": {"my favourite playlist", "my favorite playlist"},
     "applies": _played_generic_music,
     "question": "That played generic music. Would you like to add a favourite playlist? "
                 "Type its name, or press Enter to skip: ",
     "prompt": "That played generic music. Add a favourite playlist, so \"play some music\" plays it next time?",
     "placeholder": "Playlist name",
     "save_as": "My favourite playlist is {answer}",
     "saved": 'Saved: from now on "play some music" plays {answer}. '
              '(Change it any time: "remember that my favourite playlist is ...")'},
]


def offer_for(store, home, user_id, actions):
    """The first offer worth asking this user after these actions ran, or None."""
    uid = store.resolve(user_id)
    if uid == GUEST or not actions:
        return None
    declined = store.load(uid).get("declined_offers", [])
    for offer in OFFERS:
        if offer["name"] in declined or store.has_preference_about(uid, offer["subjects"]):
            continue
        if offer["applies"](home, actions):
            return offer
    return None


def answer_offer(store, user_id, offer, answer):
    """Save the answer as a preference (returns the reply to show), or remember the 'no'."""
    answer = (answer or "").strip()
    if not answer:
        store.decline_offer(user_id, offer["name"])
        return None
    store.add_preference(user_id, offer["save_as"].format(answer=answer))
    return offer["saved"].format(answer=answer)
