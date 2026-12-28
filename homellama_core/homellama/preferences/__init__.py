"""Module 7: User Preference Learning (one profile per user, plus the guest)."""
from .fields import FIELDS, canonical, field_values, set_field
from .offers import OFFERS, answer_offer, offer_for
from .store import BLANK_PROFILE, GUEST, GUEST_CANT_SAVE, PreferenceStore, preference_text, similarity, subject
