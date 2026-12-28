"""Module 8: attacks on PrivShield that need no cloud model, computed from the saved attack mixtures.

They check whether the real command can be singled out by its form alone:
  * longest:  pick the longest line;
  * style:    a small logistic-regression "style detector" over surface features only (length,
              punctuation, units, opening verb, vague words, "the" rate ...), trained on half the
              mixtures of a condition and tested on the other half, then the other way round
              (2-fold, by mixture). It picks the line it scores most likely to be real.
If either does clearly better than chance (1 in N+1), the decoys can be told apart by form,
whatever an AI attacker manages. NumPy only.
"""
import random
import re

import numpy as np

from . import stats

VERBS = ("adjust", "set", "turn", "dim", "play", "open", "close", "start", "make", "water", "lock",
         "prepare", "create", "increase", "activate", "switch")
VAGUE = re.compile(r"\b(comfortable|optimal|calming|cozy|cosy|relaxing|pleasant|soothing|ambiance|ambience|"
                   r"atmosphere|mood|perfect|ideal|suitable|gentle|soft|warm)\b", re.I)


def features(text):
    w, lw = text.split(), text.lower()
    f = [len(w), len(text), len(text) / max(1, len(w)), text.count(","), lw.count(" and "),
         bool(re.search(r"\d", text)), "percent" in lw, "degrees" in lw, lw.count(" the ") / max(1, len(w)),
         bool(re.search(r"\b(my|me|i|our)\b", lw)), len(VAGUE.findall(text)), lw.count(" to "),
         bool(re.search(r"[.!?]$", text)), sum(ch.isupper() for ch in text[1:])]
    f += [bool(w) and w[0].lower() == v for v in VERBS]
    return np.array(f, float)


def _fit(X, y, lam=1.0, iters=600, lr=0.3):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g / len(y) + lam * w / len(y))
        b -= lr * g.mean()
    return lambda Xn: ((Xn - mu) / sd) @ w + b


def longest_rule(rows):
    """How many mixtures the "pick the longest line" rule gets right."""
    return sum(max(r["lines"], key=lambda x: len(x[1]))[0] == r["real_id"] for r in rows)


def style_detector(rows, seed=0):
    """How many mixtures the 2-fold style detector gets right (needs at least 10 mixtures)."""
    if len(rows) < 10:
        return None
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    half, right = len(idx) // 2, 0
    for train, test in ((idx[:half], idx[half:]), (idx[half:], idx[:half])):
        X = np.array([features(t) for k in train for _, t in rows[k]["lines"]])
        y = np.array([float(i == rows[k]["real_id"]) for k in train for i, _ in rows[k]["lines"]])
        score = _fit(X, y)
        for k in test:
            lines = rows[k]["lines"]
            s = score(np.array([features(t) for _, t in lines]))
            right += lines[int(np.argmax(s))][0] == rows[k]["real_id"]
    return right


def simple_attacks(rows, n_decoys):
    """Success of each no-cloud attack on one condition's mixtures, with exact tests against chance."""
    n, chance = len(rows), 1 / (n_decoys + 1)
    out = {}
    for name, k in (("longest", longest_rule(rows)), ("style", style_detector(rows))):
        if k is None:
            continue
        r, lo, hi = stats.wilson(k, n)
        out[name] = {"rate": r, "ci95": [lo, hi], "k": k, "n": n, "p_above_chance": stats.binom_greater(k, n, chance)}
    out["full_stop"] = sum(t.rstrip().endswith((".", "!", "?")) for r in rows for i, t in r["lines"]
                           if i == r["real_id"]) / max(1, n)
    return out
