"""Module 8: the statistics used in the evaluation, in plain Python (no SciPy needed on the Mac).

Term paper: Section VI-A (statistical methods).

  mean_ci            mean with a percentile-bootstrap 95% confidence interval
  paired_bootstrap   difference of two systems on the same items, with CI and two-sided p
  wilcoxon           Wilcoxon signed-rank test (normal approximation, tie and zero handling)
  mcnemar            exact McNemar test on paired right/wrong outcomes
  wilson             Wilson score interval for a proportion
  binom_greater      exact one-sided binomial test: is a rate above chance?
  holm               Holm-Bonferroni correction of several p-values
  cohen_kappa        agreement of two annotators on yes/no decisions
  describe           mean, sd, median, p95, min, max of a list (for latency)

Every resampling function takes a seed, so reported numbers can be reproduced exactly (with
NumPy installed, as it is alongside MLX, resampling uses NumPy's generator, which is much faster).
"""
import math
import random
import statistics


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def percentile(xs, q):
    """Linear-interpolated percentile, q in [0, 100]."""
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _boot_means(xs, n_boot, seed):
    """Sorted means of n_boot resamples (NumPy when available: same idea, much faster)."""
    try:
        import numpy as np
        a = np.asarray(xs, dtype=float)
        idx = np.random.default_rng(seed).integers(0, len(a), size=(n_boot, len(a)))
        return sorted(a[idx].mean(axis=1).tolist())
    except ImportError:
        rng, n = random.Random(seed), len(xs)
        return sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))


def mean_ci(xs, n_boot=10000, alpha=0.05, seed=0):
    """(mean, low, high): percentile bootstrap over items."""
    xs = list(xs)
    if not xs:
        return float("nan"), float("nan"), float("nan")
    boots = _boot_means(xs, n_boot, seed)
    return mean(xs), percentile(boots, 100 * alpha / 2), percentile(boots, 100 * (1 - alpha / 2))


def paired_bootstrap(a, b, n_boot=10000, alpha=0.05, seed=0):
    """Mean of a - b over the same items, its CI, and a two-sided bootstrap p-value."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be the same, non-zero length")
    d = [x - y for x, y in zip(a, b)]
    boots = _boot_means(d, n_boot, seed)
    m = mean(d)
    # p: how often the resampled mean falls on the other side of zero (doubled), floored at 1/n_boot
    other = sum(1 for x in boots if (x <= 0 if m > 0 else x >= 0))
    p = min(1.0, max(2 * other / n_boot, 1 / n_boot)) if m != 0 else 1.0
    return {"diff": m, "low": percentile(boots, 100 * alpha / 2),
            "high": percentile(boots, 100 * (1 - alpha / 2)), "p": p}


def _norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def wilcoxon(a, b):
    """Wilcoxon signed-rank test of a vs b (two-sided). Zero differences are dropped (Wilcox
    method); ties get average ranks with the variance corrected for them."""
    d = [x - y for x, y in zip(a, b) if abs(x - y) > 1e-12]
    n = len(d)
    if n == 0:
        return {"n": 0, "W": 0.0, "z": 0.0, "p": 1.0}
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks, i, ties = [0.0] * n, 0, []
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-12:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        ties.append(j - i + 1)
        i = j + 1
    w_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in ties) / 48
    if var <= 0:
        return {"n": n, "W": w_plus, "z": 0.0, "p": 1.0}
    z = (w_plus - mu - math.copysign(0.5, w_plus - mu)) / math.sqrt(var)   # continuity correction
    return {"n": n, "W": w_plus, "z": z, "p": min(1.0, 2 * _norm_sf(abs(z)))}


def _binom_pmf(k, n, p):
    return math.comb(n, k) * p ** k * (1 - p) ** (n - k)


def mcnemar(a_right, b_right):
    """Exact McNemar test: are systems a and b right on different numbers of items?"""
    b01 = sum(1 for x, y in zip(a_right, b_right) if x and not y)   # only a right
    b10 = sum(1 for x, y in zip(a_right, b_right) if y and not x)   # only b right
    n = b01 + b10
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p": 1.0}
    k = min(b01, b10)
    p = min(1.0, 2 * sum(_binom_pmf(i, n, 0.5) for i in range(k + 1)))
    return {"a_only": b01, "b_only": b10, "p": p}


def wilson(k, n, z=1.959964):
    """(rate, low, high) for k successes out of n."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def binom_greater(k, n, p0):
    """Exact one-sided p-value of seeing k or more successes out of n if the true rate were p0."""
    return min(1.0, sum(_binom_pmf(i, n, p0) for i in range(k, n + 1)))


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the original order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length lists of yes/no (or any category) decisions."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("need two equal, non-empty lists")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def describe(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": mean(xs), "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
            "median": percentile(xs, 50), "p95": percentile(xs, 95), "min": min(xs), "max": max(xs)}
