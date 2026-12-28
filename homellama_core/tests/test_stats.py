"""Module 8 statistics, checked against values computed by hand or by SciPy."""
import math

import pytest

from homellama.evaluation import stats


def test_mean_ci_is_reproducible_and_brackets_the_mean():
    xs = [0.1, 0.5, 0.9, 0.3, 0.7, 0.2, 0.8]
    m, lo, hi = stats.mean_ci(xs, n_boot=2000, seed=1)
    assert m == pytest.approx(0.5) and lo < m < hi and (lo, hi) == stats.mean_ci(xs, n_boot=2000, seed=1)[1:]
    assert math.isnan(stats.mean_ci([])[0])


def test_paired_bootstrap():
    a = [1.0] * 30 + [0.0] * 10
    b = [0.0] * 30 + [0.0] * 10
    r = stats.paired_bootstrap(a, b, n_boot=2000)
    assert r["diff"] == pytest.approx(0.75) and r["low"] > 0 and r["p"] < 0.01
    assert stats.paired_bootstrap([1, 0], [1, 0])["p"] == 1.0
    with pytest.raises(ValueError):
        stats.paired_bootstrap([1], [1, 2])


def test_wilcoxon_matches_scipy():
    # reference: scipy.stats.wilcoxon(a, b, correction=True, method="approx") -> p = 0.04401098401295143
    a = [1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30]
    b = [0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29]
    r = stats.wilcoxon(a, b)
    assert r["n"] == 9 and r["W"] == 40 and r["p"] == pytest.approx(0.04401098401295143, rel=1e-9)
    # with ties and zero differences (whole numbers, so ties are exact):
    # SciPy wilcoxon(zero_method="wilcox", correction=True, method="approx") -> p = 0.2531696586144826
    x = [2, 5, 4, 6, 6, 1, 0, 8, 3, 2, 10, 5, 8, 5, 6, 2, 6, 9, 5, 7, 7, 1, 8, 6, 3, 0, 9, 5, 7, 9, 7, 9, 4, 8, 4, 9, 9, 1, 1, 2]
    y = [10, 4, 6, 3, 5, 4, 4, 6, 6, 9, 7, 9, 9, 10, 7, 2, 9, 10, 9, 6, 7, 2, 8, 6, 3, 1, 9, 10, 1, 8, 4, 2, 3, 8, 9, 0, 6, 0, 7, 3]
    assert stats.wilcoxon(x, y)["p"] == pytest.approx(0.2531696586144826, rel=1e-9)
    assert stats.wilcoxon([1, 2], [1, 2])["p"] == 1.0


def test_mcnemar_wilson_binomial_holm_kappa():
    r = stats.mcnemar([1] * 10 + [0] * 2, [0] * 10 + [1] * 2)
    assert (r["a_only"], r["b_only"]) == (10, 2) and r["p"] == pytest.approx(0.03857421875)   # SciPy binomtest
    p, lo, hi = stats.wilson(8, 10)
    assert p == 0.8 and lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert stats.binom_greater(7, 10, 0.5) == pytest.approx(0.171875)
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert stats.cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) == pytest.approx(0.0)


def test_describe():
    d = stats.describe([1, 2, 3, 4, 100])
    assert d["median"] == 3 and d["max"] == 100 and d["p95"] == pytest.approx(80.8)
    assert stats.describe([]) == {"n": 0}


def test_user_study_analysis():
    from homellama.evaluation.userstudy import analyse
    rows = []
    for i in range(12):
        rows.append({"participant": f"p{i}", "system": "homellama", "plan_satisfaction": str(4 + i % 2),
                     "profile_correctness": "4", "personalization_fit": "5", "privacy_assurance": "5"})
        rows.append({"participant": f"p{i}", "system": "cloud", "plan_satisfaction": str(3 + i % 2),
                     "profile_correctness": "3", "personalization_fit": "3", "privacy_assurance": str(2 + i % 3)})
    res = analyse(rows)
    assert res["systems"]["homellama"]["personalization_fit"]["mean"] == 5.0
    c = {x["metric"]: x for x in res["comparisons"]}
    assert c["privacy_assurance"]["mean_diff"] > 0 and c["privacy_assurance"]["p_holm"] < 0.01
    with pytest.raises(ValueError, match="1-5"):
        analyse([{"participant": "p1", "system": "x", "plan_satisfaction": "7"}])
