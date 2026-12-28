"""Statistics for repeated runs (pass@k, pass^k, spread, the Fisher test) and for
measuring a judge (Cohen's kappa, Wilson's interval)."""

from __future__ import annotations

import math

import pytest

from agent_eval_gates.evals.stats import (
    cohens_kappa,
    effective_sample_size,
    fisher_greater,
    mean_variance,
    min_failures_flagged,
    pass_all_k,
    pass_at_k,
    wilson_interval,
)


def test_pass_at_k_is_the_unbiased_estimator():
    # k == n: did any attempt pass?
    assert pass_at_k(5, 0, 5) == 0.0
    assert pass_at_k(5, 1, 5) == 1.0
    # k == 1 is the plain pass rate.
    assert pass_at_k(10, 5, 1) == pytest.approx(0.5)
    # 1 - C(3, 2) / C(5, 2) = 1 - 3/10
    assert pass_at_k(5, 2, 2) == pytest.approx(0.7)
    # Fewer failures than k: some draw of k must contain a pass.
    assert pass_at_k(10, 8, 3) == 1.0


def test_pass_all_k_is_the_unbiased_estimator():
    assert pass_all_k(5, 5, 5) == 1.0
    assert pass_all_k(5, 4, 5) == 0.0
    assert pass_all_k(10, 5, 1) == pytest.approx(0.5)
    # C(2, 2) / C(5, 2) = 1/10
    assert pass_all_k(5, 2, 2) == pytest.approx(0.1)
    # pass^k never exceeds pass@k, and they meet at k = 1.
    for c in range(6):
        for k in range(1, 6):
            assert pass_all_k(5, c, k) <= pass_at_k(5, c, k) + 1e-12
        assert pass_all_k(5, c, 1) == pytest.approx(pass_at_k(5, c, 1))


@pytest.mark.parametrize(
    ("n", "c", "k"), [(0, 0, 1), (5, 6, 1), (5, -1, 1), (5, 2, 0), (5, 2, 6)]
)
def test_counts_are_validated(n, c, k):
    with pytest.raises(ValueError):
        pass_at_k(n, c, k)
    with pytest.raises(ValueError):
        pass_all_k(n, c, k)


def test_mean_and_sample_variance():
    assert mean_variance([3.0]) == (3.0, 0.0)
    mean, variance = mean_variance([1.0, 2.0, 3.0, 4.0])
    assert mean == 2.5
    assert variance == pytest.approx(5 / 3)  # n - 1 denominator
    with pytest.raises(ValueError):
        mean_variance([])


def _hypergeometric_tail(failures, attempts, base_failures, base_attempts):
    """The same p-value written out term by term, for cross-checking."""
    n_total = attempts + base_attempts
    k_total = failures + base_failures
    terms = []
    for x in range(failures, min(k_total, attempts) + 1):
        terms.append(
            math.comb(k_total, x)
            * math.comb(n_total - k_total, attempts - x)
            / math.comb(n_total, attempts)
        )
    return sum(terms)


def test_fisher_greater_known_values():
    # Fisher's tea-tasting: all 4 of 4 right, p = 1/70.
    assert fisher_greater(4, 4, 0, 4) == pytest.approx(1 / 70)
    # Clean baseline of 5: the candidate fails 5, 4, 3 of 5.
    assert fisher_greater(5, 5, 0, 5) == pytest.approx(1 / 252)
    assert fisher_greater(4, 5, 0, 5) == pytest.approx(6 / 252)
    assert fisher_greater(3, 5, 0, 5) == pytest.approx(21 / 252)
    # Equal failure counts: half the mass is at or above the observation.
    assert fisher_greater(2, 5, 2, 5) == pytest.approx(0.738095, abs=1e-6)
    # Never failing is never evidence of a regression.
    assert fisher_greater(0, 5, 2, 5) == 1.0
    assert fisher_greater(0, 1, 0, 1) == 1.0
    # Unequal sample sizes, checked against the written-out sum.
    for args in [(3, 4, 1, 10), (7, 10, 2, 3), (1, 1, 0, 6), (2, 9, 4, 4)]:
        assert fisher_greater(*args) == pytest.approx(_hypergeometric_tail(*args))


def test_fisher_greater_is_monotone_in_the_candidate_failures():
    values = [fisher_greater(f, 8, 2, 8) for f in range(9)]
    assert values == sorted(values, reverse=True)
    assert values[0] == 1.0 and values[-1] < 0.01


@pytest.mark.parametrize(
    "args", [(0, 0, 0, 5), (0, 5, 0, 0), (6, 5, 0, 5), (0, 5, 6, 5), (-1, 5, 0, 5)]
)
def test_fisher_greater_validates_counts(args):
    with pytest.raises(ValueError):
        fisher_greater(*args)


def test_min_failures_flagged_is_the_tests_resolution():
    # Two attempts a side can't reach 5 %: even 2 of 2 failing gives p = 1/6.
    assert min_failures_flagged(2, 0.05) is None
    assert min_failures_flagged(3, 0.05) == 3  # p = 1/20, exactly alpha
    assert min_failures_flagged(5, 0.05) == 4
    assert min_failures_flagged(5, 0.10) == 3
    assert min_failures_flagged(10, 0.05) == 4


@pytest.mark.parametrize(
    ("alpha", "row"),
    [(0.05, [3, 4, 4, 4, 4, 4, 5]), (0.10, [3, 3, 3, 3, 3, 4, 4])],
)
def test_the_resolution_table_in_the_docs(alpha, row):
    # docs/architecture.md, "The test's resolution".
    attempts = [3, 4, 5, 6, 8, 10, 20]
    assert [min_failures_flagged(n, alpha) for n in attempts] == row


def test_a_weighted_kappa_is_the_kappa_of_repeated_items():
    # The unweighted cases are in test_benchmarks.py.
    human = ["pass", "pass", "fail", "fail"]
    judge = ["pass", "fail", "fail", "pass"]
    weights = [4, 1, 3, 2]
    repeated = [
        [x for x, w in zip(rater, weights, strict=True) for _ in range(w)]
        for rater in (human, judge)
    ]
    # p_o = 7/10, p_e = 0.5 * 0.6 + 0.5 * 0.4 = 0.5
    assert cohens_kappa(human, judge, weights=weights) == pytest.approx(0.4)
    assert cohens_kappa(*repeated) == pytest.approx(0.4)
    halves = [w / 2 for w in weights]  # only the proportions matter
    assert cohens_kappa(human, judge, weights=halves) == pytest.approx(0.4)
    assert cohens_kappa(["pass"] * 3, ["pass"] * 3, weights=[0.1, 0.2, 0.3]) is None


@pytest.mark.parametrize(("hits", "n"), [(81, 263), (15, 148), (1, 29), (5, 10)])
def test_wilson_interval_inverts_the_score_test(hits, n):
    # By definition: both ends are the true rates p at which the observed rate
    # is exactly z standard errors away, with the error taken at p.
    low, high = wilson_interval(hits / n, n)
    assert 0 < low < hits / n < high < 1
    for p in (low, high):
        z = abs(hits / n - p) / math.sqrt(p * (1 - p) / n)
        assert z == pytest.approx(1.959964, abs=1e-6)


def test_wilson_interval_is_not_empty_at_0_and_1():
    z2 = 1.959964**2
    low, high = wilson_interval(0.0, 20)
    assert low == pytest.approx(0, abs=1e-12)
    assert high == pytest.approx(z2 / (20 + z2), abs=1e-6)  # 16 %
    assert wilson_interval(1.0, 20) == pytest.approx((1 - high, 1.0))
    assert wilson_interval(0.0, 20, confidence=0.99)[1] > high


@pytest.mark.parametrize("args", [(1.1, 5), (-0.1, 5), (0.5, 0)])
def test_wilson_interval_validates(args):
    with pytest.raises(ValueError):
        wilson_interval(*args)


def test_effective_sample_size():
    assert effective_sample_size([3, 3, 3, 3]) == pytest.approx(4)
    # One label that stands for 97 of 100 cases is worth little more than one.
    assert effective_sample_size([97, 1, 1, 1]) == pytest.approx(10000 / 9412)


def _binomial(n, p):
    return [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


@pytest.mark.parametrize(
    ("all_near", "near", "all_clear", "clear"),
    # In the run and labelled: passes near the line, clear passes.
    [(8, 8, 140, 30), (20, 20, 500, 30), (40, 40, 200, 50), (20, 20, 60, 15)],
)
def test_wilson_on_the_effective_size_covers_a_weighted_rate(
    all_near, near, all_clear, clear
):
    """What `aeg review score` prints for false passes: over every outcome the
    labels can have, how often does the interval hold the true rate?"""
    w_near, w_clear = all_near / near, all_clear / clear
    size = effective_sample_size([w_near] * near + [w_clear] * clear)
    total = all_near + all_clear
    for p_near in (0.05, 0.2, 0.5):
        for p_clear in (0.005, 0.02, 0.05, 0.2):
            truth = (all_near * p_near + all_clear * p_clear) / total
            coverage = 0.0
            for x, px in enumerate(_binomial(near, p_near)):
                for y, py in enumerate(_binomial(clear, p_clear)):
                    low, high = wilson_interval(
                        (w_near * x + w_clear * y) / total, size
                    )
                    coverage += px * py * (low <= truth <= high)
            assert coverage > 0.92, (p_near, p_clear)


def test_the_label_count_table_in_the_docs():
    # docs/review.md, "How many labels": the upper end after 0, 1 and 3 failures.
    table = {
        10: (28, 40, 60),
        20: (16, 24, 36),
        30: (11, 17, 26),
        50: (7, 10, 16),
        100: (4, 5, 8),
        200: (2, 3, 4),
    }
    for n, row in table.items():
        ends = [wilson_interval(bad / n, n)[1] for bad in (0, 1, 3)]
        assert tuple(round(100 * end) for end in ends) == row
