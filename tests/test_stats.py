"""Statistics for repeated runs: pass@k, pass^k, spread, the Fisher test."""

from __future__ import annotations

import math

import pytest

from agent_eval_gates.evals.stats import (
    fisher_greater,
    mean_variance,
    min_failures_flagged,
    pass_all_k,
    pass_at_k,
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
