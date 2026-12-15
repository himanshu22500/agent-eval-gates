"""Statistics for repeated eval runs: pass@k, pass^k, spread, and the
one-sided Fisher exact test the gate uses to tell noise from regressions.

A case run ``n`` times with ``c`` passes is a small binomial sample. These
functions are exact: binomial coefficients are integers (``math.comb``) and
only the final division is floating point, so results do not depend on
summation order and need no SciPy.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence


def _check_counts(n: int, c: int, k: int) -> None:
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if not 0 <= c <= n:
        raise ValueError(f"passes must be between 0 and n={n}, got {c}")
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and n={n}, got {k}")


def pass_at_k(n: int, c: int, k: int) -> float:
    """The chance that at least one of ``k`` attempts passes (pass@k).

    The unbiased estimator from ``c`` passes in ``n`` attempts (Chen et al.,
    2021): ``1 - C(n - c, k) / C(n, k)``. With ``k == n`` it is 1 when any
    attempt passed, else 0.
    """
    _check_counts(n, c, k)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_all_k(n: int, c: int, k: int) -> float:
    """The chance that all ``k`` attempts pass (pass^k).

    The unbiased estimator from ``c`` passes in ``n`` attempts:
    ``C(c, k) / C(n, k)``. With ``k == n`` it is 1 when every attempt
    passed, else 0. pass^k falls as k grows for any case that is not
    perfectly reliable, which is what makes it a reliability measure.
    """
    _check_counts(n, c, k)
    return math.comb(c, k) / math.comb(n, k)


def mean_variance(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample variance (``n - 1`` denominator) of ``values``.

    One value has no spread to estimate: its variance is 0.
    """
    if not values:
        raise ValueError("mean_variance needs at least one value")
    mean = statistics.fmean(values)
    if len(values) == 1:
        return mean, 0.0
    return mean, statistics.variance(values, mean)


def fisher_greater(
    failures: int, attempts: int, baseline_failures: int, baseline_attempts: int
) -> float:
    """One-sided Fisher exact test: is the candidate's failure rate higher?

    The 2x2 table is (failed, passed) by (candidate, baseline). Under the null
    hypothesis that both fail with the same probability, and given the total
    number of failures ``F``, the candidate's failure count follows a
    hypergeometric distribution: ``attempts`` draws from
    ``attempts + baseline_attempts`` attempts of which ``F`` failed. The
    returned p-value is the probability of the candidate failing at least
    ``failures`` times by chance. A small value means the candidate is worse
    beyond what noise explains; ``1.0`` when the candidate never failed.

    The test conditions on both margins, so it is exact for any sample size
    and conservative for small ones: with 5 attempts on each side and a
    baseline that never failed, the candidate must fail 4 of 5 attempts for
    p <= 0.05.
    """
    if attempts < 1 or baseline_attempts < 1:
        raise ValueError("both runs need at least one attempt")
    if not 0 <= failures <= attempts:
        raise ValueError(f"failures must be between 0 and {attempts}, got {failures}")
    if not 0 <= baseline_failures <= baseline_attempts:
        raise ValueError(
            f"baseline failures must be between 0 and {baseline_attempts}, "
            f"got {baseline_failures}"
        )
    total = attempts + baseline_attempts
    total_failures = failures + baseline_failures
    upper = min(total_failures, attempts)
    tail = sum(
        math.comb(total_failures, x) * math.comb(total - total_failures, attempts - x)
        for x in range(failures, upper + 1)
    )
    return tail / math.comb(total, attempts)


def min_failures_flagged(attempts: int, alpha: float) -> int | None:
    """Fewest candidate failures that test significant against a clean baseline.

    Both runs make ``attempts`` attempts and the baseline passed every one.
    ``None`` when even failing every attempt is not significant at ``alpha``.
    Useful for choosing ``--repeats``: it is the test's resolution.
    """
    for failures in range(1, attempts + 1):
        if fisher_greater(failures, attempts, 0, attempts) <= alpha:
            return failures
    return None
