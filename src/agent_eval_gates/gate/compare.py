"""Compare an eval run with a baseline and decide whether the merge may go in.

Two kinds of evidence block a merge:

1. **Metric rules** (``GateConfig.metrics``): absolute floors and ceilings,
   and tolerances relative to the baseline. LLM metrics are noisy, so "may
   not drop more than 5 points versus main" is the usual shape of a rule.
2. **Case flips**: a case that passed in the baseline and fails now, or a new
   case that fails. Aggregate metrics can hide a regression (one case breaks
   while another is fixed); per-case flips cannot.

Quarantined cases are reported but never block, and are left out of the
metrics the gate checks.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from agent_eval_gates.evals.models import CaseResult, RunReport, compute_metrics
from agent_eval_gates.gate.config import (
    SCHEMA_VERSION,
    GateConfig,
    MetricRule,
    format_number,
)

# Metrics are rounded to 6 places; equal values must not fail a 0.0 tolerance.
EPSILON = 1e-9

Status = Literal["pass", "fail", "skip"]


class MetricCheck(BaseModel):
    """One metric rule applied to one run."""

    name: str
    baseline: float | None = None
    current: float | None = None
    delta: float | None = None  # current - baseline
    rule: str
    status: Status
    reason: str = ""


class FailedCheck(BaseModel):
    """One scorer that failed on a case, with the scorer's explanation."""

    scorer: str
    detail: str = ""


Change = Literal[
    "new_failure",  # passed in the baseline, fails now
    "fixed",  # failed in the baseline, passes now
    "new_case_failing",  # not in the baseline, fails
    "new_case",  # not in the baseline, passes
    "still_failing",
    "unchanged",  # passed and still passes
    "failing",  # fails, and there is no baseline to compare with
    "passing",  # passes, and there is no baseline to compare with
]


class CaseOutcome(BaseModel):
    """One case of the current run, next to its baseline result."""

    case_id: str
    passed: bool
    # None: the case is not in the baseline, or there is no baseline.
    baseline_passed: bool | None = None
    change: Change
    trace_id: str | None = None
    baseline_trace_id: str | None = None
    failed_checks: list[FailedCheck] = Field(default_factory=list)
    error: str | None = None
    quarantined: bool = False


class GateResult(BaseModel):
    """The gate's verdict and everything the report needs to explain it."""

    schema_version: int = SCHEMA_VERSION
    passed: bool
    has_baseline: bool
    checks: list[MetricCheck] = Field(default_factory=list)
    new_failures: list[CaseOutcome] = Field(default_factory=list)
    fixed: list[CaseOutcome] = Field(default_factory=list)
    new_cases_failing: list[CaseOutcome] = Field(default_factory=list)
    still_failing: list[CaseOutcome] = Field(default_factory=list)
    removed_cases: list[str] = Field(default_factory=list)
    cases: list[CaseOutcome] = Field(default_factory=list)
    quarantined: list[str] = Field(default_factory=list)
    # One line per reason the gate failed; empty when it passed.
    blocking: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    # The metrics the rules were checked against (quarantined cases excluded).
    metrics: dict[str, float] = Field(default_factory=dict)
    baseline_metrics: dict[str, float] = Field(default_factory=dict)

    @property
    def failed_checks(self) -> list[MetricCheck]:
        return [c for c in self.checks if c.status == "fail"]

    @property
    def failing(self) -> list[CaseOutcome]:
        return [c for c in self.cases if not c.passed]


# --- metrics ------------------------------------------------------------------ #


def gate_metrics(report: RunReport, quarantine: set[str]) -> dict[str, float]:
    """The run's metrics as the gate sees them.

    The stored metrics are used as they are, unless quarantined cases ran:
    then every case-derived metric is recomputed without them, so a flaky
    case can't block through ``pass_rate``. Metrics the report carries that
    don't come from cases are kept. A report saved without metrics gets them
    computed from its cases.
    """
    metrics = dict(report.metrics)
    if not metrics and report.cases:
        metrics = compute_metrics(report.cases)
    if not any(c.case_id in quarantine for c in report.cases):
        return metrics
    for key in compute_metrics(report.cases):
        metrics.pop(key, None)
    metrics.update(
        compute_metrics([c for c in report.cases if c.case_id not in quarantine])
    )
    return metrics


def check_metric(
    name: str,
    rule: MetricRule,
    current: float | None,
    baseline: float | None,
    *,
    has_baseline: bool,
) -> MetricCheck:
    """Apply one rule. Fails if any threshold fails; skips if none could run."""
    delta = current - baseline if current is not None and baseline is not None else None
    check = MetricCheck(
        name=name,
        baseline=baseline,
        current=current,
        delta=delta,
        rule=rule.describe(),
        status="skip",
    )
    if current is None:
        if rule.optional:
            check.reason = "not in this run (optional)"
        else:
            check.status = "fail"
            check.reason = "missing from this run"
        return check

    failures: list[str] = []
    passes = 0
    skips: list[str] = []

    if rule.min is not None:
        if current < rule.min - EPSILON:
            failures.append(f"below min {format_number(rule.min)}")
        else:
            passes += 1
    if rule.max is not None:
        if current > rule.max + EPSILON:
            failures.append(f"above max {format_number(rule.max)}")
        else:
            passes += 1

    if rule.has_relative:
        if not has_baseline:
            skips.append("no baseline to compare with")
        elif baseline is None:
            skips.append("not in the baseline")
        else:
            change = current - baseline
            if rule.max_drop is not None:
                if -change > rule.max_drop + EPSILON:
                    failures.append(
                        f"dropped {format_number(round(-change, 6))} "
                        f"(max {format_number(rule.max_drop)})"
                    )
                else:
                    passes += 1
            if rule.max_increase is not None:
                if change > rule.max_increase + EPSILON:
                    failures.append(
                        f"rose {format_number(round(change, 6))} "
                        f"(max {format_number(rule.max_increase)})"
                    )
                else:
                    passes += 1
            if rule.max_increase_pct is not None:
                if baseline <= 0:
                    # A relative change from zero is undefined; an absolute
                    # `max_increase` is the rule for that case.
                    skips.append("baseline is 0, so a % change is undefined")
                else:
                    pct = change / baseline * 100
                    if pct > rule.max_increase_pct + EPSILON:
                        failures.append(
                            f"rose {pct:.1f}% "
                            f"(max {format_number(rule.max_increase_pct)}%)"
                        )
                    else:
                        passes += 1

    if failures:
        check.status = "fail"
        check.reason = "; ".join(failures)
    elif passes:
        check.status = "pass"
        check.reason = f"relative rules skipped: {'; '.join(skips)}" if skips else ""
    else:
        check.reason = "; ".join(skips)
    return check


# --- cases -------------------------------------------------------------------- #


def case_passed(result: CaseResult) -> bool:
    """Every scorer passed and the run didn't error.

    An errored run never counts as passing, even if no scorer ran: a crash
    must not slip through a gate because a ``no_error`` scorer was left out.
    """
    return result.passed and result.run.error is None


def failed_checks(result: CaseResult) -> list[FailedCheck]:
    checks = [FailedCheck(scorer=s.name, detail=s.detail) for s in result.failed_scores]
    if result.run.error is not None and not any(c.scorer == "no_error" for c in checks):
        checks.append(FailedCheck(scorer="error", detail=result.run.error))
    return checks


def _outcome(
    result: CaseResult,
    before: CaseResult | None,
    *,
    has_baseline: bool,
    quarantined: bool,
) -> CaseOutcome:
    passed = case_passed(result)
    baseline_passed = case_passed(before) if before is not None else None
    change: Change
    if not has_baseline:
        change = "passing" if passed else "failing"
    elif baseline_passed is None:
        change = "new_case" if passed else "new_case_failing"
    elif baseline_passed:
        change = "unchanged" if passed else "new_failure"
    else:
        change = "fixed" if passed else "still_failing"
    return CaseOutcome(
        case_id=result.case_id,
        passed=passed,
        baseline_passed=baseline_passed,
        change=change,
        trace_id=result.run.trace_id,
        baseline_trace_id=before.run.trace_id if before is not None else None,
        failed_checks=[] if passed else failed_checks(result),
        error=result.run.error,
        quarantined=quarantined,
    )


def _ids(outcomes: list[CaseOutcome]) -> str:
    return ", ".join(f"`{o.case_id}`" for o in outcomes)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def evaluate(
    current: RunReport, baseline: RunReport | None, config: GateConfig
) -> GateResult:
    """Check ``current`` against ``baseline`` under ``config``.

    Without a baseline only absolute thresholds apply: relative rules are
    skipped with a reason and case flips are not tracked (failing cases are
    still listed).
    """
    quarantine = set(config.quarantine)
    has_baseline = baseline is not None
    metrics = gate_metrics(current, quarantine)
    baseline_metrics = gate_metrics(baseline, quarantine) if baseline else {}

    checks = [
        check_metric(
            name,
            rule,
            metrics.get(name),
            baseline_metrics.get(name),
            has_baseline=has_baseline,
        )
        for name, rule in config.metrics.items()
    ]

    before: dict[str, CaseResult] = {}
    if baseline is not None:
        for result in baseline.cases:
            before.setdefault(result.case_id, result)
    outcomes = [
        _outcome(
            result,
            before.get(result.case_id),
            has_baseline=has_baseline,
            quarantined=result.case_id in quarantine,
        )
        for result in current.cases
    ]
    current_ids = {c.case_id for c in current.cases}
    removed = (
        [c.case_id for c in baseline.cases if c.case_id not in current_ids]
        if baseline
        else []
    )
    new_failures = [o for o in outcomes if o.change == "new_failure"]
    new_cases_failing = [o for o in outcomes if o.change == "new_case_failing"]

    blocking = [
        (
            f"`{c.name}` = {format_number(round(c.current, 4))}: {c.reason}"
            if c.current is not None
            else f"`{c.name}` {c.reason}"
        )
        + f" (rule: {c.rule})"
        for c in checks
        if c.status == "fail"
    ]
    if config.block_on_new_failures:
        regressed = [o for o in new_failures if not o.quarantined]
        if regressed:
            verb = "fails" if len(regressed) == 1 else "fail"
            blocking.append(
                f"{_plural(len(regressed), 'case')} that passed in the baseline "
                f"now {verb}: {_ids(regressed)}"
            )
        new_failing = [o for o in new_cases_failing if not o.quarantined]
        if new_failing:
            verb = "fails" if len(new_failing) == 1 else "fail"
            blocking.append(
                f"{_plural(len(new_failing), 'new case')} {verb}: {_ids(new_failing)}"
            )

    notes: list[str] = []
    if baseline is None:
        notes.append(
            "No baseline: only absolute thresholds were checked and case flips "
            "are not tracked. Promote a run with `aeg gate baseline`."
        )
    elif baseline.dataset != current.dataset:
        notes.append(
            f"The baseline ran on dataset `{baseline.dataset}`, this run on "
            f"`{current.dataset}`."
        )
    present_quarantine = sorted(quarantine & current_ids)
    if present_quarantine:
        notes.append(
            f"Quarantined (reported, never block, left out of metrics): "
            f"{', '.join(f'`{i}`' for i in present_quarantine)}."
        )
    stale = sorted(quarantine - current_ids)
    if stale:
        notes.append(
            f"Quarantined ids not in this run: {', '.join(f'`{i}`' for i in stale)}."
        )
    if removed:
        notes.append(
            f"{_plural(len(removed), 'baseline case')} not in this run: "
            f"{', '.join(f'`{i}`' for i in removed)}."
        )

    return GateResult(
        passed=not blocking,
        has_baseline=has_baseline,
        checks=checks,
        new_failures=new_failures,
        fixed=[o for o in outcomes if o.change == "fixed"],
        new_cases_failing=new_cases_failing,
        still_failing=[o for o in outcomes if o.change == "still_failing"],
        removed_cases=removed,
        cases=outcomes,
        quarantined=present_quarantine,
        blocking=blocking,
        notes=notes,
        metrics=metrics,
        baseline_metrics=baseline_metrics,
    )
