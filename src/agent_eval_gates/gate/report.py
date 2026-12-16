"""The gate's verdict as a PR comment (Markdown) and as JSON.

The Markdown is written for a reviewer skimming a pull request: the verdict
on the first line, why it failed right under it, then the metric table, the
cases that broke with the exact command that starts the fix loop, and every
case's status folded away in a ``<details>`` block. For runs made with
``--repeats`` it also shows pass@k and pass^k, each case's passed attempts in
both runs, and a section of flaky cases apart from the regressions. Output is
deterministic (no timestamps, stable ordering), so re-posting an unchanged
result leaves the comment unchanged.
"""

from __future__ import annotations

import re
import shlex

from agent_eval_gates.evals.models import RunReport
from agent_eval_gates.gate.compare import (
    CaseOutcome,
    GateResult,
    MetricCheck,
)
from agent_eval_gates.gate.config import format_number

DETAIL_CHARS = 300

_STATUS_ICON = {"pass": "✅", "fail": "❌", "skip": "⏭️"}
_CHANGE_LABEL = {
    "new_failure": "newly failing",
    "fixed": "fixed",
    "new_case_failing": "new, failing",
    "new_case": "new",
    "still_failing": "still failing",
    "unchanged": "",
    "failing": "failing",
    "passing": "",
    "flaky": "flaky",
    "newly_flaky": "newly flaky",
}


# --- formatting ---------------------------------------------------------------- #


def _trim(text: str) -> str:
    """``4.250`` → ``4.25``, ``+0.100`` → ``+0.1``, ``3.000`` → ``3``."""
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _is_rate(name: str) -> bool:
    return name.endswith("pass_rate") or name in (
        "error_rate",
        "pass_at_k",
        "pass_all_k",
    )


def format_p(value: float) -> str:
    """A p-value with two significant digits: ``0.024``, ``0.5``, ``1``."""
    return f"{value:.2g}"


def format_metric(name: str, value: float | None) -> str:
    if value is None:
        return "—"
    if _is_rate(name):
        return f"{value * 100:.1f}%"
    if name.endswith("_ms"):
        return f"{value:,.0f} ms"
    if name == "n_cases":
        return f"{value:.0f}"
    return _trim(f"{value:.3f}")


def format_delta(name: str, baseline: float | None, current: float | None) -> str:
    if baseline is None or current is None:
        return "—"
    delta = current - baseline
    if abs(delta) < 1e-9:
        return "0"
    if _is_rate(name):
        return f"{delta * 100:+.1f} pp"
    if name.endswith("_ms"):
        text = f"{delta:+,.0f} ms"
        if baseline > 0:
            text += f" ({delta / baseline * 100:+.1f}%)"
        return text
    return _trim(f"{delta:+.3f}")


def _cell(text: str) -> str:
    """Text safe inside a Markdown table cell."""
    return re.sub(r"\s+", " ", text).replace("|", "\\|").strip()


def _detail(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) > DETAIL_CHARS:
        text = text[: DETAIL_CHARS - 1] + "…"
    return text


def dataset_arg(current: RunReport, dataset_path: str | None) -> str:
    """The ``--dataset`` value for the fix command.

    The report's ``dataset`` may be a name rather than a path; it is used only
    when it looks like a dataset file, else a placeholder the reader fills in.
    """
    if dataset_path:
        return shlex.quote(dataset_path)
    if current.dataset.endswith((".yaml", ".yml", ".jsonl")):
        return shlex.quote(current.dataset)
    return "<path/to/dataset.yaml>"


def fix_command(trace_id: str, dataset: str) -> str:
    return f"aeg fix from-trace {trace_id} --dataset {dataset}"


# --- sections ------------------------------------------------------------------ #


def _change(result: GateResult, name: str, label: str) -> str:
    now = format_metric(name, result.metrics.get(name))
    if name not in result.baseline_metrics:
        return f"{label} {now}"
    before = format_metric(name, result.baseline_metrics.get(name))
    return f"{label} {before} → {now}"


def repeat_summary(result: GateResult, current: RunReport) -> str | None:
    """``pass@5 100.0% → 100.0% · pass^5 86.7% → 80.0%``, for repeated runs."""
    k = current.attempts_per_case
    if k == 1 or "pass_at_k" not in result.metrics:
        return None
    return (
        f"{_change(result, 'pass_at_k', f'pass@{k}')} · "
        f"{_change(result, 'pass_all_k', f'pass^{k}')}"
    )


def _summary_line(result: GateResult, current: RunReport) -> str:
    agent = current.agent + (
        f"@{current.agent_version}" if current.agent_version else ""
    )
    n = len(current.cases) or int(result.metrics.get("n_cases", 0))
    cases = f"{n} case" if n == 1 else f"{n} cases"
    k = current.attempts_per_case
    if k > 1:
        cases += f" × {k} attempts"
    now = format_metric("pass_rate", result.metrics.get("pass_rate"))
    if result.has_baseline:
        before = format_metric("pass_rate", result.baseline_metrics.get("pass_rate"))
        rate = f"pass rate {before} → {now}"
    else:
        rate = f"pass rate {now} (no baseline)"
    return f"**{current.dataset}** · `{agent}` · {cases} · {rate}"


def _metric_row(check: MetricCheck) -> str:
    icon = _STATUS_ICON[check.status]
    status = f"{icon} {_cell(check.reason)}" if check.reason else icon
    return (
        f"| `{check.name}` | {format_metric(check.name, check.baseline)} "
        f"| {format_metric(check.name, check.current)} "
        f"| {format_delta(check.name, check.baseline, check.current)} "
        f"| {_cell(check.rule)} | {status} |"
    )


def _metrics_section(result: GateResult) -> list[str]:
    lines = ["### Metrics", ""]
    if not result.checks:
        return [*lines, "No metric rules are configured.", ""]
    lines += [
        "| Metric | Baseline | Current | Δ | Rule | |",
        "|---|---:|---:|---:|---|---|",
        *(_metric_row(c) for c in result.checks),
        "",
    ]
    return lines


def _case_block(outcome: CaseOutcome, *, dataset: str, with_fix: bool) -> list[str]:
    title = f"#### `{outcome.case_id}`"
    if outcome.quarantined:
        title += " (quarantined: reported, does not block)"
    lines = [title, ""]
    if outcome.attempts > 1 or (outcome.baseline_attempts or 1) > 1:
        counts = f"- Passed {outcome.passes} of {outcome.attempts} attempts"
        if outcome.baseline_attempts is not None:
            counts += (
                f" (baseline: {outcome.baseline_passes} of {outcome.baseline_attempts})"
            )
        if outcome.p_value is not None:
            counts += f", p = {format_p(outcome.p_value)}"
        lines.append(counts)
    for check in outcome.failed_checks:
        detail = _detail(check.detail)
        lines.append(f"- ❌ **{check.scorer}**" + (f": {detail}" if detail else ""))
    if not outcome.failed_checks:
        lines.append("- ❌ failed (no scorer detail recorded)")
    if outcome.trace_id:
        trace = f"- Trace `{outcome.trace_id}`"
        if outcome.baseline_trace_id:
            trace += f" (baseline: `{outcome.baseline_trace_id}`)"
        lines.append(trace)
    lines.append("")
    if with_fix:
        if outcome.trace_id:
            lines += [
                "Turn the failing trace into a regression case and draft a fix:",
                "",
                "```bash",
                fix_command(outcome.trace_id, dataset),
                "```",
                "",
            ]
        else:
            lines += [
                "No trace id was recorded for this case; run the evals with "
                "tracing on to use `aeg fix from-trace`.",
                "",
            ]
    return lines


def _regressions_intro(result: GateResult) -> str:
    alpha = result.repeats.alpha
    tested = sum(o.significant(alpha) for o in result.new_failures)
    flipped = len(result.new_failures) - tested
    test = (
        "fail significantly more often than in the baseline (one-sided Fisher "
        f"exact test, p ≤ {format_number(alpha)}): regressions, not noise."
    )
    if not tested:
        return "These passed in the baseline and fail now."
    if not flipped:
        return f"These {test}"
    return f"These passed in the baseline and fail now, or {test}"


_FLAKY_KIND = {
    "flaky": "flaky: intermittent in the baseline too",
    "newly_flaky": "newly flaky: passed every attempt in the baseline",
}


def _flaky_section(result: GateResult) -> list[str]:
    rules = result.repeats
    alpha = format_number(rules.alpha)
    effect = (
        "They block the merge (`repeats.flaky: fail`)."
        if rules.flaky == "fail"
        else "They are reported and do not block (`repeats.flaky: warn`)."
    )
    lines = [
        f"### Flaky cases ({len(result.flaky)})",
        "",
        "These failed on some attempts, but not significantly more often than "
        f"in the baseline (one-sided Fisher exact test, α = {alpha}), so the "
        f"gate counts them as noise, not regressions. {effect}",
        "",
        "| Case | Baseline | Current | p | | Trace |",
        "|---|---:|---:|---:|---|---|",
    ]
    for case in result.flaky:
        kind = _FLAKY_KIND.get(case.change, case.change)
        if case.quarantined:
            kind += " (quarantined)"
        trace = f"`{case.trace_id[:8]}`" if case.trace_id else ""
        p_value = format_p(case.p_value) if case.p_value is not None else "—"
        lines.append(
            f"| `{_cell(case.case_id)}` | {case.baseline_passes}/"
            f"{case.baseline_attempts} | {case.passes}/{case.attempts} "
            f"| {p_value} | {kind} | {trace} |"
        )
    return [*lines, ""]


def _status(passed: bool | None, passes: int | None, attempts: int | None) -> str:
    """✅ / ❌, with the passed attempts when there were several."""
    if passed is None:
        return "—"
    icon = "✅" if passed else "❌"
    if attempts is not None and attempts > 1:
        return f"{icon} {passes}/{attempts}"
    return icon


def _cases_table(result: GateResult) -> list[str]:
    passing = sum(c.passed for c in result.cases)
    failing = len(result.cases) - passing
    lines = [
        f"<details><summary>All cases: {len(result.cases)} "
        f"({passing} passing, {failing} failing)</summary>",
        "",
    ]
    if result.cases:
        lines += [
            "| Case | Baseline | Current | Change | Trace |",
            "|---|:-:|:-:|---|---|",
        ]
        for case in result.cases:
            before = _status(
                case.baseline_passed, case.baseline_passes, case.baseline_attempts
            )
            now = _status(case.passed, case.passes, case.attempts)
            label = _CHANGE_LABEL[case.change]
            if case.quarantined:
                label = f"{label} (quarantined)".strip()
            trace = f"`{case.trace_id[:8]}`" if case.trace_id else ""
            lines.append(
                f"| `{_cell(case.case_id)}` | {before} | {now} | {label} | {trace} |"
            )
        lines.append("")
    if result.removed_cases:
        removed = ", ".join(f"`{i}`" for i in result.removed_cases)
        lines += [f"Not in this run (baseline only): {removed}", ""]
    lines += ["</details>", ""]
    return lines


def _other_metrics(result: GateResult) -> list[str]:
    checked = {c.name for c in result.checks}
    names = sorted((set(result.metrics) | set(result.baseline_metrics)) - checked)
    if not names:
        return []
    lines = [
        "<details><summary>Other metrics (not gated)</summary>",
        "",
        "| Metric | Baseline | Current | Δ |",
        "|---|---:|---:|---:|",
    ]
    for name in names:
        before = result.baseline_metrics.get(name)
        now = result.metrics.get(name)
        lines.append(
            f"| `{name}` | {format_metric(name, before)} | "
            f"{format_metric(name, now)} | {format_delta(name, before, now)} |"
        )
    return [*lines, "", "</details>", ""]


# --- public -------------------------------------------------------------------- #


def to_markdown(
    result: GateResult,
    current: RunReport,
    baseline: RunReport | None,
    *,
    dataset_path: str | None = None,
) -> str:
    """The PR comment. ``dataset_path`` goes into the printed fix commands."""
    dataset = dataset_arg(current, dataset_path)
    verdict = "✅ Eval gate passed" if result.passed else "❌ Eval gate failed"
    lines = [f"## {verdict}", "", _summary_line(result, current), ""]
    repeats = repeat_summary(result, current)
    if repeats:
        lines += [repeats, ""]

    if result.blocking:
        lines += ["**Blocking:**", "", *(f"- {b}" for b in result.blocking), ""]
    if result.notes:
        lines += ["**Notes:**", "", *(f"- {n}" for n in result.notes), ""]

    lines += _metrics_section(result)

    if result.new_failures:
        lines += [f"### Newly failing cases ({len(result.new_failures)})", ""]
        lines += [_regressions_intro(result), ""]
        for outcome in result.new_failures:
            lines += _case_block(outcome, dataset=dataset, with_fix=True)

    if result.new_cases_failing:
        lines += [f"### New cases failing ({len(result.new_cases_failing)})", ""]
        lines.append(
            "These are not in the baseline. A regression case added by "
            "`aeg fix` fails until the fix lands; fix the agent, or quarantine "
            "the case in the gate config."
        )
        lines.append("")
        for outcome in result.new_cases_failing:
            lines += _case_block(outcome, dataset=dataset, with_fix=False)

    if not result.has_baseline and result.failing:
        lines += [f"### Failing cases ({len(result.failing)})", ""]
        for outcome in result.failing:
            lines += _case_block(outcome, dataset=dataset, with_fix=True)

    if result.flaky:
        lines += _flaky_section(result)

    if result.fixed:
        lines += [f"### Fixed since baseline ({len(result.fixed)})", ""]
        lines += [f"- `{o.case_id}`" for o in result.fixed]
        lines.append("")

    lines += _cases_table(result)
    lines += _other_metrics(result)

    footer = f"run `{current.run_id}`"
    if baseline is not None:
        footer += f" vs baseline `{baseline.run_id}`"
    lines.append(f"<sub>agent-eval-gates · {footer}</sub>")
    return "\n".join(lines) + "\n"


def to_json(result: GateResult) -> str:
    """The full result, versioned by ``schema_version``."""
    return result.model_dump_json(indent=2) + "\n"
