"""A run report as Markdown: the summary, metrics, scorers and failing cases.

The output depends only on the report, so the same run always renders the
same text (useful in PR comments and diffs). Failing cases carry their trace
ids, which ``aeg traces show`` and ``aeg fix`` take directly. A run made with
``--repeats`` also shows pass@k and pass^k and lists its intermittent cases
with the spread of their latency and tool calls.
"""

from __future__ import annotations

import math

from agent_eval_gates.evals.models import CaseResult, RunReport

# Metrics shown first, in this order; per-scorer metrics get their own table.
_CORE_METRICS = (
    "n_cases",
    "pass_rate",
    "error_rate",
    "latency_p50_ms",
    "latency_p95_ms",
    "llm_calls_mean",
    "tool_calls_mean",
    "input_tokens_mean",
    "output_tokens_mean",
    "pass_at_k",
    "pass_all_k",
)


def _one_line(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _percent(value: float) -> str:
    return f"{value * 100:.1f} %"


def format_metric(name: str, value: float) -> str:
    if name.endswith("rate") or name in ("pass_at_k", "pass_all_k"):
        return _percent(value)
    if name.endswith("_ms"):
        return f"{value:,.1f} ms"
    if float(value).is_integer():
        return f"{int(value):,}"
    return f"{value:,.3f}"


def agent_label(report: RunReport) -> str:
    return (
        f"{report.agent}@{report.agent_version}"
        if report.agent_version
        else (report.agent)
    )


def attempts_per_case(report: RunReport) -> int:
    """How many times each case ran: 1 unless the run used ``--repeats``."""
    return max([report.repeats, *(c.n_attempts for c in report.cases)])


def repeat_counts(report: RunReport) -> tuple[int, int, int]:
    """Cases that passed every attempt, passed some, and passed none."""
    every = sum(c.passes == c.n_attempts for c in report.cases)
    none = sum(c.passes == 0 for c in report.cases)
    return every, len(report.cases) - every - none, none


def failed_check_names(case: CaseResult) -> list[str]:
    """Scorers that failed on any attempt, plus ``error`` if one errored."""
    names = {s.name for a in case.all_attempts for s in a.scores if not s.passed}
    if any(a.run.error is not None for a in case.all_attempts):
        names.add("error")
    return sorted(names)


def scorer_rows(report: RunReport) -> list[tuple[str, int, int, float]]:
    """``(scorer, scored, passed, mean value)`` by scorer name, over attempts."""
    totals: dict[str, list[float]] = {}
    for case in report.cases:
        for attempt in case.all_attempts:
            for score in attempt.scores:
                entry = totals.setdefault(score.name, [0, 0, 0.0])
                entry[0] += 1
                entry[1] += score.passed
                entry[2] += score.value
    return [
        (name, int(n), int(passed), total / n if n else 0.0)
        for name, (n, passed, total) in sorted(totals.items())
    ]


def _failing_case(case: CaseResult) -> list[str]:
    lines = [f"### `{case.case_id}`", ""]
    run = case.run
    facts = []
    if case.attempts:
        facts.append(f"passed {case.passes} of {case.n_attempts} attempts")
    if run.trace_id:
        facts.append(f"trace `{run.trace_id}`")
    if run.cached:
        facts.append("cached run")
    facts.append(f"{len(run.tool_calls)} tool calls")
    facts.append(f"{run.latency_ms:,.0f} ms")
    lines.append("- " + ", ".join(facts))
    for score in case.failed_scores:
        detail = f": {_one_line(score.detail)}" if score.detail else ""
        lines.append(f"- **{score.name}** ({score.value:.2f}){detail}")
    lines.append("")
    return lines


def _spread(case: CaseResult, name: str, unit: str = "") -> str:
    spread = case.stats.metrics.get(name) if case.stats else None
    if spread is None:
        return "-"
    sd = math.sqrt(spread.variance)
    return f"{spread.mean:,.1f} ± {sd:,.1f}{unit}"


def _intermittent_section(report: RunReport, k: int) -> list[str]:
    intermittent = [c for c in report.cases if c.intermittent]
    lines = ["", f"## Intermittent cases ({len(intermittent)})", ""]
    if not intermittent:
        return [*lines, f"None: every case passed all {k} attempts or none."]
    lines += [
        "Passed on some attempts and failed on others; ± is one standard "
        "deviation across attempts.",
        "",
        "| Case | Passed | Latency | Tool calls | Failed checks |",
        "|---|---:|---:|---:|---|",
    ]
    for case in intermittent:
        checks = ", ".join(failed_check_names(case))
        lines.append(
            f"| `{case.case_id}` | {case.passes}/{case.n_attempts} "
            f"| {_spread(case, 'latency_ms', ' ms')} "
            f"| {_spread(case, 'tool_calls')} | {checks} |"
        )
    return lines


def _summary_rows(report: RunReport) -> list[str]:
    n = len(report.cases)
    k = attempts_per_case(report)
    if k == 1:
        passed = sum(c.passed for c in report.cases)
        rate = passed / n if n else 0.0
        return [
            f"| Cases | {n} ({passed} passed, {n - passed} failed) |",
            f"| Pass rate | **{_percent(rate)}** |",
        ]
    every, some, none = repeat_counts(report)
    rows = [
        f"| Cases | {n}, {k} attempts each ({every} passed every attempt, "
        f"{some} intermittent, {none} failed every attempt) |",
        f"| Pass rate | **{_percent(report.metrics.get('pass_rate', 0.0))}** "
        "of attempts |",
    ]
    if "pass_at_k" in report.metrics:
        rows.append(
            f"| pass@{k} / pass^{k} | {_percent(report.metrics['pass_at_k'])} / "
            f"{_percent(report.metrics.get('pass_all_k', 0.0))} |"
        )
    return rows


def to_markdown(report: RunReport, *, max_failing: int = 50) -> str:
    n = len(report.cases)
    k = attempts_per_case(report)
    throughput = (
        f" ({n * k / report.duration_s:,.1f} {'cases' if k == 1 else 'attempts'}/s)"
        if report.duration_s > 0
        else ""
    )
    lines = [
        f"# Eval report: {report.dataset}",
        "",
        "| | |",
        "|---|---|",
        f"| Dataset | `{report.dataset}` |",
        f"| Agent | `{agent_label(report)}` |",
        f"| Run | `{report.run_id}` |",
        f"| Started | {report.started_at:%Y-%m-%d %H:%M:%S} UTC |",
        *_summary_rows(report),
        f"| Duration | {report.duration_s:,.2f} s{throughput} |",
        f"| Concurrency | {report.concurrency} |",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for name in _CORE_METRICS:
        if name in report.metrics:
            lines.append(f"| `{name}` | {format_metric(name, report.metrics[name])} |")
    rows = scorer_rows(report)
    if rows:
        lines += [
            "",
            "## Scorers",
            "",
            f"| Scorer | {'Cases' if k == 1 else 'Attempts'} | Passed | Pass rate "
            "| Mean |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, scored, ok, mean in rows:
            rate_text = _percent(ok / scored) if scored else "-"
            lines.append(f"| `{name}` | {scored} | {ok} | {rate_text} | {mean:.3f} |")
    if k > 1:
        lines += _intermittent_section(report, k)
    failing = report.failing
    lines += ["", f"## Failing cases ({len(failing)})", ""]
    if not failing:
        lines += ["None: every case passed.", ""]
    elif k > 1:
        lines += [
            "Every case that failed at least one attempt, shown by its first "
            "failing attempt.",
            "",
        ]
    for case in failing[:max_failing]:
        lines += _failing_case(case)
    if len(failing) > max_failing:
        lines += [f"... and {len(failing) - max_failing} more.", ""]
    return "\n".join(lines).rstrip() + "\n"
