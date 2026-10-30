"""A run report as Markdown: the summary, metrics, scorers and failing cases.

The output depends only on the report, so the same run always renders the
same text (useful in PR comments and diffs). Failing cases carry their trace
ids, which ``aeg traces show`` and ``aeg fix`` take directly.
"""

from __future__ import annotations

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
)


def _one_line(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _percent(value: float) -> str:
    return f"{value * 100:.1f} %"


def format_metric(name: str, value: float) -> str:
    if name.endswith("rate"):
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


def scorer_rows(report: RunReport) -> list[tuple[str, int, int, float]]:
    """``(scorer, cases scored, cases passed, mean value)``, by scorer name."""
    totals: dict[str, list[float]] = {}
    for case in report.cases:
        for score in case.scores:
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


def to_markdown(report: RunReport, *, max_failing: int = 50) -> str:
    n = len(report.cases)
    passed = sum(c.passed for c in report.cases)
    rate = passed / n if n else 0.0
    throughput = (
        f" ({n / report.duration_s:,.1f} cases/s)" if report.duration_s > 0 else ""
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
        f"| Cases | {n} ({passed} passed, {n - passed} failed) |",
        f"| Pass rate | **{_percent(rate)}** |",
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
            "| Scorer | Cases | Passed | Pass rate | Mean |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, scored, ok, mean in rows:
            rate_text = _percent(ok / scored) if scored else "-"
            lines.append(f"| `{name}` | {scored} | {ok} | {rate_text} | {mean:.3f} |")
    failing = report.failing
    lines += ["", f"## Failing cases ({len(failing)})", ""]
    if not failing:
        lines += ["None: every case passed.", ""]
    for case in failing[:max_failing]:
        lines += _failing_case(case)
    if len(failing) > max_failing:
        lines += [f"... and {len(failing) - max_failing} more.", ""]
    return "\n".join(lines).rstrip() + "\n"
