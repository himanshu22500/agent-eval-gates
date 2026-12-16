"""`aeg gate`: compare an eval run with a baseline; exit 1 to block a merge.

The exit code is the contract CI relies on:

- ``0``: the gate passed.
- ``1``: the gate failed (a regression): the job fails and the merge is
  blocked. ``aeg gate baseline`` also exits 1 when it refuses a run.
- ``2``: a usage error (a missing or unreadable report or config), so a broken
  pipeline is never mistaken for a regression, or for a pass.

A missing *baseline* file is not an error: the first pull request that adopts
the gate has none yet. The gate then checks absolute thresholds only and says
so, in its output and in the PR comment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agent_eval_gates.evals.models import RunReport
from agent_eval_gates.gate.compare import GateResult, evaluate, pass_counts
from agent_eval_gates.gate.config import GateConfig
from agent_eval_gates.gate.report import (
    dataset_arg,
    fix_command,
    format_delta,
    format_metric,
    format_p,
    repeat_summary,
    to_json,
    to_markdown,
)

app = typer.Typer(no_args_is_help=True)

EXIT_FAILED = 1
EXIT_USAGE = 2

_ICON = {"pass": "[green]pass[/green]", "fail": "[red]FAIL[/red]", "skip": "skip"}


def _out() -> Console:
    # soft_wrap: commands and trace ids must stay copy-pasteable on one line.
    return Console(highlight=False, soft_wrap=True)


def _err() -> Console:
    return Console(stderr=True, highlight=False, soft_wrap=True)


def _usage_error(message: str) -> NoReturn:
    _err().print(f"[red]error:[/red] {escape(message)}")
    raise typer.Exit(EXIT_USAGE)


def _load_report(path: Path, what: str) -> RunReport:
    if not path.is_file():
        _usage_error(f"{what} {path} not found")
    try:
        return RunReport.load(path)
    except (ValueError, OSError) as exc:  # ValidationError is a ValueError
        _usage_error(f"{what} {path} is not a run report: {exc}")


def _load_config(path: Path | None) -> GateConfig:
    if path is None:
        return GateConfig.default()
    if not path.is_file():
        _usage_error(f"gate config {path} not found")
    try:
        return GateConfig.load(path)
    except (ValueError, OSError) as exc:
        _usage_error(f"gate config {path} is invalid: {exc}")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _print_result(
    result: GateResult, current: RunReport, dataset: str, console: Console
) -> None:
    agent = current.agent + (
        f"@{current.agent_version}" if current.agent_version else ""
    )
    now = format_metric("pass_rate", result.metrics.get("pass_rate"))
    if result.has_baseline:
        before = format_metric("pass_rate", result.baseline_metrics.get("pass_rate"))
        rate = f"pass rate {before} → {now}"
    else:
        rate = f"pass rate {now} (no baseline)"
    verdict = (
        "[bold green]Eval gate passed[/bold green]"
        if result.passed
        else "[bold red]Eval gate failed[/bold red]"
    )
    k = current.attempts_per_case
    attempts = f" × {k} attempts" if k > 1 else ""
    console.print(
        f"{verdict}  {escape(current.dataset)} · {escape(agent)} · "
        f"{len(current.cases)} cases{attempts} · {rate}"
    )
    repeats = repeat_summary(result, current)
    if repeats:
        console.print(escape(repeats))
    if result.checks:
        table = Table(show_edge=False, pad_edge=False)
        # Metric names must stay whole; the other columns may wrap.
        widest = max(len(c.name) for c in result.checks)
        table.add_column("metric", no_wrap=True, min_width=widest)
        for column in ("baseline", "current", "Δ", "rule", "status"):
            table.add_column(column)
        for check in result.checks:
            status = _ICON[check.status]
            if check.reason:
                status += f" {escape(check.reason)}"
            table.add_row(
                escape(check.name),
                format_metric(check.name, check.baseline),
                format_metric(check.name, check.current),
                format_delta(check.name, check.baseline, check.current),
                escape(check.rule),
                status,
            )
        console.print(table)
    for line in result.blocking:
        console.print(f"[red]blocking:[/red] {escape(line.replace('`', ''))}")
    for note in result.notes:
        console.print(f"note: {escape(note.replace('`', ''))}")
    for outcome in result.new_failures:
        scorers = ", ".join(c.scorer for c in outcome.failed_checks) or "failed"
        if outcome.p_value is not None:
            scorers = (
                f"{pass_counts(outcome)} passed, p {format_p(outcome.p_value)}; "
                + scorers
            )
        console.print(
            f"[red]newly failing[/red] {escape(outcome.case_id)} ({escape(scorers)})"
        )
        if outcome.trace_id:
            console.print(f"  next: {escape(fix_command(outcome.trace_id, dataset))}")
    for outcome in result.new_cases_failing:
        scorers = ", ".join(c.scorer for c in outcome.failed_checks) or "failed"
        console.print(
            f"[red]new case failing[/red] {escape(outcome.case_id)} ({escape(scorers)})"
        )
    for outcome in result.flaky:
        label = "flaky" if outcome.change == "flaky" else "newly flaky"
        p_value = format_p(outcome.p_value) if outcome.p_value is not None else "-"
        console.print(
            f"[yellow]{label}[/yellow] {escape(outcome.case_id)} "
            f"({escape(pass_counts(outcome))} passed, p {p_value})"
        )
    for outcome in result.fixed:
        console.print(f"[green]fixed[/green] {escape(outcome.case_id)}")


@app.command("run")
def run(
    report: Annotated[
        Path, typer.Option("--report", help="The eval run to gate (JSON).")
    ],
    baseline: Annotated[
        Path | None,
        typer.Option(
            "--baseline",
            help="The baseline run. If the file is missing, only absolute "
            "thresholds are checked.",
        ),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option(
            "--config", help="Gate config (YAML). Default: pass_rate may not drop."
        ),
    ] = None,
    markdown: Annotated[
        Path | None, typer.Option("--markdown", help="Write the PR comment here.")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Write the full result as JSON.")
    ] = None,
    dataset: Annotated[
        str | None,
        typer.Option(
            "--dataset", help="Dataset path, used only in the printed fix commands."
        ),
    ] = None,
) -> None:
    """Gate a run against a baseline. Exits 1 when the gate fails."""
    current = _load_report(report, "report")
    gate_config = _load_config(config)
    base: RunReport | None = None
    missing_baseline = baseline is not None and not baseline.exists()
    if baseline is not None and not missing_baseline:
        base = _load_report(baseline, "baseline")

    result = evaluate(current, base, gate_config)
    if missing_baseline:
        message = (
            f"Baseline `{baseline}` not found: this is a first run, or the "
            "baseline was removed."
        )
        result.notes.insert(0, message)
        _err().print(f"[yellow]warning:[/yellow] {escape(message.replace('`', ''))}")

    if markdown is not None:
        _write(markdown, to_markdown(result, current, base, dataset_path=dataset))
    if json_out is not None:
        _write(json_out, to_json(result))

    console = _out()
    _print_result(result, current, dataset_arg(current, dataset), console)
    for path in (markdown, json_out):
        if path is not None:
            console.print(f"wrote {escape(str(path))}")
    if not result.passed:
        raise typer.Exit(EXIT_FAILED)


@app.command("baseline")
def promote(
    report: Annotated[
        Path, typer.Option("--report", help="The run to promote to the baseline.")
    ],
    out: Annotated[
        Path, typer.Option("--out", help="Where the baseline lives.")
    ] = Path("evals/baseline.json"),
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Promote even a run with errored cases or no cases."
        ),
    ] = False,
) -> None:
    """Promote a run to the baseline future runs are gated against.

    A run where cases errored is refused: its crashes would become the
    expected behaviour, so the same crash later would not count as a new
    failure. Commit the baseline file with the change that produced it.
    """
    current = _load_report(report, "report")
    errored = [
        c.case_id
        for c in current.cases
        if any(a.run.error is not None for a in c.all_attempts)
    ]
    error_rate = current.metrics.get("error_rate", 0.0)
    if not force:
        if not current.cases:
            _err().print(
                "[red]refusing:[/red] the run has no cases (pass --force to "
                "promote it anyway)"
            )
            raise typer.Exit(EXIT_FAILED)
        if errored or error_rate > 0:
            listed = ", ".join(errored[:10]) + (" …" if len(errored) > 10 else "")
            _err().print(
                f"[red]refusing:[/red] error_rate is {error_rate:.1%}"
                + (f" ({escape(listed)})" if listed else "")
                + "; a baseline with errors makes those failures look expected. "
                "Fix the errors, or pass --force."
            )
            raise typer.Exit(EXIT_FAILED)
    current.save(out)
    agent = current.agent + (
        f"@{current.agent_version}" if current.agent_version else ""
    )
    rate = format_metric("pass_rate", current.metrics.get("pass_rate"))
    _out().print(
        f"baseline {escape(str(out))} ← run {escape(current.run_id)} "
        f"({escape(current.dataset)} · {escape(agent)} · {len(current.cases)} cases · "
        f"pass rate {rate}). Commit it with the change that produced it."
    )
