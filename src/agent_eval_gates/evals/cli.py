"""`aeg eval`: run a dataset against an agent, and compare two runs pairwise.

Exit codes:

- ``0``: the run finished and its reports were written, *even when cases
  failed*. Whether a run is good enough is the gate's decision
  (``aeg gate run``), so a failing case never breaks the pipeline here.
- ``2``: a usage error: an unreadable or unsupported dataset or report, an
  agent spec that doesn't import, an unknown judge model, or an agent that
  failed to start.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer
import yaml
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agent_eval_gates.config import get_settings
from agent_eval_gates.evals.cache import KVCache
from agent_eval_gates.evals.models import Dataset, RunReport
from agent_eval_gates.evals.pairwise import PairwiseJudge, compare_reports
from agent_eval_gates.evals.pairwise import to_markdown as pairwise_markdown
from agent_eval_gates.evals.report import (
    agent_label,
    attempts_per_case,
    failed_check_names,
    repeat_counts,
    scorer_rows,
    to_markdown,
)
from agent_eval_gates.evals.runner import (
    EvalRunner,
    agent_version_of,
    load_agent,
    run_with_agent,
)
from agent_eval_gates.evals.scorers import default_scorers
from agent_eval_gates.llm.base import get_provider
from agent_eval_gates.tracing.sdk import flush_tracing, setup_tracing

app = typer.Typer(no_args_is_help=True)

EXIT_USAGE = 2
MAX_FAILING_SHOWN = 20


def _out() -> Console:
    # soft_wrap: case ids and trace ids must stay copy-pasteable on one line.
    return Console(highlight=False, soft_wrap=True)


def _usage_error(message: str) -> NoReturn:
    Console(stderr=True, highlight=False, soft_wrap=True).print(
        f"[red]error:[/red] {escape(message)}"
    )
    raise typer.Exit(EXIT_USAGE)


def _load_dataset(path: Path) -> Dataset:
    try:
        return Dataset.load(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        # pydantic's ValidationError is a ValueError: unknown fields, duplicate
        # ids and unsupported schema versions all land here.
        _usage_error(f"can't read dataset {path}: {exc}")


def _load_report(path: Path) -> RunReport:
    try:
        return RunReport.load(path)
    except (OSError, ValueError) as exc:
        _usage_error(f"can't read report {path}: {exc}")


def _provider(model: str) -> Any:
    try:
        return get_provider(model)
    except ValueError as exc:
        _usage_error(f"judge model: {exc}")


def _headline(report: RunReport) -> str:
    n = len(report.cases)
    k = attempts_per_case(report)
    passed = sum(c.passed for c in report.cases)
    colour = "green" if passed == n else "yellow" if passed else "red"
    if k == 1:
        rate = passed / n * 100 if n else 0.0
        return f"[{colour}]{passed}/{n} passed ({rate:.1f} %)[/{colour}]"
    metrics = report.metrics
    every, some, none = repeat_counts(report)
    return (
        f"{n} cases x {k} attempts, [{colour}]pass rate "
        f"{metrics.get('pass_rate', 0.0) * 100:.1f} % of attempts[/{colour}], "
        f"pass@{k} {metrics.get('pass_at_k', 0.0) * 100:.1f} %, "
        f"pass^{k} {metrics.get('pass_all_k', 0.0) * 100:.1f} % "
        f"({every} passed every attempt, {some} intermittent, "
        f"{none} failed every attempt)"
    )


def _print_summary(report: RunReport, paths: list[Path]) -> None:
    out = _out()
    repeated = attempts_per_case(report) > 1
    out.print(
        f"[bold]{escape(agent_label(report))}[/bold] on "
        f"[bold]{escape(report.dataset)}[/bold]: {_headline(report)} "
        f"in {report.duration_s:.2f} s, run [cyan]{escape(report.run_id)}[/cyan]"
    )
    rows = scorer_rows(report)
    if rows:
        table = Table(title="Scorers", title_justify="left")
        unit = "attempts" if repeated else "cases"
        for column in ("scorer", unit, "passed", "pass rate", "mean"):
            table.add_column(column, justify="left" if column == "scorer" else "right")
        for name, scored, ok, mean in rows:
            table.add_row(
                escape(name), str(scored), str(ok), f"{ok / scored:.1%}", f"{mean:.3f}"
            )
        out.print(table)
    failing = report.failing
    if failing:
        table = Table(title=f"Failing cases ({len(failing)})", title_justify="left")
        table.add_column("case")
        if repeated:
            table.add_column("passed", justify="right")
        table.add_column("failed checks")
        table.add_column("trace", no_wrap=True)
        for case in failing[:MAX_FAILING_SHOWN]:
            checks = "\n".join(
                f"{s.name}: {s.detail}" if s.detail else s.name
                for s in case.failed_scores
            )
            if repeated:
                # The shown attempt's details, then every scorer that failed.
                checks = checks or ", ".join(failed_check_names(case))
            cells = [escape(case.case_id)]
            if repeated:
                cells.append(f"{case.passes}/{case.n_attempts}")
            cells += [escape(checks), escape(case.run.trace_id or "-")]
            table.add_row(*cells)
        out.print(table)
        if len(failing) > MAX_FAILING_SHOWN:
            out.print(f"... and {len(failing) - MAX_FAILING_SHOWN} more in the report.")
    out.print("Report: " + ", ".join(escape(str(p)) for p in paths))


@app.command("run")
def run_command(
    dataset: Annotated[
        Path, typer.Option("--dataset", "-d", help="Dataset file (YAML or JSONL).")
    ],
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            "-a",
            help="The agent: 'package.module:attr' or 'path/to/file.py:attr'. "
            "An async context manager is entered and what it yields is run.",
        ),
    ],
    agent_version: Annotated[
        str,
        typer.Option(
            help="Version label (default: the agent's `version` attribute). "
            "Needed for --cache: a new version never reuses old runs."
        ),
    ] = "",
    agent_name: Annotated[
        str, typer.Option(help="Name in the report (default: the spec's attribute).")
    ] = "",
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Report JSON (for `aeg gate run`).")
    ] = Path("runs/report.json"),
    markdown: Annotated[
        Path | None,
        typer.Option(help="Report Markdown (default: --out with a .md suffix)."),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option(
            "--concurrency", "-c", min=1, help="Cases at once (default: settings)."
        ),
    ] = None,
    cache: Annotated[
        bool,
        typer.Option(
            "--cache/--no-cache",
            help="Reuse agent runs (needs a version) and judge verdicts.",
        ),
    ] = False,
    judge_model: Annotated[
        str | None,
        typer.Option(help="Judge for rubric cases (default: AEG_JUDGE_MODEL)."),
    ] = None,
    no_judge: Annotated[
        bool, typer.Option("--no-judge", help="Skip rubric (LLM judge) scoring.")
    ] = False,
    store: Annotated[
        str | None,
        typer.Option(
            help="Trace store, SQLite (default: AEG_TRACE_STORE); '' disables it."
        ),
    ] = None,
    timeout: Annotated[
        float | None, typer.Option(help="Per-case agent timeout, in seconds.")
    ] = None,
    repeats: Annotated[
        int,
        typer.Option(
            "--repeats",
            min=1,
            help="Run every case N times to measure flakiness: the report keeps "
            "every attempt, pass counts, pass@k and pass^k, and the gate can "
            "then tell flaky cases from regressions.",
        ),
    ] = 1,
) -> None:
    """Run every case of a dataset against an agent; write JSON + Markdown."""
    settings = get_settings()
    data = _load_dataset(dataset)
    try:
        obj = load_agent(agent)
    except Exception as exc:  # noqa: BLE001 - any import failure is a usage error
        _usage_error(f"can't load agent {agent!r}: {type(exc).__name__}: {exc}")
    name = agent_name or agent.rpartition(":")[2]
    judge = None if no_judge else _provider(judge_model or settings.judge_model)
    store_path = (
        settings.trace_store if store is None else (Path(store) if store else None)
    )
    setup_tracing(
        name,
        store=store_path,
        jsonl=settings.trace_jsonl,
        otlp_endpoint=settings.otlp_endpoint or None,
        capture_content=settings.capture_content,
    )
    kv = KVCache(settings.cache_path) if cache else None
    runner = EvalRunner(
        default_scorers(judge, cache=kv),
        concurrency=concurrency or settings.concurrency,
        cache=kv,
        timeout_s=timeout,
        repeats=repeats,
    )

    async def run(entered: Any) -> RunReport:
        version = agent_version or agent_version_of(entered) or agent_version_of(obj)
        return await runner.run(data, entered, agent_name=name, agent_version=version)

    try:
        report = asyncio.run(run_with_agent(obj, run))
    except Exception as exc:  # noqa: BLE001 - e.g. the agent's MCP server didn't start
        _usage_error(f"the agent failed to start or stop: {type(exc).__name__}: {exc}")
    finally:
        flush_tracing()
        if kv is not None:
            kv.close()

    md_path = markdown or out.with_suffix(".md")
    report.save(out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(to_markdown(report), encoding="utf-8")
    _print_summary(report, [out, md_path])


@app.command("compare")
def compare_command(
    report_a: Annotated[Path, typer.Argument(help="Run A's report JSON (baseline).")],
    report_b: Annotated[Path, typer.Argument(help="Run B's report JSON (candidate).")],
    dataset: Annotated[
        Path, typer.Option("--dataset", "-d", help="The dataset both runs used.")
    ],
    rubric: Annotated[
        str | None, typer.Option(help="Rubric for cases that have none of their own.")
    ] = None,
    judge_model: Annotated[
        str | None, typer.Option(help="Judge model (default: AEG_JUDGE_MODEL).")
    ] = None,
    markdown: Annotated[
        Path | None, typer.Option(help="Write the comparison as Markdown here.")
    ] = None,
    out: Annotated[
        Path | None, typer.Option("--out", "-o", help="Write it as JSON here.")
    ] = None,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", "-c", min=1)
    ] = None,
    cache: Annotated[
        bool, typer.Option("--cache/--no-cache", help="Reuse pairwise verdicts.")
    ] = False,
) -> None:
    """Judge run B against run A, case by case, with both orders asked."""
    settings = get_settings()
    data = _load_dataset(dataset)
    a, b = _load_report(report_a), _load_report(report_b)
    provider = _provider(judge_model or settings.judge_model)
    kv = KVCache(settings.cache_path) if cache else None
    try:
        result = asyncio.run(
            compare_reports(
                data,
                a,
                b,
                PairwiseJudge(provider, cache=kv),
                rubric=rubric,
                concurrency=concurrency or settings.concurrency,
            )
        )
    finally:
        if kv is not None:
            kv.close()
    if markdown:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(pairwise_markdown(result), encoding="utf-8")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    console = _out()
    rate = f"{result.win_rate_b:.1%}" if result.judged else "n/a"
    console.print(
        f"[bold]B[/bold] {escape(result.agent_b)} vs [bold]A[/bold] "
        f"{escape(result.agent_a)} on {escape(result.dataset)}: "
        f"B wins {result.wins_b}, A wins {result.wins_a}, ties {result.ties} "
        f"(orders disagreed {result.position_bias}); B win rate [bold]{rate}[/bold]"
    )
    if result.errors or result.skipped:
        console.print(f"errors {result.errors}, skipped {result.skipped}")
