"""`aeg review`: have a person label judged cases, then measure the judge.

    aeg review export --report run.json --dataset support.yaml --out review.csv
    # a person fills in the label column: pass, fail or unsure
    aeg review score --labels review.csv --report run.json

Exit codes of ``score``, which CI can rely on:

- ``0``: enough labels, and kappa is at or above ``--min-kappa``.
- ``1``: kappa is below it, or nothing can be concluded: too few labels, or
  kappa is undefined. The output says which. A judge nobody could check is not
  a judge that passed.
- ``2``: a usage error, such as an unreadable file or a label that is not
  pass, fail or unsure.
"""

from __future__ import annotations

import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, NoReturn, TypeVar

import typer
import yaml
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from agent_eval_gates.evals.models import Dataset, RunReport
from agent_eval_gates.evals.review import (
    REASONS,
    ReviewKey,
    ReviewScore,
    build_review,
    key_path,
    read_labels,
    score_review,
    write_review,
)

app = typer.Typer(no_args_is_help=True)

EXIT_FAILED = 1
EXIT_USAGE = 2

T = TypeVar("T")


def _out() -> Console:
    # soft_wrap: commands and trace ids must stay copy-pasteable on one line.
    return Console(highlight=False, soft_wrap=True)


def _usage_error(message: str) -> NoReturn:
    Console(stderr=True, highlight=False, soft_wrap=True).print(
        f"[red]error:[/red] {escape(message)}"
    )
    raise typer.Exit(EXIT_USAGE)


def _load(what: str, path: Path, load: Callable[[Path], T]) -> T:
    try:
        return load(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        _usage_error(f"can't read {what} {path}: {exc}")


@app.command("export")
def export(
    report: Annotated[
        Path, typer.Option("--report", help="The judged eval run (JSON).")
    ],
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset",
            "-d",
            help="The dataset the run used: inputs and rubrics are not in the report.",
        ),
    ],
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Where to write the CSV to label.")
    ] = Path("review.csv"),
    sample: Annotated[
        int,
        typer.Option(
            "--sample",
            min=0,
            help="Clear passes to add at random. Without them the judge's false "
            "passes can't be found.",
        ),
    ] = 30,
    seed: Annotated[int, typer.Option("--seed", help="Seed of that draw.")] = 0,
) -> None:
    """Write the cases a person should label to a CSV, without the judge's verdict."""
    run = _load("report", report, RunReport.load)
    data = _load("dataset", dataset, Dataset.load)
    key_file = key_path(out)
    for path in (out, key_file):
        if path.exists():
            _usage_error(f"{path} exists and may hold labels: move it, or change --out")
    try:
        rows, key = build_review(run, data, sample=sample, seed=seed)
    except ValueError as exc:
        _usage_error(str(exc))
    out.parent.mkdir(parents=True, exist_ok=True)
    write_review(out, rows)
    key.save(key_file)

    console = _out()
    judged = sum(key.population.values())
    console.print(
        f"wrote {escape(str(out))}: {len(rows)} of {judged} judged cases to label"
    )
    picked = list(key.picked.values())
    for reason, size in key.population.items():
        how = f"drawn at random, seed {seed}" if reason == "clear_pass" else "all"
        console.print(f"  {picked.count(reason)} of {size} {REASONS[reason]} ({how})")
    if skipped := len(run.cases) - judged:
        console.print(f"  left out: {skipped} cases without a judge verdict")
    if run.attempts_per_case > 1:
        console.print("  repeated cases are shown by their first judged attempt")
    console.print(
        "The judge's verdict is not in the file, so it can't influence the reviewer."
    )
    console.print(
        f"wrote {escape(str(key_file))}: why each case was picked. It gives the "
        "verdicts away: don't send it to the reviewer, `score` needs it."
    )
    command = shlex.join(
        ["aeg", "review", "score", "--labels", str(out), "--report", str(report)]
    )
    console.print(f"next: fill in label (pass, fail, unsure), then {escape(command)}")


def _print_score(score: ReviewScore) -> None:
    console = _out()
    console.print(
        f"[bold]judge vs person[/bold]  {escape(score.dataset)} · "
        f"{escape(score.agent)} · run {escape(score.run_id)}"
    )
    labelled = ", ".join(
        f"{c.labelled} of {c.run} {REASONS[reason]}"
        for reason, c in score.coverage.items()
    )
    console.print(
        f"{score.labelled} labels: {labelled}; left out: {score.unsure} unsure, "
        f"{score.unlabelled} empty"
    )
    table = Table(show_edge=False, pad_edge=False)
    for column in ("labels in the file", "judge: pass", "judge: fail"):
        table.add_column(column, justify="left" if "file" in column else "right")
    for human, row in score.confusion.items():
        table.add_row(f"person: {human}", str(row["pass"]), str(row["fail"]))
    console.print(table)

    if score.agreement is not None:
        console.print(
            "Estimated for the whole run. The file holds every judge failure but only "
            "a sample of the clear passes, so each label is weighted by the number of "
            "cases it stands for."
        )
        same = score.confusion["pass"]["pass"] + score.confusion["fail"]["fail"]
        kappa = "undefined" if score.kappa is None else f"{score.kappa:.3f}"
        console.print(
            f"  agreement      {score.agreement:.1%} "
            f"(in the file: {same} of {score.labelled})"
        )
        console.print(f"  Cohen's kappa  {kappa}")
    if (false := score.false_passes) is not None:
        n = false.judge_passes
        console.print(
            f"  false passes   {false.rate:.1%} of the {n} cases the judge passed, "
            f"95% CI {false.low:.1%} to {false.high:.1%} "
            f"({false.low * n:.0f} to {false.high * n:.0f} cases)"
        )

    if score.disagreements:
        table = Table(
            title=f"Disagreements ({len(score.disagreements)})", title_justify="left"
        )
        for column in ("case", "person", "judge", "note"):
            table.add_column(column)
        table.add_column("trace", no_wrap=True)
        for d in score.disagreements:
            table.add_row(
                escape(d.case_id),
                d.human,
                escape(f"{d.judge}, {d.judge_detail}"),
                escape(d.note),
                escape(d.trace_id or "-"),
            )
        console.print(table)

    if score.outcome == "inconclusive":
        for why in score.inconclusive:
            console.print(f"[yellow]no conclusion:[/yellow] {escape(why)}")
    elif score.outcome == "fail":
        console.print(
            f"[bold red]The judge does not agree with the person enough[/bold red]: "
            f"kappa {score.kappa:.3f} is below {score.min_kappa:g}"
        )
    else:
        console.print(
            f"[bold green]The judge agrees with the person[/bold green]: "
            f"kappa {score.kappa:.3f}, at least {score.min_kappa:g} needed"
        )


@app.command("score")
def score(
    labels: Annotated[
        Path, typer.Option("--labels", help="The CSV with the label column filled in.")
    ],
    report: Annotated[
        Path, typer.Option("--report", help="The run it was exported from (JSON).")
    ],
    key: Annotated[
        Path | None,
        typer.Option(
            "--key", help="The key file (default: --labels with a .key.json suffix)."
        ),
    ] = None,
    min_kappa: Annotated[
        float,
        typer.Option("--min-kappa", min=-1, max=1, help="Exit 1 below this kappa."),
    ] = 0.6,
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Write the full result as JSON.")
    ] = None,
) -> None:
    """Measure the judge against the labels. Exits 1 unless it agrees enough."""
    run = _load("report", report, RunReport.load)
    key_file = key or key_path(labels)
    if not key_file.is_file():
        _usage_error(
            f"no key file at {key_file}: `aeg review export` wrote it next to the "
            "CSV; pass --key if either was moved or renamed"
        )
    review_key = _load("key file", key_file, ReviewKey.load)
    human = _load("labels", labels, lambda path: read_labels(path, review_key.picked))
    try:
        result = score_review(run, review_key, human, min_kappa=min_kappa)
    except ValueError as exc:
        _usage_error(str(exc))
    _print_score(result)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        _out().print(f"wrote {escape(str(json_out))}")
    if result.outcome != "pass":
        raise typer.Exit(EXIT_FAILED)
