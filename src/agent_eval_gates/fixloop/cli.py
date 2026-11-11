"""`aeg fix`: turn a failing trace into a regression case (and a fix draft).

    aeg fix from-trace 4bf92f35 --dataset evals/datasets/support.yaml \\
        --expect-tool lookup_order --forbid-tool issue_refund \\
        --note "refunded without checking the order" --propose

Exit codes: ``0`` done, ``1`` a model call failed, ``2`` a usage error (no
such trace, no expectations, a duplicate case id...). Everything that can be
checked before a model call is checked first, so a typo never costs one.
"""

from __future__ import annotations

import asyncio
import re
import shlex
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer
import yaml
from rich.console import Console
from rich.markup import escape

from agent_eval_gates.config import get_settings
from agent_eval_gates.evals.models import Dataset, Expected
from agent_eval_gates.fixloop.infer import infer_expectations
from agent_eval_gates.fixloop.propose import propose_fix
from agent_eval_gates.fixloop.regression import (
    MissingInputError,
    add_to_dataset,
    build_regression_case,
    check_input,
    default_case_id,
    input_redactions,
    summarize_trace,
)
from agent_eval_gates.llm import get_provider
from agent_eval_gates.llm.base import BaseProvider, LLMError
from agent_eval_gates.tracing.store import TraceStore
from agent_eval_gates.tracing.tree import TraceDigest, digest

app = typer.Typer(no_args_is_help=True)

EXIT_MODEL = 1
EXIT_USAGE = 2

DATASET_SUFFIXES = (".yaml", ".yml", ".jsonl")


class ToolOrder(StrEnum):
    in_order = "in_order"
    exact = "exact"
    any_order = "any_order"


def _out() -> Console:
    # soft_wrap: commands and ids must stay copy-pasteable on one line.
    return Console(highlight=False, soft_wrap=True)


def _err() -> Console:
    return Console(stderr=True, highlight=False, soft_wrap=True)


def _usage_error(message: str) -> NoReturn:
    _err().print(f"[red]error:[/red] {escape(message)}")
    raise typer.Exit(EXIT_USAGE)


def _model_error(what: str, exc: Exception) -> NoReturn:
    _err().print(f"[red]error:[/red] {what} failed: {escape(str(exc))}")
    raise typer.Exit(EXIT_MODEL)


def _load_digest(store_path: Path, trace_id: str) -> TraceDigest:
    if not store_path.is_file():
        _usage_error(
            f"no trace store at {store_path} (pass --store, or set AEG_TRACE_STORE)"
        )
    store = TraceStore(store_path)
    try:
        spans = store.spans(trace_id)
    except KeyError as exc:
        _usage_error(str(exc.args[0]) if exc.args else str(exc))
    finally:
        store.close()
    return digest(spans)


def _yaml(data: object) -> str:
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=88)


def _safe_filename(case_id: str) -> str:
    return re.sub(r"[^\w.-]+", "_", case_id).strip("._") or "case"


@app.command("from-trace")
def from_trace(
    trace_id: Annotated[str, typer.Argument(help="Trace id, or a unique prefix.")],
    dataset: Annotated[
        Path,
        typer.Option(
            "--dataset",
            help="Dataset to add the case to (.yaml/.yml/.jsonl); created if missing.",
        ),
    ],
    store: Annotated[
        Path | None,
        typer.Option("--store", help="Trace store (default: AEG_TRACE_STORE)."),
    ] = None,
    case_id: Annotated[
        str | None,
        typer.Option("--case-id", help="Default: regression-<trace id[:8]>."),
    ] = None,
    expect_tool: Annotated[
        list[str] | None,
        typer.Option(
            "--expect-tool", help="A tool a correct run calls (repeat, in order)."
        ),
    ] = None,
    forbid_tool: Annotated[
        list[str] | None,
        typer.Option("--forbid-tool", help="A tool a correct run never calls."),
    ] = None,
    contains: Annotated[
        list[str] | None,
        typer.Option("--contains", help="Text the output must contain."),
    ] = None,
    not_contains: Annotated[
        list[str] | None,
        typer.Option("--not-contains", help="Text the output must not contain."),
    ] = None,
    rubric: Annotated[
        str | None, typer.Option("--rubric", help="A judge rubric for the answer.")
    ] = None,
    tool_order: Annotated[
        ToolOrder | None,
        typer.Option("--tool-order", help="How --expect-tool order is checked."),
    ] = None,
    note: Annotated[
        str | None,
        typer.Option(
            "--note", help="What went wrong, in a sentence (kept on the case)."
        ),
    ] = None,
    infer: Annotated[
        bool,
        typer.Option(
            "--infer", help="Ask the model for expectations from --note and the trace."
        ),
    ] = False,
    propose: Annotated[
        bool, typer.Option("--propose", help="Draft a fix proposal (Markdown).")
    ] = False,
    prompt_file: Annotated[
        Path | None,
        typer.Option("--prompt-file", help="The agent's prompt, to diff against."),
    ] = None,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Where fix proposals are written.")
    ] = Path("fixes"),
    model: Annotated[
        str | None,
        typer.Option(
            "--model", help="Model for --infer/--propose (default: AEG_FIX_MODEL)."
        ),
    ] = None,
    replace: Annotated[
        bool, typer.Option("--replace", help="Overwrite a case with the same id.")
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the case; change no files.")
    ] = False,
) -> None:
    """Build a regression case from a trace and add it to a dataset."""
    out = _out()
    settings = get_settings()

    # Everything checkable without a model call, first.
    if dataset.suffix not in DATASET_SUFFIXES:
        _usage_error(f"--dataset must be a {'/'.join(DATASET_SUFFIXES)} file")
    if prompt_file is not None and not prompt_file.is_file():
        _usage_error(f"prompt file {prompt_file} not found")
    if prompt_file is not None and not propose:
        _err().print(
            "[yellow]warning:[/yellow] --prompt-file is only used with --propose"
        )

    trace = _load_digest(store or settings.trace_store, trace_id)
    out.print("[bold]Trace[/bold]")
    out.print(summarize_trace(trace), markup=False)
    try:
        check_input(trace)
    except MissingInputError as exc:
        _usage_error(str(exc))
    redacted = input_redactions(trace)
    if redacted:
        _err().print(
            "[yellow]warning:[/yellow] the captured input was redacted "
            f"({escape(', '.join(redacted))}); the case replays the placeholders. "
            "Edit the input in the dataset if the failure depends on the real values."
        )

    existing: Dataset | None = None
    if dataset.exists():
        try:
            existing = Dataset.load(dataset)
        except (ValueError, OSError, yaml.YAMLError) as exc:
            _usage_error(f"dataset {dataset} can't be read: {exc}")
    new_id = case_id or default_case_id(trace)
    if existing and not replace and any(c.id == new_id for c in existing.cases):
        _usage_error(
            f"case {new_id!r} already exists in {dataset}; pass --replace to "
            "overwrite it, or --case-id to pick another id"
        )

    provider: BaseProvider | None = None

    def get_model() -> BaseProvider:
        nonlocal provider
        if provider is None:
            try:
                provider = get_provider(model or settings.fix_model)
            except ValueError as exc:
                _usage_error(str(exc))
        return provider

    explicit = any((expect_tool, forbid_tool, contains, not_contains, rubric))
    if not explicit and not infer:
        _usage_error(
            "a regression case must assert something: pass --expect-tool, "
            "--forbid-tool, --contains, --not-contains or --rubric, or --infer "
            "with a --note"
        )

    inferred: Expected | None = None
    if infer:
        try:
            inferred, rationale = asyncio.run(
                infer_expectations(trace, note=note, provider=get_model())
            )
        except LLMError as exc:
            _model_error("inferring expectations", exc)
        out.print("\n[bold]Inferred expectations[/bold]")
        if rationale:
            out.print(rationale, markup=False)
        proposal = inferred.model_dump(mode="json", exclude_defaults=True)
        out.print(_yaml(proposal) if proposal else "(none)", markup=False)

    try:
        case = build_regression_case(
            trace,
            case_id=new_id,
            expect_tools=expect_tool or (),
            forbid_tools=forbid_tool or (),
            must_contain=contains or (),
            must_not_contain=not_contains or (),
            rubric=rubric,
            tool_order=tool_order.value if tool_order else None,
            note=note,
            expected=inferred,
        )
    except ValueError as exc:
        _usage_error(str(exc))

    out.print("\n[bold]Regression case[/bold]")
    out.print(_yaml(case.model_dump(mode="json", exclude_defaults=True)), markup=False)

    if dry_run:
        out.print(f"dry run: {escape(str(dataset))} not changed")
    else:
        try:
            action = add_to_dataset(dataset, case, replace=replace)
        except (ValueError, OSError) as exc:
            _usage_error(f"couldn't add the case to {dataset}: {exc}")
        out.print(f"{action} case {escape(case.id)} in {escape(str(dataset))}")

    if propose:
        prompt_text = (
            prompt_file.read_text(encoding="utf-8") if prompt_file is not None else None
        )
        try:
            proposal_md = asyncio.run(
                propose_fix(
                    trace,
                    case,
                    provider=get_model(),
                    prompt_text=prompt_text,
                    note=note,
                    prompt_name=str(prompt_file) if prompt_file else "prompt.md",
                )
            )
        except LLMError as exc:
            _model_error("drafting the fix proposal", exc)
        if dry_run:
            out.print("\n[bold]Fix proposal[/bold] (dry run: not written)")
            out.print(proposal_md, markup=False)
        else:
            path = out_dir / f"{_safe_filename(case.id)}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(proposal_md, encoding="utf-8")
            out.print(
                f"fix proposal written to {escape(str(path))} (a draft: review it)"
            )

    data = shlex.quote(str(dataset))
    out.print(
        "\nnext: make the fix, then confirm it and catch anything it broke:\n"
        f"  aeg eval run --dataset {data} --agent <module:agent> "
        "--out runs/current.json && aeg gate run --report runs/current.json "
        f"--baseline evals/baseline.json --dataset {data}",
        markup=False,
    )
