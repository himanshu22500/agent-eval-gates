"""``aeg scenario``: run the reference agent once, or the whole reference scenario."""

from __future__ import annotations

import asyncio
import json
import shlex
import sys
from pathlib import Path
from typing import Annotated

import typer

from agent_eval_gates.config import get_settings

app = typer.Typer(no_args_is_help=True)

DEFAULT_MODEL = "claude-code:claude-opus-5-5"


@app.command("ask")
def ask(
    message: Annotated[str, typer.Argument(help="The customer's message.")],
    prompt: Annotated[
        str, typer.Option(help="Prompt version (v1, v2, v3) or a prompt file.")
    ] = "v1",
    model: Annotated[
        str | None,
        typer.Option(
            help="Agent model (default: AEG_AGENT_MODEL; 'scripted' is offline)."
        ),
    ] = None,
) -> None:
    """Answer one message with the reference agent; print the answer and trace id."""
    from agent_eval_gates.reference.agent import SupportAgent
    from agent_eval_gates.tracing import flush_tracing, setup_tracing

    settings = get_settings()
    setup_tracing(
        "support-agent",
        store=settings.trace_store,
        jsonl=settings.trace_jsonl,
        otlp_endpoint=settings.otlp_endpoint or None,
        capture_content=settings.capture_content,
    )

    async def go() -> tuple[str, str]:
        async with SupportAgent(prompt, model=model) as agent:
            return await agent.run(message)

    try:
        answer, trace_id = asyncio.run(go())
    finally:
        flush_tracing()
    typer.echo(json.dumps({"trace_id": trace_id, "answer": answer}))


@app.command("run")
def run(
    live: Annotated[
        bool,
        typer.Option(
            "--live",
            help="Use a real model for the agent, the judge and the fix proposal "
            "(default: the offline scripted model, no judge).",
        ),
    ] = False,
    workdir: Annotated[
        Path, typer.Option(help="Working directory; replaced on each run.")
    ] = Path(".aeg/scenario"),
    results: Annotated[
        Path | None, typer.Option(help="Write timings and outcomes as JSON here.")
    ] = None,
    concurrency: Annotated[int, typer.Option(min=1, help="Eval cases at once.")] = 4,
    repeats: Annotated[
        int,
        typer.Option(
            min=1,
            help="Run every eval case N times (`aeg eval run --repeats`), so "
            "the gate tells flaky cases from regressions.",
        ),
    ] = 1,
    model: Annotated[
        str, typer.Option(help="Agent and fix model (--live).")
    ] = DEFAULT_MODEL,
    judge_model: Annotated[
        str, typer.Option(help="Judge model (--live).")
    ] = DEFAULT_MODEL,
) -> None:
    """Prompt regression → gate blocks → fix loop → gate passes, timed."""
    from agent_eval_gates.reference.scenario import Scenario, write_result

    scenario = Scenario(
        workdir,
        live=live,
        model=model,
        judge_model=judge_model,
        concurrency=concurrency,
        repeats=repeats,
    )
    result = scenario.execute()
    typer.echo(f"total {result.total_s:.2f}s; workdir {result.workdir}")
    if results is not None:
        command = "aeg scenario " + " ".join(shlex.quote(a) for a in sys.argv[2:])
        path = write_result(
            result,
            results,
            command=command,
            params={
                "live": live,
                "concurrency": concurrency,
                "model": model if live else "scripted",
                "judge_model": judge_model if live else None,
                **({"repeats": repeats} if repeats > 1 else {}),
            },
        )
        typer.echo(f"wrote {path}")
    if not result.ok:
        raise typer.Exit(1)
