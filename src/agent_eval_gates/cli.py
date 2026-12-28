"""``aeg``: tracing, evals, release gates and the fix loop for LLM agents."""

from __future__ import annotations

import typer

from agent_eval_gates.evals.cli import app as eval_app
from agent_eval_gates.evals.review_cli import app as review_app
from agent_eval_gates.fixloop.cli import app as fix_app
from agent_eval_gates.gate.cli import app as gate_app
from agent_eval_gates.reference.cli import app as scenario_app
from agent_eval_gates.tracing.cli import app as traces_app

app = typer.Typer(
    no_args_is_help=True,
    help="Trace agents, score releases, and turn failing traces into tests.",
)
app.add_typer(traces_app, name="traces", help="List, show and serve stored traces.")
app.add_typer(
    eval_app, name="eval", help="Run a dataset against an agent; compare two runs."
)
app.add_typer(
    gate_app, name="gate", help="Compare a run with a baseline; exit 1 on regression."
)
app.add_typer(
    review_app,
    name="review",
    help="Have a person label judged cases; measure the judge against them.",
)
app.add_typer(fix_app, name="fix", help="Turn a failing trace into a regression case.")
app.add_typer(
    scenario_app,
    name="scenario",
    help="The reference agent: answer one message, or run the regression scenario.",
)


@app.callback()
def _main() -> None:
    """Load ``.env`` settings lazily; nothing to do here yet."""


if __name__ == "__main__":  # pragma: no cover
    app()
