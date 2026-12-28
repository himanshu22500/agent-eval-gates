"""A custom scorer: the answer must state what a tool returned.

``GroundedInTool`` checks that the agent's output repeats a field of a tool's
result, as the trace recorded it (``status`` from ``lookup_order``, say). It
catches an agent that called the right tool and then answered from memory.

A case opts in through its free-form ``metadata`` (``expected`` only accepts
the built-in checks):

    - id: a1-status
      input: {order_id: A1}
      metadata:
        grounded_in: {tool: lookup_order, field: status}

``aeg eval run`` always uses the built-in scorers, so a custom scorer runs
through the Python API: build an ``EvalRunner`` with ``scorers()`` and save
the report; ``aeg gate run`` gates it like any other.

    uv run python examples/extending/custom_scorer.py
"""

from __future__ import annotations

import asyncio
from typing import Any

from agent_eval_gates.evals.cache import KVCache
from agent_eval_gates.evals.models import AgentRun, Case, Dataset, RunReport, Score
from agent_eval_gates.evals.runner import EvalRunner
from agent_eval_gates.evals.scorers import Scorer, default_scorers
from agent_eval_gates.llm.base import BaseProvider
from agent_eval_gates.tracing import agent, tool


class GroundedInTool(Scorer):
    """The output repeats ``field`` of every ``tool`` result in the trace."""

    # The metric prefix: the report gets states_field.pass_rate and states_field.mean,
    # and a gate config can set rules on them.
    name = "states_field"

    def applies(self, case: Case) -> bool:
        return isinstance(case.metadata.get("grounded_in"), dict)

    async def score(self, case: Case, run: AgentRun) -> Score:
        spec = case.metadata["grounded_in"]
        tool_name, field = spec["tool"], spec["field"]
        # Tool results are content: they are in the trace only when content
        # capture is on (the default).
        values = [
            str(call.result[field])
            for call in run.tool_calls
            if call.name == tool_name
            and isinstance(call.result, dict)
            and field in call.result
        ]
        if not values:
            return self._result(
                0.0, False, f"no {tool_name} result with {field!r} in the trace"
            )
        text = run.output_text.casefold()
        missing = [value for value in values if value.casefold() not in text]
        if missing:
            share = (len(values) - len(missing)) / len(values)
            return self._result(share, False, f"output omits {field} {missing}")
        return self._result(1.0, True, f"output states {field} {values}")


def scorers(
    judge: BaseProvider | None = None, cache: KVCache | None = None
) -> list[Scorer]:
    """The built-in scorers plus ``GroundedInTool``."""
    return [*default_scorers(judge, cache=cache), GroundedInTool()]


async def run_dataset(
    dataset: Dataset, agent_fn: Any, *, agent_name: str = "agent"
) -> RunReport:
    runner = EvalRunner(scorers(), concurrency=4)
    return await runner.run(dataset, agent_fn, agent_name=agent_name)


# --- a small agent to run it against ------------------------------------------ #

ORDERS = {"A1": "shipped", "B2": "pending"}


@tool()
def lookup_order(order_id: str) -> dict:
    """Look up an order."""
    return {"order_id": order_id, "status": ORDERS.get(order_id, "unknown")}


@agent("support")
def grounded_agent(question: dict) -> str:
    order = lookup_order(question["order_id"])
    return f"Order {order['order_id']} is {order['status']}."


@agent("support")
def guessing_agent(question: dict) -> str:
    lookup_order(question["order_id"])
    return f"Order {question['order_id']} is on its way."  # ignores the result


DATASET = Dataset(
    name="support",
    cases=[
        Case(
            id=order_id,
            input={"order_id": order_id},
            metadata={"grounded_in": {"tool": "lookup_order", "field": "status"}},
        )
        for order_id in ORDERS
    ],
)


if __name__ == "__main__":
    for fn in (grounded_agent, guessing_agent):
        report = asyncio.run(run_dataset(DATASET, fn, agent_name=fn.__name__))
        print(
            fn.__name__,
            "states_field.pass_rate =",
            report.metrics["states_field.pass_rate"],
        )
