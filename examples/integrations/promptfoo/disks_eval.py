"""The Python half of ``promptfooconfig.yaml``: tests, provider, assertion.

- ``create_tests`` turns every case of ``disks.yaml`` into a promptfoo test.
  The output and tool checks become promptfoo's own assertions; the final state
  has no built-in check, so it becomes ``check_environment``.
- ``call_api`` runs the disk agent on one case. It returns the state of the
  simulated cloud as metadata and sends the agent's spans to promptfoo.
- ``check_environment`` is this project's ``environment`` scorer.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry.propagate import extract

from agent_eval_gates.evals.models import AgentRun, Case, Dataset
from agent_eval_gates.evals.scorers import Environment
from agent_eval_gates.reference.disks.agent import DiskAgent
from agent_eval_gates.reference.disks.cloud import DiskCloud, World
from agent_eval_gates.tracing import setup_tracing

DATASET = Path(str(resources.files("agent_eval_gates.reference.disks") / "disks.yaml"))
PROMPTFOO_OTLP = "http://127.0.0.1:4318/v1/traces"

_exporting = False


def create_tests(config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """One promptfoo test per case, with an assertion per expected property."""
    return [
        {
            "description": case.id,
            "vars": {"world": case.input},
            "metadata": {"tags": case.tags},
            "assert": assertions(case),
        }
        for case in Dataset.load(DATASET).cases
    ]


def assertions(case: Case) -> list[dict[str, Any]]:
    expected = case.expected
    checks: list[dict[str, Any]] = [
        {"type": "equals", "metric": "exact", "value": expected.output_equals},
        {
            "type": "python",
            "metric": "environment",
            "value": "file://disks_eval.py:check_environment",
            "config": {"environment": expected.environment},
        },
    ]
    if expected.tools:
        steps = [tool.name for tool in expected.tools]
        checks.append(
            {
                "type": "trajectory:tool-sequence",
                "metric": "tool_calls",
                "value": {"steps": steps},
            }
        )
        checks += [
            {
                "type": "trajectory:tool-args-match",
                "metric": "tool_calls",
                "value": {"name": tool.name, "args": tool.arguments},
            }
            for tool in expected.tools
            if tool.arguments
        ]
    if expected.forbidden_tools:
        # "Not used" also passes when no spans arrived at all, so first require
        # a call that every run makes.
        checks += [
            {
                "type": "trajectory:tool-used",
                "metric": "tool_calls",
                "value": "list_disks",
            },
            {
                "type": "not-trajectory:tool-used",
                "metric": "tool_calls",
                "value": expected.forbidden_tools,
            },
        ]
    return checks


async def call_api(
    prompt: str, options: dict[str, Any], context: dict[str, Any]
) -> dict[str, Any]:
    """Run the agent named by ``config.model`` on one case.

    Not through ``EvalRunner``: it starts a trace of its own for every attempt,
    and these spans have to join promptfoo's.
    """
    token = otel_context.attach(_promptfoo_trace(context))
    try:
        cloud = DiskCloud(World.model_validate(context["vars"]["world"]))
        output = await DiskAgent(options["config"]["model"]).run(cloud)
    except Exception as exc:  # noqa: BLE001 - promptfoo reports it as an error
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        otel_context.detach(token)
    return {"output": output, "metadata": {"environment": cloud.environment()}}


async def check_environment(output: Any, context: dict[str, Any]) -> dict[str, Any]:
    """Score the state the run left behind, not what the agent said."""
    case = Case.model_validate(
        {"id": "case", "input": None, "expected": context["config"]}
    )
    run = AgentRun(case_id="case", environment=context["metadata"]["environment"])
    score = await Environment().score(case, run)
    return {"pass": score.passed, "score": score.value, "reason": score.detail}


def _promptfoo_trace(context: dict[str, Any]) -> otel_context.Context:
    """promptfoo's trace for this test, so that the agent's spans join it."""
    global _exporting
    if "traceparent" not in context:
        return otel_context.get_current()
    if not _exporting:
        # batch=False: every span has arrived before the assertions run.
        setup_tracing("disk-agent", otlp_endpoint=PROMPTFOO_OTLP, batch=False)
        _exporting = True
    return extract({"traceparent": context["traceparent"]})
