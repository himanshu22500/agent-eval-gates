"""The modules in examples/extending/ (shown in docs/extending.md) work offline:
a custom scorer, exporter, provider and redactor, framework instrumentation,
and the agent shapes ``aeg eval run --agent`` accepts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import httpx
import pytest
import yaml
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from typer.testing import CliRunner

from agent_eval_gates.cli import app
from agent_eval_gates.evals.models import AgentRun, Case, Dataset, Expected, RunReport
from agent_eval_gates.evals.runner import EvalRunner, agent_version_of, run_with_agent
from agent_eval_gates.evals.scorers import Contains, LLMJudge, NoError, ToolCalls
from agent_eval_gates.fixloop.regression import input_redactions
from agent_eval_gates.llm import LLMError
from agent_eval_gates.llm import base as llm_base
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing import flush_tracing, setup_tracing, tool_span
from agent_eval_gates.tracing.sdk import export_stats
from agent_eval_gates.tracing.store import span_to_record
from agent_eval_gates.tracing.tree import TraceDigest, tool_calls

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "extending"


def load(name: str) -> ModuleType:
    """Import ``examples/extending/<name>.py`` (examples/ is not a package)."""
    module_name = f"_extending_example_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, EXAMPLES / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def records(memory: InMemorySpanExporter):
    return [span_to_record(span) for span in memory.get_finished_spans()]


# --- custom scorer ------------------------------------------------------------- #


async def test_custom_scorer_reads_tool_results_from_the_trace():
    example = load("custom_scorer")

    good = await example.run_dataset(example.DATASET, example.grounded_agent)
    assert good.metrics["states_field.pass_rate"] == 1.0
    assert good.metrics["pass_rate"] == 1.0

    bad = await example.run_dataset(example.DATASET, example.guessing_agent)
    assert bad.metrics["states_field.pass_rate"] == 0.0
    [score] = [s for s in bad.cases[0].scores if s.name == "states_field"]
    assert "output omits status ['shipped']" in score.detail

    # Only cases that opt in through metadata are scored by it.
    plain = Case(id="plain", input={"order_id": "A1"})
    assert not example.GroundedInTool().applies(plain)
    names = [s.name for s in example.scorers()]
    assert names[-1] == "states_field" and "no_error" in names


# --- custom exporter ----------------------------------------------------------- #


def test_custom_exporter_posts_batches_behind_the_resilient_processor():
    example = load("custom_exporter")
    received: list[dict] = []
    calls = 0

    def endpoint(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503)  # retried with backoff
        received.extend(json.loads(request.content)["spans"])
        return httpx.Response(202)

    exporter = example.WebhookSpanExporter(
        "https://collector.invalid/spans",
        headers={"authorization": "Bearer t"},
        client=httpx.Client(transport=httpx.MockTransport(endpoint)),
    )
    setup_tracing("tests", exporters=[exporter], delay_ms=10)
    with tool_span("lookup_order", arguments={"order_id": "A1"}) as span:
        span.set_result({"status": "shipped"})
    assert flush_tracing(5_000)

    [sent] = received
    assert sent["name"] == "execute_tool lookup_order"
    assert json.loads(sent["attributes"][C.TOOL_CALL_ARGUMENTS]) == {"order_id": "A1"}
    stats = export_stats()
    assert stats["exported"] == 1 and stats["retries"] == 1


def test_custom_exporter_failures_are_counted_never_raised():
    example = load("custom_exporter")

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("collector down", request=request)

    exporter = example.WebhookSpanExporter(
        "https://collector.invalid/spans",
        client=httpx.Client(transport=httpx.MockTransport(down)),
    )
    setup_tracing("tests", exporters=[exporter], delay_ms=10, max_retries=1)
    with tool_span("t"):
        pass  # the application never sees the exporter's error
    flush_tracing(5_000)
    stats = export_stats()
    assert stats["dropped_export_failed"] == 1 and stats["exported"] == 0


# --- custom provider ----------------------------------------------------------- #


def gateway_provider(example: ModuleType, handler) -> object:
    return example.GatewayProvider(
        "grader-large",
        base_url="https://gateway.invalid",
        client=httpx.AsyncClient(
            base_url="https://gateway.invalid", transport=httpx.MockTransport(handler)
        ),
    )


async def test_custom_provider_gets_the_chat_span_and_budget(spans):
    example = load("custom_provider")
    requests: list[dict] = []

    def gateway(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        verdict = {"reasoning": "States the status.", "score": 5}
        return httpx.Response(
            200,
            json={
                "text": json.dumps(verdict),
                "structured": verdict if body["json_schema"] else None,
                "usage": {"input_tokens": 120, "output_tokens": 12},
            },
        )

    provider = gateway_provider(example, gateway)
    case = Case(id="a1", input="Where is A1?", expected=Expected(rubric="Status."))
    score = await LLMJudge(provider).score(
        case, AgentRun(case_id="a1", output="A1 shipped.")
    )
    assert score.passed and score.value == 1.0
    assert requests[0]["model"] == "grader-large"
    assert requests[0]["json_schema"] is not None

    [chat] = records(spans)
    assert chat.name == "chat grader-large"
    assert chat.attributes[C.PROVIDER] == "gateway"
    assert chat.attributes[C.AEG_LLM_PURPOSE] == "judge"
    assert chat.attributes[C.USAGE_INPUT_TOKENS] == 120
    assert llm_base.budget().calls == 1
    assert provider.model_string == "gateway:grader-large"


async def test_custom_provider_errors_are_llm_errors(spans):
    example = load("custom_provider")
    provider = gateway_provider(example, lambda request: httpx.Response(500))
    with pytest.raises(LLMError, match="gateway call failed"):
        await provider.complete("hi")
    [chat] = records(spans)
    assert chat.is_error  # the span records the failure too


# --- custom redactor ----------------------------------------------------------- #


def test_custom_redactor_runs_before_export_and_keeps_json_valid():
    example = load("custom_redactor")
    memory = InMemorySpanExporter()
    setup_tracing("tests", exporters=[memory], batch=False, redact="email")
    example.install(key=b"test-key")

    for _ in range(2):
        with tool_span(
            "lookup_customer",
            arguments={"customer": "CUST-004211", "contact": "ana@example.com"},
        ) as span:
            span.set_result({"crm": "https://crm.eu1.corp.internal/c/CUST-004211"})
    first, second = records(memory)

    arguments = first.json_attribute(C.TOOL_CALL_ARGUMENTS)  # still valid JSON
    assert arguments["contact"] == "[REDACTED:email]"
    assert arguments["customer"].startswith("[REDACTED:customer-")
    assert first.json_attribute(C.TOOL_CALL_RESULT) == {
        "crm": f"https://[REDACTED:host]/c/{arguments['customer']}"
    }
    # Pseudonyms are stable, so the same customer correlates across spans.
    assert second.json_attribute(C.TOOL_CALL_ARGUMENTS) == arguments
    raw = json.dumps([first.attributes, second.attributes])
    assert "CUST-004211" not in raw and "corp.internal" not in raw

    # The fix loop recognises the marker as a placeholder.
    digest = TraceDigest(trace_id="t", input=arguments)
    assert input_redactions(digest) == sorted(
        {arguments["customer"], "[REDACTED:email]"}
    )


# --- instrumenting a framework ------------------------------------------------- #


async def test_framework_instrumentation_emits_the_contract(spans):
    example = load("instrument_framework")
    assert example.support("Where is order A1?") == "Order A1 has shipped."

    found = records(spans)
    by_name = {}
    for record in found:
        by_name.setdefault(record.name, []).append(record)
    [root] = by_name["invoke_agent support"]
    chats = by_name["chat scripted"]
    [tool_record] = by_name["execute_tool lookup_order"]
    assert len(chats) == 2
    assert {r.parent_span_id for r in [*chats, tool_record]} == {root.span_id}
    assert root.json_attribute(C.AEG_INPUT) == "Where is order A1?"
    assert root.json_attribute(C.AEG_OUTPUT) == "Order A1 has shipped."
    assert root.attributes[C.AGENT_VERSION] == "support-v1"
    [call] = tool_calls(found)
    assert call.arguments == {"order_id": "A1"}

    # The same entry point runs under the eval runner.
    dataset = Dataset(
        name="support",
        cases=[
            Case(
                id="a1",
                input="Where is order A1?",
                expected=Expected(tools=["lookup_order"], output_contains=["shipped"]),
            )
        ],
    )
    report = await EvalRunner([NoError(), ToolCalls(), Contains()]).run(
        dataset, example.support
    )
    assert report.metrics["pass_rate"] == 1.0
    assert report.agent_version == "support-v1"
    run = report.cases[0].run
    assert run.llm_calls == 2 and run.input_tokens == 100


# --- agent adapters ------------------------------------------------------------ #

ADAPTER_CASES = [
    Case(
        id=order_id,
        input={"order_id": order_id},
        expected=Expected(
            tools=[{"name": "lookup_order", "arguments": {"order_id": order_id}}],
            output_contains=[status],
        ),
    )
    for order_id, status in [("A1", "shipped"), ("B2", "pending")]
]


@pytest.mark.parametrize(
    ("attr", "transport", "version"),
    [
        ("answer", "local", "support-v1"),
        ("answer_async", "local", ""),
        ("session", "mcp", "support-mcp-v1"),
    ],
)
async def test_agent_adapter_shapes(attr, transport, version):
    example = load("agent_adapters")
    obj = getattr(example, attr)
    runner = EvalRunner([NoError(), ToolCalls(), Contains()], concurrency=2)
    dataset = Dataset(name="support", cases=ADAPTER_CASES)

    async def run(entered):
        resolved = agent_version_of(entered) or agent_version_of(obj)
        return await runner.run(dataset, entered, agent_version=resolved)

    report = await run_with_agent(obj, run)
    assert report.metrics["pass_rate"] == 1.0, report.failing
    assert report.agent_version == version
    for case in report.cases:
        [call] = case.run.tool_calls
        assert call.name == "lookup_order" and call.transport == transport


def test_agent_adapter_through_the_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / "support.yaml"
    dataset.write_text(
        yaml.safe_dump(
            Dataset(name="support", cases=ADAPTER_CASES).model_dump(mode="json")
        )
    )
    out = tmp_path / "runs" / "report.json"
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "run",
            "--dataset",
            str(dataset),
            "--agent",
            f"{EXAMPLES / 'agent_adapters.py'}:session",
            "--out",
            str(out),
            "--no-judge",
            "--store",
            "",
        ],
        env={"COLUMNS": "200"},
    )
    assert result.exit_code == 0, result.output
    report = RunReport.load(out)
    assert report.agent == "session" and report.agent_version == "support-mcp-v1"
    assert report.metrics["pass_rate"] == 1.0
    assert {c.run.tool_calls[0].transport for c in report.cases} == {"mcp"}
