# Extending agent-eval-gates

Every extension point is a small Python interface: a scorer class, an
OpenTelemetry span exporter, an LLM provider class, a `str -> str` redactor,
the instrumentation context managers, and the agent object `aeg eval run`
loads. Each section below shows a complete module from
[`examples/extending/`](../examples/extending/). Every module runs offline
(`uv run python examples/extending/<name>.py`), and
[`tests/test_extending_examples.py`](../tests/test_extending_examples.py)
exercises all of them in the offline suite.

| Extension | Interface | Plugs in through | Example |
|---|---|---|---|
| [Scorer](#1-a-custom-scorer) | subclass `evals.scorers.Scorer` | `EvalRunner([...])` | `custom_scorer.py` |
| [Exporter](#2-a-custom-exporter) | OpenTelemetry `SpanExporter` | `setup_tracing(exporters=[...])` | `custom_exporter.py` |
| [LLM provider](#3-a-custom-llm-provider) | subclass `llm.base.BaseProvider` | `LLMJudge(provider)`, your agent | `custom_provider.py` |
| [Redactor](#4-a-custom-redactor) | `Callable[[str], str]` | `tracing.redaction.add(fn)` | `custom_redactor.py` |
| [Framework instrumentation](#5-instrumenting-an-existing-framework) | `agent_span`, `llm_span`, `@tool` | wrapping the framework's model, tools and entry point | `instrument_framework.py` |
| [Agent adapter](#6-agent-adapters-for-aeg-eval-run---agent) | callable, async callable, async context manager | `aeg eval run --agent module:attr` | `agent_adapters.py` |

The reference disk agent runs on any cloud that implements
`reference.disks.cloud.CloudApi`: `DiskAgent(model).run(cloud)`. `ec2.py` next to it
is AWS. To use a scorer inside another eval tool, see
[`examples/integrations/`](../examples/integrations/).

What the `aeg` command line accepts: agents (any of the three shapes in
section 6) and, through settings, the built-in exporters and redactors. It
always scores with the built-in scorers and builds the judge from a
`claude-code:` or `anthropic:` model string. A custom scorer or a custom
provider therefore runs through the Python API: run the evals with
`EvalRunner`, save the report, and gate it with `aeg gate run` like any
other (section 1 shows the script). Custom exporters and redactors are
installed by your own process (your agent, or the script that runs the
evals).

## 1. A custom scorer

A scorer has a `name`, decides with `applies(case)` whether it scores a
case, and returns a `Score` from `async score(case, run)`:

- `name` is the metric prefix. The run report gets `<name>.pass_rate` and
  `<name>.mean` over the cases it applied to, and a gate config can set
  rules on them.
- `run` is the `AgentRun`: `output` (and `output_text`), `error`,
  `trace_id`, `latency_ms`, `llm_calls`, token counts, and `tool_calls`
  read from the trace. Each `ToolCall` has `name`, `arguments`, `result`,
  `error`, `transport` (`local` or `mcp`) and `duration_ms`. Arguments and
  results are content: they are present only when content capture is on (the
  default).
- `self._result(value, passed, detail)` builds the `Score`; `value` is in
  0..1 and `detail` is what the report shows for a failure.
- A case passes only if every applicable score passes. A scorer that raises
  does not stop the run: it becomes a failed score with the detail
  `scorer error: <exception>`.

`GroundedInTool` checks that the answer repeats a field of a tool result, as
the trace recorded it. It catches an agent that called the right tool and
then answered from memory:

```python
from agent_eval_gates.evals.cache import KVCache
from agent_eval_gates.evals.models import AgentRun, Case, Dataset, RunReport, Score
from agent_eval_gates.evals.runner import EvalRunner
from agent_eval_gates.evals.scorers import Scorer, default_scorers
from agent_eval_gates.llm.base import BaseProvider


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
```

`expected` accepts only the built-in checks, so a case opts in through its
free-form `metadata`:

```yaml
schema_version: 1
name: support
cases:
  - id: a1-status
    input: {order_id: A1}
    metadata:
      grounded_in: {tool: lookup_order, field: status}
```

**Running it and gating the result.** Set up tracing first if the traces
should land in a store (the fix loop reads them from there), run the dataset,
and save the report where `aeg gate run` reads it:

```python
import asyncio
from pathlib import Path

from agent_eval_gates.evals.models import Dataset
from agent_eval_gates.evals.report import to_markdown
from agent_eval_gates.evals.runner import EvalRunner
from agent_eval_gates.tracing import flush_tracing, setup_tracing

from my_agent import support  # your agent
from my_scorers import scorers  # the module above


async def main() -> None:
    setup_tracing("support", store=".aeg/traces.db")
    dataset = Dataset.load("evals/support.yaml")
    report = await EvalRunner(scorers(), concurrency=4).run(
        dataset, support, agent_name="support", agent_version="v7"
    )
    flush_tracing()
    report.save("runs/current.json")
    Path("runs/current.md").write_text(to_markdown(report), encoding="utf-8")


asyncio.run(main())
```

```bash
aeg gate run --report runs/current.json --baseline evals/baseline.json --config evals/gate.yaml
```

```yaml
# evals/gate.yaml
version: 1
metrics:
  pass_rate: {max_drop: 0.0}
  states_field.pass_rate: {min: 1.0, optional: true}
```

A metric named in the gate config but missing from the run fails the gate
unless the rule is `optional: true`; mark rules on custom metrics optional if
some runs have no case that opts in.

Notes for your own scorers:

- A run that errored has `run.error` set and usually `output` set to `None`.
  The gate counts an errored case as failed anyway, so a scorer does not
  need to fail it again; the built-in judge returns a failed score without
  calling the model for such a run.
- A scorer that calls a model should do it through a `BaseProvider`
  (section 3) so the call counts against the budget and appears as a `chat`
  span. Pass `purpose="judge"`: the runner's per-case `llm_calls` and token
  metrics count only the agent's calls, leaving out those marked `judge`.

## 2. A custom exporter

Any OpenTelemetry `SpanExporter` works. Pass it to `setup_tracing`, and it
runs behind a `ResilientBatchSpanProcessor` like the built-in exporters:

- `export` receives batches of finished spans, one batch at a time, on the
  processor's own worker thread. The application thread never waits on it.
- Return `SUCCESS` only when the batch is stored. `FAILURE` (or an exception)
  is retried with exponential backoff and jitter, up to
  `AEG_EXPORT_MAX_RETRIES` times; a batch that still fails is dropped and
  counted in `export_stats()` (see
  [operations](operations.md#reading-export_stats)).
- `shutdown` is called once, after the final flush. The processor owns the
  queue, so `force_flush` on the exporter has nothing to do.

`WebhookSpanExporter` POSTs each batch to an HTTP endpoint as JSON, using
`span_to_dict`, the same fields the SQLite store keeps:

```python
import json
from collections.abc import Mapping, Sequence

import httpx
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from agent_eval_gates.tracing.store import span_to_dict


class WebhookSpanExporter(SpanExporter):
    """Sends ``{"spans": [...]}`` (the store's span fields) as one JSON POST."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 5.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url
        self.headers = {"content-type": "application/json", **(headers or {})}
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_s)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        body = json.dumps(
            {"spans": [span_to_dict(span) for span in spans]},
            default=str,
            ensure_ascii=False,
        )
        try:
            response = self._client.post(self.url, content=body, headers=self.headers)
        except httpx.HTTPError:
            return SpanExportResult.FAILURE  # retried with backoff
        if response.is_success:
            return SpanExportResult.SUCCESS
        return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        if self._owns_client:
            self._client.close()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True  # nothing buffered here; the processor owns the queue
```

Install it next to, or instead of, the built-in destinations:

```python
from agent_eval_gates.tracing import setup_tracing

setup_tracing(
    "support-agent",
    store=".aeg/traces.db",
    exporters=[
        WebhookSpanExporter(
            "https://spans.example.com/ingest", headers={"authorization": "Bearer ..."}
        )
    ],
)
```

Each exporter gets its own processor and queue, so a slow endpoint never
delays the store. `setup_tracing(..., batch=False)` exports synchronously on
the thread that ends the span instead, with no queue, retries or counters;
the library uses that only for short-lived processes such as an MCP server on
stdio. To stop exporting, `reset_tracing()` flushes the queues and shuts the
exporters down.

## 3. A custom LLM provider

Subclass `BaseProvider`, set `provider_name`, and implement `_complete`.
Callers use `complete(prompt, *, system="", json_schema=None, purpose="")`,
which the base class wraps for you:

- it charges the process-wide call budget (`AEG_LLM_CALL_BUDGET`) before the
  call;
- it opens a `chat {model}` span with `gen_ai.provider.name`, the system
  instructions and prompt, the reply, token usage and `aeg.llm.purpose`, and
  marks the span failed when `_complete` raises;
- `model_string` is `<provider_name>:<model>`, which is part of the judge's
  cache key, so two providers never share cached verdicts.

`_complete` returns an `LLMResponse`. When a `json_schema` is given, put the
parsed object in `structured`; the judge and the fix loop rely on it. Raise
`LLMError` for any failure: the judge turns it into a failed score, the fix
loop into exit code 1.

`GatewayProvider` calls a model behind an in-house HTTP gateway (adapt the
request and response shapes to yours):

```python
from typing import Any

import httpx

from agent_eval_gates.llm.base import BaseProvider, LLMError, LLMResponse


class GatewayProvider(BaseProvider):
    # Recorded as gen_ai.provider.name, and the prefix of model_string, which
    # is part of the judge's cache key: two providers never share verdicts.
    provider_name = "gateway"

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str = "",
        timeout_s: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(model)
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(
            base_url=base_url, headers=headers, timeout=timeout_s
        )

    async def _complete(
        self, prompt: str, *, system: str, json_schema: dict | None
    ) -> LLMResponse:
        try:
            response = await self._client.post(
                "/v1/complete",
                json={
                    "model": self.model,
                    "system": system,
                    "prompt": prompt,
                    "json_schema": json_schema,
                },
            )
            response.raise_for_status()
            data: dict[str, Any] = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            # LLMError is what callers handle: the judge turns it into a
            # failed score, the fix loop into exit code 1.
            raise LLMError(f"gateway call failed: {exc}") from exc
        if json_schema is not None and data.get("structured") is None:
            raise LLMError("gateway returned no structured output")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=str(data.get("text") or ""),
            structured=data.get("structured"),
            model=str(data.get("model") or ""),  # empty: the base uses self.model
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )

    async def aclose(self) -> None:
        await self._client.aclose()
```

`get_provider`, and with it `AEG_JUDGE_MODEL`, `AEG_FIX_MODEL` and the CLI,
knows only the `claude-code:` and `anthropic:` prefixes. Pass a custom
provider in code:

| Use | Call |
|---|---|
| Rubric judging | `LLMJudge(provider)`, or `default_scorers(judge=provider)` |
| Checking claims against the evidence | `Faithfulness(provider)`, or `default_scorers(judge=provider)` |
| Pairwise A/B | `PairwiseJudge(provider)` with `compare_reports(...)` |
| Inferred regression expectations | `infer_expectations(digest, note=..., provider=provider)` |
| Drafted fix proposals | `propose_fix(..., provider=provider)` |
| Your agent's own calls | `await provider.complete(prompt, system=..., purpose="agent")` |

An agent that calls its model through a provider gets the `chat` spans, the
budget and the runner's per-case `llm_calls` and token metrics with no
further code.

## 4. A custom redactor

A redactor is any `str -> str` function. Registered with `redaction.add`, it
runs inside the process on every captured content attribute (prompts, model
output, tool arguments and results, agent inputs and outputs, retrieval
queries and documents) after JSON encoding and truncation, and before any
exporter, collector or the trace store sees the value. Custom redactors run
after the built-in ones enabled with `AEG_REDACT` or
`setup_tracing(redact=...)`.

Rules for a redactor:

- **Never raise.** Redaction runs on the application's thread while the span
  is recorded, so an exception reaches the instrumented code.
- **Keep JSON valid.** Structured values are redacted as JSON text, so the
  replacement must not contain a double quote or a backslash.
- **Use the marker form** `[REDACTED:<word>]` (letters, digits, `_`, `-`).
  `aeg fix from-trace` recognises it and warns when a regression case would
  replay a placeholder instead of the real value.
- **Keep it fast and idempotent.** It runs on every content attribute, and
  `redaction.add` does not deduplicate, so register each redactor once.

`pseudonymize_customer_ids` replaces a customer id with a keyed hash, so
spans from the same customer still correlate while the id itself never
leaves the process:

```python
import hashlib
import hmac
import re
from collections.abc import Callable

from agent_eval_gates.tracing import redaction

_CUSTOMER_ID = re.compile(r"\bCUST-\d{6}\b")
_INTERNAL_HOST = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.corp\.internal\b")


def redact_internal_hosts(text: str) -> str:
    return _INTERNAL_HOST.sub("[REDACTED:host]", text)


def pseudonymize_customer_ids(key: bytes) -> Callable[[str], str]:
    """A redactor mapping each customer id to ``[REDACTED:customer-<hash>]``.

    The same id and key always give the same marker. Keep the key out of the
    trace pipeline (a secret store, not the code), or the hash can be
    reversed by trying every id.
    """

    def redact(text: str) -> str:
        def marker(match: re.Match[str]) -> str:
            digest = hmac.new(key, match.group().encode(), hashlib.sha256)
            return f"[REDACTED:customer-{digest.hexdigest()[:10]}]"

        return _CUSTOMER_ID.sub(marker, text)

    return redact


def install(key: bytes) -> None:
    """Register both redactors. ``reset_tracing()`` removes them again."""
    redaction.add(redact_internal_hosts)
    redaction.add(pseudonymize_customer_ids(key))
```

Install the redactors at start-up in every process that records content,
before the first span. That includes an MCP server process: call `install`
before `serve_stdio`. `setup_tracing` keeps redactors already registered;
`reset_tracing` removes all of them, built-in and custom. What redaction does
not cover (exception messages, attributes you set yourself, eval score
explanations) is listed in
[operations](operations.md#redaction-and-content-capture).

## 5. Instrumenting an existing framework

Most agent frameworks let you supply the model client and the tool
functions. Wrap those, wrap the framework's entry point in an agent span, and
the run emits the [tracing contract](tracing-contract.md) without touching
the framework's code:

| Framework piece | Wrap it with | Span |
|---|---|---|
| The entry point | `agent_span(name, input=..., version=...)` | `invoke_agent {name}` with input and output |
| Each model call | `llm_span(model=..., provider=..., prompt=..., purpose="agent")` | `chat {model}` with prompt, reply, token usage |
| Each tool function | `tool(name)(fn)` | `execute_tool {name}` with arguments and result |

Spans nest by context: a span opened while the agent span is current becomes
its child, on the same thread or the same asyncio task. The eval runner then
reads the tool calls and model usage from the trace, and `aeg fix` can replay
a failing run from its captured input.

`ToolLoopAgent` in the example module stands in for a framework's agent
class (it asks the model, runs the tool the model asks for, and repeats; it
knows nothing about tracing). The instrumentation:

```python
import json
from collections.abc import Callable
from typing import Any

from agent_eval_gates.tracing import agent_span, llm_span, tool


def instrument(
    framework_agent: ToolLoopAgent,
    *,
    name: str,
    model_name: str,
    provider: str = "anthropic",
    version: str | None = None,
) -> Callable[[str], str]:
    """Wrap the agent's model and tools in place; return a traced entry point."""
    model = framework_agent.model

    def traced_model(messages: list[dict[str, Any]]) -> ModelReply:
        last = messages[-1]["content"]
        with llm_span(
            model=model_name,
            provider=provider,
            system=framework_agent.system,
            prompt=last if isinstance(last, str) else json.dumps(last, default=str),
            purpose="agent",
        ) as span:
            reply = model(messages)
            span.record_usage(reply.input_tokens, reply.output_tokens)
            if reply.tool is not None:
                request = {"tool": reply.tool.name, "arguments": reply.tool.arguments}
                span.set_output_messages(json.dumps(request))
            else:
                span.set_output_messages(reply.text)
            return reply

    framework_agent.model = traced_model
    framework_agent.tools = {
        tool_name: tool(tool_name)(fn)
        for tool_name, fn in framework_agent.tools.items()
    }

    def run(question: str) -> str:
        with agent_span(name, input=question, version=version) as span:
            answer = framework_agent.run(question)
            span.set_output(answer)
            return answer

    # `aeg eval run` reads `version` to key its run cache.
    run.version = version  # type: ignore[attr-defined]
    return run


support = instrument(
    ToolLoopAgent(scripted_model, {"lookup_order": lookup_order}, system="Be brief."),
    name="support",
    model_name="scripted",
    version="support-v1",
)
```

`support("Where is order A1?")` now produces an `invoke_agent support` span
with two `chat scripted` children and one `execute_tool lookup_order`
child, and `aeg eval run --agent examples/extending/instrument_framework.py:support`
scores its tool calls like any other agent's.

Adapting this to a real framework:

- **Async frameworks**: the same context managers work inside `async def`;
  asyncio tasks inherit the current context.
- **Worker threads**: a tool the framework runs on a thread pool nests under
  the agent span only if the thread runs in a copy of the caller's context
  (`contextvars.copy_context().run(...)`, which `asyncio.to_thread` does for
  you); otherwise its span starts a new trace.
- **Streaming model clients**: open `llm_span` before the request and call
  `record_usage` and `set_output_messages` once the stream ends, before the
  `with` block closes.
- **Tools served over MCP**: use `call_tool` / `TracedMCPClient` from
  `agent_eval_gates.tracing.mcp` on the client side and `instrument_server` or
  `serve_stdio` on the server, as in section 6, so the server's spans join the
  trace.
- **Errors**: an exception leaving any of these blocks marks the span failed
  with `error.type` and is re-raised unchanged.

## 6. Agent adapters for `aeg eval run --agent`

`--agent` names an object as `package.module:attr` or `path/to/file.py:attr`
(`attr` may be dotted). The runner calls it once per case with the case's
`input` and scores what it returns. Three shapes are accepted:

1. **A plain callable**, `answer(input) -> output`: run on a worker thread in
   a copy of the case's trace context, so its spans join the case's trace.
2. **An async callable**, `async answer(input) -> output`: awaited on the
   runner's event loop.
3. **An async context manager** whose `__aenter__` returns one of the above
   (or `None`, meaning the context manager itself is the agent): entered once
   before the first case and exited after the last, for agents that hold a
   resource for the whole run, such as an MCP session. A synchronous context
   manager is handled the same way.

The agent version recorded in the report, and the key of `--cache`, is
`--agent-version` if given, else the `version` attribute of the entered
agent, else the `version` attribute of the object `--agent` names. Put
everything in it that can change an answer, the model included, or `--cache`
reuses the runs of a different agent. The agent
name is `--agent-name`, else the attribute name. An exception raised by the
agent fails that case (`run.error`) and the run goes on; `--timeout` bounds
each case. An exception while entering or exiting the context manager stops
the run with exit code 2.

```python
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client
from mcp.server.mcpserver import MCPServer

from agent_eval_gates.tracing import agent, tool
from agent_eval_gates.tracing.mcp import (
    TracedMCPClient,
    instrument_server,
    result_value,
)

ORDERS = {"A1": "shipped", "B2": "pending"}


@tool()
def lookup_order(order_id: str) -> dict[str, str]:
    """Look up an order."""
    return {"order_id": order_id, "status": ORDERS.get(order_id, "unknown")}


# 1. A plain callable.


@agent("support")
def answer(question: dict[str, Any]) -> str:
    order = lookup_order(question["order_id"])
    return f"Order {order['order_id']} is {order['status']}."


answer.version = "support-v1"  # type: ignore[attr-defined]


# 2. An async callable.


@agent("support")
async def answer_async(question: dict[str, Any]) -> str:
    order = lookup_order(question["order_id"])
    return f"Order {order['order_id']} is {order['status']}."


# 3. An async context manager holding an MCP session.


def make_orders_server() -> MCPServer:
    server = MCPServer("orders")

    @server.tool()
    def lookup_order(order_id: str) -> dict[str, str]:
        """Look up an order."""
        return {"order_id": order_id, "status": ORDERS.get(order_id, "unknown")}

    return instrument_server(server)


class OrdersSession:
    """Connects to the orders MCP server once per eval run.

    ``server`` is anything ``mcp.Client`` accepts: an in-process server (the
    default here) or ``StdioServerParameters`` for a server in another process
    (that process calls ``serve_stdio``; pass ``AEG_TRACE_STORE`` in its
    ``env`` so both sides write one trace).
    """

    version = "support-mcp-v1"

    def __init__(self, server: Any = None) -> None:
        self.server = server
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> Any:
        self._stack = AsyncExitStack()
        client = await self._stack.enter_async_context(
            Client(self.server if self.server is not None else make_orders_server())
        )
        orders = TracedMCPClient(client, server_name="orders")

        @agent("support")
        async def run(question: dict[str, Any]) -> str:
            result = await orders.call_tool(
                "lookup_order", {"order_id": question["order_id"]}
            )
            order = result_value(result)
            return f"Order {order['order_id']} is {order['status']}."

        return run

    async def __aexit__(self, *exc: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None


session = OrdersSession()
```

A dataset for it, checking the tool call (with its arguments) and the
answer:

```yaml
schema_version: 1
name: support
cases:
  - id: A1
    input: {order_id: A1}
    expected:
      tools: [{name: lookup_order, arguments: {order_id: A1}}]
      output_contains: [shipped]
  - id: B2
    input: {order_id: B2}
    expected:
      tools: [{name: lookup_order, arguments: {order_id: B2}}]
      output_contains: [pending]
```

```bash
aeg eval run -d support.yaml -a examples/extending/agent_adapters.py:answer --no-judge
aeg eval run -d support.yaml -a examples/extending/agent_adapters.py:answer_async --no-judge
aeg eval run -d support.yaml -a examples/extending/agent_adapters.py:session --no-judge
```

The tool calls come from the trace in every case: `local` for the first two
shapes, `mcp` for the session, where the MCP call counts once although it
produces spans on both the client and the server side.

**An MCP server in another process.** Pass `StdioServerParameters` instead
of the in-process server. Stdio clients give the server only a small, safe
environment, so forward the trace settings explicitly; the server then writes
its spans to the same store, inside the agent's trace:

```python
import os
import sys

from mcp.client.stdio import StdioServerParameters

from agent_eval_gates.config import get_settings

env = {k: v for k, v in os.environ.items() if k.startswith("AEG_")}
env["AEG_TRACE_STORE"] = str(get_settings().trace_store.resolve())
session = OrdersSession(
    StdioServerParameters(command=sys.executable, args=["orders_server.py"], env=env)
)
```

```python
# orders_server.py
from mcp.server.mcpserver import MCPServer

from agent_eval_gates.tracing.mcp import serve_stdio

server = MCPServer("orders")


@server.tool()
def lookup_order(order_id: str) -> dict[str, str]:
    """Look up an order."""
    return {"order_id": order_id, "status": "shipped"}


if __name__ == "__main__":
    serve_stdio(server, service_name="orders-mcp", server_name="orders")
```

`serve_stdio` instruments the server and exports each span as it ends, so
nothing is lost when the client closes the pipe. The reference agent does the
same with the lower-level `stdio_client` and `ClientSession`:
`SupportAgent.__aenter__` in
[`reference/agent.py`](../src/agent_eval_gates/reference/agent.py) and its
server in
[`reference/shipping_server.py`](../src/agent_eval_gates/reference/shipping_server.py).
