"""Instrumenting an agent built on another framework, from the outside.

Most agent frameworks let you supply the model client and the tool functions.
Wrap those, and wrap the framework's entry point in an agent span, and the
run emits the tracing contract without touching the framework's code:

- the entry point     -> ``agent_span``  (``invoke_agent {name}``, input/output)
- each model call     -> ``llm_span``    (``chat {model}``, prompt, reply, tokens)
- each tool function  -> ``@tool``       (``execute_tool {tool}``, args, result)

Everything nests by context: spans opened while the agent span is current
become its children, on the same thread or asyncio task. Evals then read the
tool calls from the trace, and ``aeg fix`` can replay a failing run from its
captured input.

``ToolLoopAgent`` below stands in for your framework's agent class: it knows
nothing about tracing.

    uv run python examples/extending/instrument_framework.py
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent_eval_gates.tracing import agent_span, llm_span, tool

# --- stand-in for a third-party framework (not instrumented) ------------------- #


@dataclass
class ToolRequest:
    name: str
    arguments: dict[str, Any]


@dataclass
class ModelReply:
    text: str = ""
    tool: ToolRequest | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


Model = Callable[[list[dict[str, Any]]], ModelReply]


class ToolLoopAgent:
    """Ask the model; run the tool it asks for; repeat until it answers."""

    def __init__(
        self,
        model: Model,
        tools: dict[str, Callable[..., Any]],
        *,
        system: str = "",
        max_steps: int = 8,
    ) -> None:
        self.model = model
        self.tools = tools
        self.system = system
        self.max_steps = max_steps

    def run(self, question: str) -> str:
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        for _ in range(self.max_steps):
            reply = self.model(messages)
            if reply.tool is None:
                return reply.text
            result = self.tools[reply.tool.name](**reply.tool.arguments)
            messages.append(
                {"role": "tool", "name": reply.tool.name, "content": result}
            )
        raise RuntimeError(f"no answer within {self.max_steps} steps")


# --- the instrumentation ---------------------------------------------------------- #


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


# --- an example agent ------------------------------------------------------------- #


def lookup_order(order_id: str) -> dict[str, str]:
    """Look up an order."""
    return {"order_id": order_id, "status": "shipped"}


def scripted_model(messages: list[dict[str, Any]]) -> ModelReply:
    """Stands in for a real model client: look the order up, then answer."""
    if messages[-1]["role"] == "user":
        return ModelReply(
            tool=ToolRequest("lookup_order", {"order_id": "A1"}),
            input_tokens=40,
            output_tokens=8,
        )
    status = messages[-1]["content"]["status"]
    return ModelReply(text=f"Order A1 has {status}.", input_tokens=60, output_tokens=6)


support = instrument(
    ToolLoopAgent(scripted_model, {"lookup_order": lookup_order}, system="Be brief."),
    name="support",
    model_name="scripted",
    version="support-v1",
)


if __name__ == "__main__":
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from agent_eval_gates.tracing import setup_tracing

    memory = InMemorySpanExporter()
    setup_tracing("support-agent", exporters=[memory], batch=False)
    print(support("Where is order A1?"))
    for span in memory.get_finished_spans():
        parent = span.parent.span_id if span.parent else None
        print(f"{span.name:28} parent={parent}")
