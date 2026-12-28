"""The reference support agent: local tools, a retrieval step and an MCP server.

One run answers one customer message. Each step, the model sees the system
prompt (a versioned file in ``prompts/``), the tool list, the customer message
and every tool result so far, and replies with JSON: tool calls to make, or
the final answer. The loop is deliberately plain so the traces are easy to
read: ``invoke_agent`` → ``chat`` per step → ``execute_tool`` per call, with
``track_shipment`` running in a separate MCP server process inside the same
trace.

    async with SupportAgent("v1") as agent:
        answer = await agent("Where is order A1001?")

``aeg eval run --agent agent_eval_gates.reference.agent:support_v1`` runs it
over a dataset; the model comes from ``AEG_AGENT_MODEL`` (``scripted`` selects
the offline stand-in in ``scripted_model``).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import AsyncExitStack
from importlib import resources
from pathlib import Path
from typing import Any

from opentelemetry.trace import format_trace_id

from agent_eval_gates.config import get_settings
from agent_eval_gates.llm.base import (
    BaseProvider,
    LLMError,
    get_provider,
    model_string,
)
from agent_eval_gates.reference.tools import LOCAL_TOOLS, StoreTools, traced_tools
from agent_eval_gates.tracing import agent_span
from agent_eval_gates.tracing.mcp import TracedMCPClient, result_is_error, result_value

AGENT_NAME = "support-agent"
MAX_STEPS = 6
SCRIPTED = "scripted"
PROMPTS = ("v1", "v2", "v3")

ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["name", "arguments"],
            },
        },
        "answer": {"type": "string"},
    },
    "required": ["tool_calls", "answer"],
}

PROTOCOL = """\
How to reply: every turn, reply with one JSON object
{"tool_calls": [{"name": ..., "arguments": {...}}, ...], "answer": "..."}.
To use tools, list the calls in "tool_calls" and leave "answer" empty; their
results come back on the next turn. When you are done, reply with an empty
"tool_calls" list and your reply to the customer in "answer"."""

TRANSCRIPT_MARKER = "Tool results so far (JSON):"


def prompt_path(name: str) -> Path:
    """The file of a prompt version (``v1``) or a path to any prompt file."""
    if name in PROMPTS:
        return Path(
            str(
                resources.files("agent_eval_gates.reference") / "prompts" / f"{name}.md"
            )
        )
    return Path(name)


def load_prompt(name: str) -> str:
    return prompt_path(name).read_text(encoding="utf-8")


def make_model(spec: str | None = None) -> BaseProvider:
    """The agent's model: ``scripted`` or any ``get_provider`` model string.

    ``scripted:flake=0.2,seed=7`` is the scripted model with seeded flakiness
    (see ``scripted_model``).
    """
    spec = spec or get_settings().agent_model
    if spec == SCRIPTED or spec.startswith(SCRIPTED + ":"):
        from agent_eval_gates.reference.scripted_model import ScriptedSupportModel

        return ScriptedSupportModel.from_spec(spec)
    return get_provider(spec)


def tool_catalogue(mcp_tools: list[tuple[str, str, dict[str, Any]]]) -> str:
    lines = ["Tools:"]
    for name, (description, params) in LOCAL_TOOLS.items():
        lines.append(f"- {name}({', '.join(params)}): {description}")
    for name, description, schema in mcp_tools:
        names = ", ".join((schema.get("properties") or {}).keys())
        lines.append(f"- {name}({names}): {description}")
    return "\n".join(lines)


def render_turn(message: str, results: list[dict[str, Any]]) -> str:
    """The user turn for one step: the message plus every tool result so far."""
    return f"Customer message:\n{message}\n\n{TRANSCRIPT_MARKER}\n" + json.dumps(
        results, indent=1, default=str
    )


class SupportAgent:
    """An async context manager holding the MCP session; call it per message."""

    def __init__(
        self,
        prompt: str = "v1",
        *,
        model: str | BaseProvider | None = None,
        trace_store: str | Path | None = None,
    ) -> None:
        self.prompt_name = prompt
        self.prompt = load_prompt(prompt)
        self._label = prompt if prompt in PROMPTS else Path(prompt).stem
        self._model_spec = model
        self._trace_store = trace_store
        self.model: BaseProvider | None = None
        self.system = ""
        self._mcp: TracedMCPClient | None = None
        self._mcp_tools: set[str] = set()
        self._stack: AsyncExitStack | None = None

    @property
    def version(self) -> str:
        """The prompt and the model: a cached run is reused only when both match."""
        digest = hashlib.sha256(self.prompt.encode()).hexdigest()[:8]
        return f"{self._label}-{digest}@{model_string(self._model_spec)}"

    async def __aenter__(self) -> SupportAgent:
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        settings = get_settings()
        model = self._model_spec
        self.model = model if isinstance(model, BaseProvider) else make_model(model)
        env = {k: v for k, v in os.environ.items() if k.startswith("AEG_")}
        store = (
            self._trace_store if self._trace_store is not None else settings.trace_store
        )
        env["AEG_TRACE_STORE"] = str(Path(store).resolve()) if store else ""
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "agent_eval_gates.reference.shipping_server"],
            env=env,
        )
        stack = AsyncExitStack()
        try:
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listed = await session.list_tools()
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack
        self._mcp = TracedMCPClient(session, server_name="shipping")
        mcp_tools = [
            (t.name, t.description or "", dict(t.input_schema or {}))
            for t in listed.tools
        ]
        self._mcp_tools = {name for name, _, _ in mcp_tools}
        self.system = f"{self.prompt}\n\n{tool_catalogue(mcp_tools)}\n\n{PROTOCOL}"
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None
            self._mcp = None

    async def __call__(self, message: Any) -> str:
        answer, _ = await self.run(message)
        return answer

    async def run(self, message: Any) -> tuple[str, str]:
        """Answer one message; returns ``(answer, trace id)``."""
        if self.model is None or self._mcp is None:
            raise RuntimeError("use the agent inside `async with SupportAgent(...)`")
        text = message.get("message", "") if isinstance(message, dict) else str(message)
        store = StoreTools.load()
        local = traced_tools(store)
        results: list[dict[str, Any]] = []
        with agent_span(AGENT_NAME, input=text, version=self.version) as span:
            answer = ""
            for _ in range(MAX_STEPS):
                response = await self.model.complete(
                    render_turn(text, results),
                    system=self.system,
                    json_schema=ACTION_SCHEMA,
                    purpose="agent",
                )
                action = response.structured
                if not isinstance(action, dict):
                    raise LLMError(
                        f"the model did not reply with an action: {response.text[:200]}"
                    )
                calls = [
                    c for c in action.get("tool_calls") or [] if isinstance(c, dict)
                ]
                if not calls:
                    answer = str(action.get("answer") or "").strip()
                    break
                for call in calls:
                    results.append(await self._run_tool(local, call))
            else:
                answer = "Sorry, I couldn't finish handling this request."
            span.set_output(answer)
            trace_id = format_trace_id(span.span.get_span_context().trace_id)
            return answer, trace_id

    async def _run_tool(
        self, local: dict[str, Any], call: dict[str, Any]
    ) -> dict[str, Any]:
        name = str(call.get("name", ""))
        raw = call.get("arguments")
        arguments: dict[str, Any] = raw if isinstance(raw, dict) else {}
        record: dict[str, Any] = {"tool": name, "arguments": arguments}
        try:
            if name in local:
                record["result"] = local[name](**arguments)
            elif name in self._mcp_tools and self._mcp is not None:
                result = await self._mcp.call_tool(name, arguments)
                key = "error" if result_is_error(result) else "result"
                record[key] = result_value(result)
            else:
                record["error"] = f"unknown tool {name!r}"
        except Exception as exc:  # noqa: BLE001 - a tool error is shown to the model
            record["error"] = f"{type(exc).__name__}: {exc}"
        return record


support_v1 = SupportAgent("v1")
support_v2 = SupportAgent("v2")
support_v3 = SupportAgent("v3")
