"""Terminal views of stored traces: a span tree and a list of traces.

Every value shown comes from span attributes, which hold untrusted content
(prompts, tool arguments, model output). Labels are built from ``rich.text.
Text`` pieces, never markup strings, so a ``[bold]`` inside a tool argument
is printed as typed instead of being interpreted.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.store import SpanRecord, TraceSummary
from agent_eval_gates.tracing.tree import SpanNode, build_tree, digest

MAX_VALUE_CHARS = 80

# One colour per operation, so the shape of a run reads at a glance.
_OPERATION_STYLES: dict[str | None, str] = {
    C.OP_INVOKE_AGENT: "bold blue",
    C.OP_CHAT: "bold magenta",
    C.OP_EXECUTE_TOOL: "bold yellow",
    C.OP_RETRIEVAL: "bold cyan",
}


def shorten(value: Any, limit: int = MAX_VALUE_CHARS) -> str:
    """One line of at most ``limit`` characters (whitespace collapsed)."""
    text = value if isinstance(value, str) else repr(value)
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: max(limit - 1, 0)] + "…"
    return text


def _attribute_text(span: SpanRecord, key: str) -> str | None:
    """An attribute as display text (JSON attributes stay in their JSON form)."""
    value = span.attributes.get(key)
    if value is None:
        return None
    return value if isinstance(value, str) else str(value)


def _details(span: SpanRecord, limit: int) -> list[str]:
    """The few attributes that say what this span did."""
    attrs = span.attributes
    operation = span.operation
    details: list[str] = []
    if operation == C.OP_CHAT:
        model = attrs.get(C.RESPONSE_MODEL) or attrs.get(C.REQUEST_MODEL)
        if model:
            details.append(f"model {model}")
        tokens_in = attrs.get(C.USAGE_INPUT_TOKENS)
        tokens_out = attrs.get(C.USAGE_OUTPUT_TOKENS)
        if tokens_in is not None or tokens_out is not None:
            details.append(f"tokens {tokens_in or 0} in / {tokens_out or 0} out")
        if attrs.get(C.AEG_LLM_PURPOSE):
            details.append(f"purpose {attrs[C.AEG_LLM_PURPOSE]}")
    elif operation == C.OP_EXECUTE_TOOL:
        side = attrs.get(C.AEG_MCP_SIDE)
        if side or attrs.get(C.AEG_TOOL_TRANSPORT) == C.TRANSPORT_MCP:
            server = attrs.get(C.AEG_MCP_SERVER)
            where = f"mcp {server}" if server else "mcp"
            details.append(f"{where} ({side})" if side else where)
        arguments = _attribute_text(span, C.TOOL_CALL_ARGUMENTS)
        result = _attribute_text(span, C.TOOL_CALL_RESULT)
        if arguments is not None or result is not None:
            half = max(limit // 2, 8)
            details.append(
                f"{shorten(arguments or '', half)} → {shorten(result or '', half)}"
            )
    elif operation == C.OP_RETRIEVAL:
        query = attrs.get(C.RETRIEVAL_QUERY)
        if query:
            details.append(f"query {shorten(query, limit)}")
        count = attrs.get(C.AEG_RETRIEVAL_COUNT)
        if count is not None:
            details.append(f"{count} docs")
    elif operation == C.OP_INVOKE_AGENT:
        agent_input = _attribute_text(span, C.AEG_INPUT)
        if agent_input is not None:
            details.append(f"input {shorten(agent_input, limit)}")
    elif attrs.get(C.MCP_METHOD):
        # The mcp SDK's own spans: which side of the wire this is.
        details.append(span.kind.lower())
    return details


def span_label(
    span: SpanRecord, *, show_service: bool = False, limit: int = MAX_VALUE_CHARS
) -> Text:
    """One tree node: name, duration, ERROR, service (when shown), key attributes."""
    text = Text()
    style = "bold red" if span.is_error else _OPERATION_STYLES.get(span.operation)
    text.append(span.name, style=style or "bold")
    text.append(f"  {span.duration_ms:.1f} ms", style="dim")
    if span.is_error:
        text.append("  ERROR", style="bold red")
        if span.status_message:
            text.append(f" {shorten(span.status_message, limit)}", style="red")
    if show_service and span.service:
        text.append(f"  [{span.service}]", style="green")
    for detail in _details(span, limit):
        text.append("  · ", style="dim")
        text.append(detail)
    return text


def render_tree(spans: Sequence[SpanRecord], *, limit: int = MAX_VALUE_CHARS) -> Tree:
    """A trace as a ``rich`` tree, children in start order.

    The service name is shown on the root and wherever it changes, which is
    where a call crossed into another process (an MCP server, say).
    """
    spans = list(spans)
    if not spans:
        return Tree(Text("(empty trace)", style="dim"))
    summary = digest(spans)
    header = Text()
    header.append("trace ", style="dim")
    header.append(summary.trace_id, style="bold")
    header.append(f"  {len(spans)} spans · {summary.duration_ms:.1f} ms", style="dim")
    if any(span.is_error for span in spans):
        header.append("  ERROR", style="bold red")
    tree = Tree(header, guide_style="dim")

    def add(parent: Tree, node: SpanNode, parent_service: str | None) -> None:
        span = node.span
        branch = parent.add(
            span_label(span, show_service=span.service != parent_service, limit=limit)
        )
        for child in node.children:
            add(branch, child, span.service)

    for root in build_tree(spans):
        add(tree, root, None)
    return tree


def _started(start_ns: int) -> str:
    return datetime.fromtimestamp(start_ns / 1e9).strftime("%Y-%m-%d %H:%M:%S")


def render_trace_list(summaries: Sequence[TraceSummary]) -> Table:
    """The newest traces as a table; ids are cut to 16 characters (a prefix
    is enough for ``aeg traces show``)."""
    with_cases = any(s.eval_case_id for s in summaries)
    table = Table(header_style="bold", box=None, pad_edge=False)
    table.add_column("trace", no_wrap=True, style="cyan")
    table.add_column("started", no_wrap=True)
    table.add_column("root")
    table.add_column("service")
    if with_cases:
        table.add_column("case")
    table.add_column("spans", justify="right")
    table.add_column("ms", justify="right")
    table.add_column("status", no_wrap=True)
    for summary in summaries:
        row = [
            Text(summary.trace_id[:16]),
            Text(_started(summary.start_ns)),
            Text(summary.root_name),
            Text(summary.service or ""),
        ]
        if with_cases:
            row.append(Text(summary.eval_case_id or ""))
        row += [
            Text(str(summary.span_count)),
            Text(f"{summary.duration_ms:.1f}"),
            Text("ERROR", style="bold red")
            if summary.error
            else Text("ok", style="green"),
        ]
        table.add_row(*row)
    return table


def trace_payload(spans: Sequence[SpanRecord]) -> dict[str, Any]:
    """A trace as JSON-ready data: every span, plus the digest evals read."""
    spans = list(spans)
    return {
        "trace_id": spans[0].trace_id if spans else None,
        "spans": [span.model_dump(mode="json") for span in spans],
        "digest": digest(spans).model_dump(mode="json") if spans else None,
    }


__all__ = [
    "render_trace_list",
    "render_tree",
    "shorten",
    "span_label",
    "trace_payload",
]
