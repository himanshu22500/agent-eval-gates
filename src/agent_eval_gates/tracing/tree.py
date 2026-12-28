"""Reading a trace: the span tree, the agent's tool calls, its input and output.

These are the functions evals and the fix loop use to treat a trace as the
record of what an agent actually did.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.store import SpanRecord


@dataclass
class SpanNode:
    span: SpanRecord
    children: list[SpanNode] = field(default_factory=list)
    depth: int = 0


def build_tree(spans: list[SpanRecord]) -> list[SpanNode]:
    """Roots (spans whose parent isn't in the list), children oldest first."""
    nodes = {s.span_id: SpanNode(s) for s in spans}
    roots: list[SpanNode] = []
    for node in sorted(nodes.values(), key=lambda n: (n.span.start_ns, n.span.span_id)):
        parent = nodes.get(node.span.parent_span_id or "")
        (parent.children if parent else roots).append(node)

    def set_depth(node: SpanNode, depth: int) -> None:
        node.depth = depth
        for child in node.children:
            set_depth(child, depth + 1)

    for root in roots:
        set_depth(root, 0)
    return roots


def walk(roots: list[SpanNode]) -> Iterator[SpanNode]:
    """Depth-first, in start order."""
    for root in roots:
        yield root
        yield from walk(root.children)


class ToolCall(BaseModel):
    """One tool call the agent made, as the trace recorded it."""

    name: str
    arguments: Any = None
    result: Any = None
    error: str | None = None
    transport: str = C.TRANSPORT_LOCAL
    span_id: str | None = None
    duration_ms: float = 0.0


def _ancestors(span: SpanRecord, by_id: dict[str, SpanRecord]) -> Iterator[SpanRecord]:
    parent = by_id.get(span.parent_span_id or "")
    while parent is not None:
        yield parent
        parent = by_id.get(parent.parent_span_id or "")


def _is_tool_span(span: SpanRecord) -> bool:
    """An ``execute_tool`` span that records a tool call.

    The mcp SDK's own SERVER span also says ``execute_tool`` but carries no
    arguments or result; it is protocol plumbing (it has ``mcp.method.name``
    and none of our attributes), so it never counts and never hides the
    server-side tool span nested in it."""
    if span.operation != C.OP_EXECUTE_TOOL:
        return False
    attributes = span.attributes
    return not (C.MCP_METHOD in attributes and C.AEG_TOOL_TRANSPORT not in attributes)


def tool_calls(spans: list[SpanRecord]) -> list[ToolCall]:
    """The agent's tool calls, in start order.

    A tool call is an ``execute_tool`` span with no ``execute_tool`` ancestor:
    an MCP call shows up as one client span with the SDK's and the server's
    spans nested inside it, and must count once. When only the server side is
    instrumented, the server's own tool span is the call.
    """
    by_id = {s.span_id: s for s in spans}
    calls = []
    for span in sorted(spans, key=lambda s: (s.start_ns, s.span_id)):
        if not _is_tool_span(span):
            continue
        if any(_is_tool_span(a) for a in _ancestors(span, by_id)):
            continue
        calls.append(
            ToolCall(
                name=span.attributes.get(C.TOOL_NAME) or span.name.split(" ", 1)[-1],
                arguments=span.json_attribute(C.TOOL_CALL_ARGUMENTS),
                result=span.json_attribute(C.TOOL_CALL_RESULT),
                error=(
                    span.status_message or span.attributes.get(C.ERROR_TYPE) or "error"
                )
                if span.is_error
                else None,
                transport=span.attributes.get(C.AEG_TOOL_TRANSPORT, C.TRANSPORT_LOCAL),
                span_id=span.span_id,
                duration_ms=span.duration_ms,
            )
        )
    return calls


class Retrieval(BaseModel):
    """One search the agent made, as the trace recorded it."""

    source: str | None = None
    query: Any = None
    # The list ``set_documents`` was given, best match first. A string when the
    # trace cut it short, ``None`` when it holds no documents at all (the search
    # failed, or content capture is off).
    documents: Any = None
    error: str | None = None
    span_id: str | None = None


def retrievals(spans: list[SpanRecord]) -> list[Retrieval]:
    """The agent's searches, in start order.

    A search built from other searches (keyword and vector, then a merge) is
    one search, the outermost: its documents are what the agent got.
    """
    by_id = {s.span_id: s for s in spans}
    return [
        Retrieval(
            source=span.attributes.get(C.DATA_SOURCE_ID),
            query=span.attributes.get(C.RETRIEVAL_QUERY),
            documents=span.json_attribute(C.RETRIEVAL_DOCUMENTS),
            error=(span.status_message or "error") if span.is_error else None,
            span_id=span.span_id,
        )
        for span in sorted(spans, key=lambda s: (s.start_ns, s.span_id))
        if span.operation == C.OP_RETRIEVAL
        and not any(a.operation == C.OP_RETRIEVAL for a in _ancestors(span, by_id))
    ]


def agent_span(spans: list[SpanRecord]) -> SpanRecord | None:
    """The outermost ``invoke_agent`` span."""
    by_id = {s.span_id: s for s in spans}
    for span in sorted(spans, key=lambda s: s.start_ns):
        if span.operation == C.OP_INVOKE_AGENT and not any(
            a.operation == C.OP_INVOKE_AGENT for a in _ancestors(span, by_id)
        ):
            return span
    return None


def environment_of(spans: list[SpanRecord]) -> Any:
    """The environment state the outermost agent recorded, or ``None``."""
    span = agent_span(spans)
    return None if span is None else span.json_attribute(C.AEG_ENVIRONMENT)


def llm_spans(
    spans: list[SpanRecord], *, purpose: str | None = None
) -> list[SpanRecord]:
    found = [s for s in spans if s.operation == C.OP_CHAT]
    if purpose is not None:
        found = [s for s in found if s.attributes.get(C.AEG_LLM_PURPOSE) == purpose]
    return found


class TraceDigest(BaseModel):
    """What a trace says one agent run did, in one object."""

    trace_id: str
    agent: str | None = None
    input: Any = None
    output: Any = None
    error: str | None = None
    tool_calls: list[ToolCall] = []
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: float = 0.0
    services: list[str] = []


def digest(spans: list[SpanRecord]) -> TraceDigest:
    if not spans:
        raise ValueError("empty trace")
    root = agent_span(spans)
    llm = llm_spans(spans)
    start = min(s.start_ns for s in spans)
    end = max(s.end_ns for s in spans)
    error = None
    if root is not None and root.is_error:
        error = root.status_message or root.attributes.get(C.ERROR_TYPE) or "error"
    return TraceDigest(
        trace_id=spans[0].trace_id,
        agent=root.attributes.get(C.AGENT_NAME) if root else None,
        input=root.json_attribute(C.AEG_INPUT) if root else None,
        output=root.json_attribute(C.AEG_OUTPUT) if root else None,
        error=error,
        tool_calls=tool_calls(spans),
        llm_calls=len(llm),
        input_tokens=sum(int(s.attributes.get(C.USAGE_INPUT_TOKENS, 0)) for s in llm),
        output_tokens=sum(int(s.attributes.get(C.USAGE_OUTPUT_TOKENS, 0)) for s in llm),
        duration_ms=(end - start) / 1e6,
        services=sorted({s.service for s in spans if s.service}),
    )
