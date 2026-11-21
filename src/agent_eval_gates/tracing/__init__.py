"""Tracing for agent systems: one OpenTelemetry convention, decorators, a store."""

from agent_eval_gates.tracing import conventions
from agent_eval_gates.tracing.sdk import (
    CONFIG,
    SpanHandle,
    agent,
    agent_span,
    ensure_tracing,
    export_stats,
    flush_tracing,
    llm_span,
    reset_tracing,
    retrieval,
    retrieval_span,
    setup_tracing,
    tool,
    tool_span,
)
from agent_eval_gates.tracing.store import (
    JSONLSpanExporter,
    SpanRecord,
    SQLiteSpanExporter,
    TraceStore,
)
from agent_eval_gates.tracing.tree import ToolCall, TraceDigest, digest, tool_calls

__all__ = [
    "CONFIG",
    "JSONLSpanExporter",
    "SQLiteSpanExporter",
    "SpanHandle",
    "SpanRecord",
    "ToolCall",
    "TraceDigest",
    "TraceStore",
    "agent",
    "agent_span",
    "conventions",
    "digest",
    "ensure_tracing",
    "export_stats",
    "flush_tracing",
    "llm_span",
    "reset_tracing",
    "retrieval",
    "retrieval_span",
    "setup_tracing",
    "tool",
    "tool_calls",
    "tool_span",
]
