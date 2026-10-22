"""The tracing contract: span names, gen_ai attributes, store, tree, digest."""

from __future__ import annotations

import asyncio
import json

import pytest

from agent_eval_gates.llm import FakeProvider
from agent_eval_gates.tracing import (
    CONFIG,
    TraceStore,
    agent,
    agent_span,
    digest,
    retrieval,
    setup_tracing,
    tool,
    tool_span,
)
from agent_eval_gates.tracing import (
    conventions as C,
)
from agent_eval_gates.tracing.collector import collector
from agent_eval_gates.tracing.store import SpanRecord
from agent_eval_gates.tracing.tree import build_tree, tool_calls, walk


@tool()
def lookup_order(order_id: str) -> dict:
    """Look up an order."""
    return {"order_id": order_id, "status": "shipped"}


@retrieval("kb")
def search(query: str) -> list[dict]:
    return [{"id": "refunds", "score": 0.9}]


def test_decorators_emit_the_contract(spans):
    provider = FakeProvider(["Your order shipped."])

    @agent("support", version="v1")
    async def run(question: str) -> str:
        search(question)
        lookup_order("A1")
        reply = await provider.complete(question, system="Be brief.", purpose="agent")
        return reply.text

    assert asyncio.run(run("where is A1?")) == "Your order shipped."
    by_name = {s.name: s for s in spans.get_finished_spans()}
    assert set(by_name) == {
        "invoke_agent support",
        "retrieval kb",
        "execute_tool lookup_order",
        "chat fake-model",
    }
    root = by_name["invoke_agent support"]
    assert root.attributes[C.OPERATION] == "invoke_agent"
    assert root.attributes[C.AGENT_VERSION] == "v1"
    assert json.loads(root.attributes[C.AEG_INPUT]) == "where is A1?"
    assert json.loads(root.attributes[C.AEG_OUTPUT]) == "Your order shipped."
    tool_attrs = by_name["execute_tool lookup_order"].attributes
    assert tool_attrs[C.TOOL_NAME] == "lookup_order"
    assert tool_attrs[C.TOOL_DESCRIPTION] == "Look up an order."
    assert json.loads(tool_attrs[C.TOOL_CALL_ARGUMENTS]) == {"order_id": "A1"}
    assert json.loads(tool_attrs[C.TOOL_CALL_RESULT])["status"] == "shipped"
    chat = by_name["chat fake-model"].attributes
    assert chat[C.OPERATION] == "chat"
    assert chat[C.USAGE_INPUT_TOKENS] == 10
    assert chat[C.AEG_LLM_PURPOSE] == "agent"
    assert "Be brief." in chat[C.SYSTEM_INSTRUCTIONS]
    assert by_name["retrieval kb"].attributes[C.AEG_RETRIEVAL_COUNT] == 1
    # Every child sits under the agent span.
    for span in spans.get_finished_spans():
        if span is not root:
            assert span.parent.span_id == root.context.span_id


def test_exceptions_mark_spans_failed(spans):
    @agent("broken")
    def run(question: str) -> str:
        raise ValueError("boom")

    with pytest.raises(ValueError):
        run("x")
    (span,) = spans.get_finished_spans()
    assert span.status.status_code.name == "ERROR"
    assert span.attributes[C.ERROR_TYPE] == "ValueError"


def test_capture_content_off_drops_payloads(spans):
    CONFIG.capture_content = False
    lookup_order("A1")
    (span,) = spans.get_finished_spans()
    assert C.TOOL_CALL_ARGUMENTS not in span.attributes
    assert C.TOOL_CALL_RESULT not in span.attributes


def test_long_values_are_truncated(spans):
    CONFIG.max_attribute_chars = 50
    try:
        with tool_span("t", arguments={"text": "x" * 500}):
            pass
    finally:
        CONFIG.max_attribute_chars = 16_000
    (span,) = spans.get_finished_spans()
    value = json.loads(span.attributes[C.TOOL_CALL_ARGUMENTS])
    assert "truncated" in value


def test_store_round_trip_and_digest(trace_db):
    @agent("support")
    def run(question: str) -> str:
        lookup_order("A7")
        return "done"

    run("status of A7?")
    store = TraceStore(trace_db)
    (summary,) = store.traces()
    assert summary.root_name == "invoke_agent support"
    assert summary.span_count == 2 and not summary.error
    trace_spans = store.spans(summary.trace_id[:8])  # prefixes resolve
    d = digest(trace_spans)
    assert d.input == "status of A7?" and d.output == "done"
    assert [c.name for c in d.tool_calls] == ["lookup_order"]
    assert d.tool_calls[0].arguments == {"order_id": "A7"}


def test_errors_only_filter(trace_db):
    @agent("support")
    def run(question: str) -> str:
        if question == "bad":
            raise RuntimeError("nope")
        return "ok"

    run("good")
    with pytest.raises(RuntimeError):
        run("bad")
    store = TraceStore(trace_db)
    assert len(store.traces()) == 2
    (failed,) = store.traces(errors_only=True)
    assert digest(store.spans(failed.trace_id)).error


def test_jsonl_export_imports_into_store(tmp_path):
    jsonl = tmp_path / "spans.jsonl"
    setup_tracing("tests", jsonl=jsonl, batch=False)
    lookup_order("A1")
    store = TraceStore(tmp_path / "imported.db")
    assert store.import_jsonl(jsonl) == 1
    (summary,) = store.traces()
    assert summary.root_name == "execute_tool lookup_order"


def _span(span_id, parent, op, name, start, **attrs):
    return SpanRecord(
        trace_id="t" * 32,
        span_id=span_id,
        parent_span_id=parent,
        name=name,
        start_ns=start,
        end_ns=start + 10,
        attributes={C.OPERATION: op, **attrs} if op else attrs,
    )


def test_nested_mcp_spans_count_as_one_tool_call():
    spans = [
        _span("a", None, "invoke_agent", "invoke_agent x", 0),
        _span(
            "b",
            "a",
            "execute_tool",
            "execute_tool track",
            1,
            **{C.TOOL_NAME: "track", C.AEG_TOOL_TRANSPORT: "mcp"},
        ),
        _span("c", "b", None, "MCP send tools/call track", 2),
        _span(
            "d", "c", "execute_tool", "tools/call track", 3, **{C.TOOL_NAME: "track"}
        ),
        _span(
            "e", "d", "execute_tool", "execute_tool track", 4, **{C.TOOL_NAME: "track"}
        ),
        _span(
            "f",
            "a",
            "execute_tool",
            "execute_tool lookup",
            5,
            **{C.TOOL_NAME: "lookup"},
        ),
    ]
    calls = tool_calls(spans)
    assert [(c.name, c.transport) for c in calls] == [
        ("track", "mcp"),
        ("lookup", "local"),
    ]
    roots = build_tree(spans)
    assert [n.span.span_id for n in walk(roots)] == list("abcdef")
    assert max(n.depth for n in walk(roots)) == 4


def test_collector_keeps_only_watched_traces():
    c = collector()
    with agent_span("watched") as handle:
        trace_id = format(handle.span.get_span_context().trace_id, "032x")
        c.watch(trace_id)
        lookup_order("A1")
    with agent_span("ignored"):
        pass
    names = sorted(s.name for s in c.pop(trace_id))
    assert names == ["execute_tool lookup_order", "invoke_agent watched"]
    assert c.pop(trace_id) == []


def test_server_only_mcp_trace_counts_the_server_tool_span():
    spans = [
        _span(
            "d",
            None,
            "execute_tool",
            "tools/call track",
            3,
            **{C.TOOL_NAME: "track", C.MCP_METHOD: "tools/call"},
        ),
        _span(
            "e",
            "d",
            "execute_tool",
            "execute_tool track",
            4,
            **{
                C.TOOL_NAME: "track",
                C.AEG_TOOL_TRANSPORT: "local",
                C.TOOL_CALL_ARGUMENTS: '{"id": 1}',
            },
        ),
    ]
    (call,) = tool_calls(spans)
    assert call.span_id == "e" and call.arguments == {"id": 1}
