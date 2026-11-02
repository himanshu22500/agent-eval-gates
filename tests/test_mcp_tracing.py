"""MCP tool calls in one trace: our client span → the SDK's spans → our server span.

In-process tests drive a real ``MCPServer`` over the SDK's in-memory JSON-RPC
transport (``Client(..., mode="legacy")``), so trace context really travels in
``params._meta``. One test spawns a real stdio server process that writes to
the same SQLite store as the test.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import textwrap

import anyio
import pytest
from mcp import Client, ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server._otel import OpenTelemetryMiddleware
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, ImageContent, TextContent
from opentelemetry.trace import format_trace_id

from agent_eval_gates.tracing import CONFIG, TraceStore, agent_span, redaction
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.mcp import (
    ToolTracingMiddleware,
    TracedMCPClient,
    call_tool,
    instrument_server,
    result_is_error,
    result_text,
    result_value,
)
from agent_eval_gates.tracing.store import SpanRecord, span_to_record
from agent_eval_gates.tracing.tree import tool_calls


@pytest.fixture(autouse=True)
def _quiet_server_logs():
    # MCPServer logs a full traceback for a tool that raises; expected here.
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def make_server(name: str = "orders") -> MCPServer:
    server = MCPServer(name)

    @server.tool()
    def lookup_order(order_id: str) -> dict[str, str]:
        """Look up an order."""
        return {"order_id": order_id, "status": "shipped"}

    @server.tool()
    def cancel_order(order_id: str) -> str:
        """Cancel an order."""
        raise ToolError(f"order {order_id} already shipped")

    @server.tool()
    def crash(order_id: str) -> str:
        raise RuntimeError("database is down")

    return server


async def run_agent(server: MCPServer, tool: str, arguments: dict, **kwargs):
    """One agent run making one MCP call; returns (result, trace_id)."""
    async with Client(server, mode="legacy") as client:
        with agent_span("support") as root:
            result = await call_tool(client.session, tool, arguments, **kwargs)
    return result, format_trace_id(root.span.get_span_context().trace_id)


def trace_records(spans, trace_id: str) -> list[SpanRecord]:
    records = [span_to_record(s) for s in spans.get_finished_spans()]
    return [r for r in records if r.trace_id == trace_id]


def one(records: list[SpanRecord], name: str, **attributes) -> SpanRecord:
    found = [
        r
        for r in records
        if r.name == name
        and all(r.attributes.get(k) == v for k, v in attributes.items())
    ]
    assert len(found) == 1, (name, attributes, [r.name for r in records])
    return found[0]


async def test_mcp_call_is_one_trace_from_client_to_server(spans):
    server = instrument_server(make_server())
    result, trace_id = await run_agent(server, "lookup_order", {"order_id": "A1"})

    assert result.is_error is False
    records = trace_records(spans, trace_id)
    root = one(records, "invoke_agent support")
    client = one(records, "execute_tool lookup_order", **{C.AEG_MCP_SIDE: "client"})
    send = one(records, "MCP send tools/call lookup_order")
    sdk_server = one(records, "tools/call lookup_order")
    server_tool = one(
        records, "execute_tool lookup_order", **{C.AEG_MCP_SIDE: "server"}
    )

    # One trace, parented hop by hop across the JSON-RPC boundary.
    assert client.parent_span_id == root.span_id
    assert send.parent_span_id == client.span_id
    assert sdk_server.parent_span_id == send.span_id
    assert server_tool.parent_span_id == sdk_server.span_id

    assert client.kind == "CLIENT" and send.kind == "CLIENT"
    assert sdk_server.kind == "SERVER" and server_tool.kind == "INTERNAL"
    assert client.attributes[C.AEG_TOOL_TRANSPORT] == C.TRANSPORT_MCP
    assert client.attributes[C.MCP_METHOD] == "tools/call"
    # The server name defaults to what the server reported at initialize.
    assert client.attributes[C.AEG_MCP_SERVER] == "orders"
    assert server_tool.attributes[C.AEG_MCP_SERVER] == "orders"
    assert (
        server_tool.attributes[C.JSONRPC_REQUEST_ID]
        == (sdk_server.attributes[C.JSONRPC_REQUEST_ID])
    )
    for side in (client, server_tool):
        assert side.json_attribute(C.TOOL_CALL_ARGUMENTS) == {"order_id": "A1"}
        assert side.json_attribute(C.TOOL_CALL_RESULT) == {
            "order_id": "A1",
            "status": "shipped",
        }
        assert not side.is_error

    # Evals see one call, not four spans.
    [call] = tool_calls(records)
    assert call.name == "lookup_order"
    assert call.transport == C.TRANSPORT_MCP
    assert call.arguments == {"order_id": "A1"}
    assert call.result == {"order_id": "A1", "status": "shipped"}
    assert call.error is None
    assert call.span_id == client.span_id


@pytest.mark.parametrize(
    ("tool", "message"),
    [
        ("cancel_order", "order A1 already shipped"),  # ToolError: text kept
        ("crash", "Error executing tool crash"),  # unexpected: SDK hides details
    ],
)
async def test_tool_error_fails_the_spans_without_raising(spans, tool, message):
    server = instrument_server(make_server())
    result, trace_id = await run_agent(server, tool, {"order_id": "A1"})

    assert result.is_error is True  # returned, not raised
    records = trace_records(spans, trace_id)
    client = one(records, f"execute_tool {tool}", **{C.AEG_MCP_SIDE: "client"})
    server_tool = one(records, f"execute_tool {tool}", **{C.AEG_MCP_SIDE: "server"})
    for side in (client, server_tool):
        assert side.is_error
        assert message in side.status_message
        assert side.attributes[C.ERROR_TYPE] == "tool_error"
    assert one(records, f"tools/call {tool}").is_error  # the SDK's own verdict
    assert not one(records, "invoke_agent support").is_error  # the run goes on

    [call] = tool_calls(records)
    assert message in call.error


async def test_content_capture_off_keeps_args_results_and_error_text_out(spans):
    CONFIG.capture_content = False
    server = instrument_server(make_server())
    _, trace_id = await run_agent(server, "cancel_order", {"order_id": "secret-7"})

    for record in trace_records(spans, trace_id):
        assert C.TOOL_CALL_ARGUMENTS not in record.attributes
        assert C.TOOL_CALL_RESULT not in record.attributes
        assert "secret-7" not in (record.status_message or "")
    client = one(
        trace_records(spans, trace_id),
        "execute_tool cancel_order",
        **{C.AEG_MCP_SIDE: "client"},
    )
    assert client.status_message == "tool returned an error"


async def test_server_extracts_parent_from_meta_without_sdk_spans(spans):
    """An SDK without built-in OTel: our middleware parents on ``_meta`` itself."""
    server = make_server()
    server.middleware[:] = [
        m for m in server.middleware if not isinstance(m, OpenTelemetryMiddleware)
    ]
    instrument_server(server)
    _, trace_id = await run_agent(server, "lookup_order", {"order_id": "A1"})

    records = trace_records(spans, trace_id)
    assert not [r for r in records if r.kind == "SERVER"]
    send = one(records, "MCP send tools/call lookup_order")
    server_tool = one(
        records, "execute_tool lookup_order", **{C.AEG_MCP_SIDE: "server"}
    )
    assert server_tool.parent_span_id == send.span_id


class FakeSession:
    """Records the ``meta`` a call was sent with (an SDK with or without SEP-414)."""

    server_info = None

    def __init__(self, result: CallToolResult) -> None:
        self.result = result
        self.calls: list[dict] = []

    async def call_tool(self, name, arguments=None, *, meta=None):
        self.calls.append({"name": name, "arguments": arguments, "meta": meta})
        return self.result


async def test_call_tool_injects_trace_context_and_keeps_caller_meta(spans):
    session = FakeSession(CallToolResult(content=[TextContent(text="done")]))
    with agent_span("support"):
        await call_tool(
            session,
            "notify",
            {"to": "ops"},
            server_name="pager",
            call_id="toolu_1",
            meta={"progressToken": 7},
        )

    [sent] = session.calls
    [client] = [
        span_to_record(s)
        for s in spans.get_finished_spans()
        if s.name == "execute_tool notify"
    ]
    trace_id, span_id = sent["meta"]["traceparent"].split("-")[1:3]
    assert (trace_id, span_id) == (client.trace_id, client.span_id)
    assert sent["meta"]["progressToken"] == 7
    assert client.attributes[C.AEG_MCP_SERVER] == "pager"
    assert client.attributes[C.TOOL_CALL_ID] == "toolu_1"
    assert client.json_attribute(C.TOOL_CALL_RESULT) == "done"


async def test_call_tool_skips_meta_for_sessions_that_do_not_take_it(spans):
    class OldSession:
        async def call_tool(self, name, arguments=None):
            return CallToolResult(content=[TextContent(text="ok")])

    result = await call_tool(OldSession(), "ping")
    assert result_text(result) == "ok"
    [client] = spans.get_finished_spans()
    assert client.attributes[C.TOOL_CALL_ARGUMENTS] == "{}"


async def test_protocol_errors_raise_and_fail_the_span(spans):
    class BrokenSession:
        async def call_tool(self, name, arguments=None, *, meta=None):
            raise ConnectionError("connection closed")

    with pytest.raises(ConnectionError):
        await call_tool(BrokenSession(), "ping")
    [client] = [span_to_record(s) for s in spans.get_finished_spans()]
    assert client.is_error
    assert client.attributes[C.ERROR_TYPE] == "ConnectionError"


async def test_error_text_is_redacted_like_other_content(spans):
    text = "no account for ann@example.com"
    session = FakeSession(
        CallToolResult(content=[TextContent(text=text)], is_error=True)
    )
    redaction.enable("email")
    try:
        await call_tool(session, "find_account", {"name": "Ann"})
    finally:
        redaction.clear()
    [client] = [span_to_record(s) for s in spans.get_finished_spans()]
    assert client.status_message == "no account for [REDACTED:email]"
    assert "ann@example.com" not in client.attributes[C.TOOL_CALL_RESULT]


def test_results_are_read_from_models_and_wire_dicts():
    model = CallToolResult(
        content=[TextContent(text="a"), ImageContent(data="", mime_type="image/png")],
        is_error=True,
    )
    assert result_text(model) == "a\n[image]"
    assert result_is_error(model) and result_value(model) == "a\n[image]"
    wire = {"content": [], "structuredContent": {"n": 1}, "isError": False}
    assert result_value(wire) == {"n": 1} and not result_is_error(wire)
    # Only a literal true counts, like the SDK's own server span.
    assert not result_is_error({"content": [], "isError": "true"})


async def test_traced_client_names_the_server_and_passes_through(spans):
    server = instrument_server(make_server(), server_name="orders-v2")
    async with Client(server, mode="legacy") as client:
        traced = TracedMCPClient(client, server_name="orders-prod")
        tools = await traced.list_tools()
        assert {t.name for t in tools.tools} >= {"lookup_order", "cancel_order"}
        await traced.call_tool("lookup_order", {"order_id": "B2"})
        assert traced.server_info.name == "orders"  # delegated to the client

    records = [span_to_record(s) for s in spans.get_finished_spans()]
    client_span = one(
        records, "execute_tool lookup_order", **{C.AEG_MCP_SIDE: "client"}
    )
    server_span = one(
        records, "execute_tool lookup_order", **{C.AEG_MCP_SIDE: "server"}
    )
    assert client_span.attributes[C.AEG_MCP_SERVER] == "orders-prod"
    assert server_span.attributes[C.AEG_MCP_SERVER] == "orders-v2"


def test_instrument_server_is_idempotent_and_checks_the_sdk():
    server = make_server()
    instrument_server(server)
    instrument_server(server, server_name="renamed")
    ours = [m for m in server.middleware if isinstance(m, ToolTracingMiddleware)]
    assert len(ours) == 1 and ours[0].server_name == "renamed"
    # Innermost, so it nests inside the SDK's SERVER span.
    assert server.middleware[-1] is ours[0]
    with pytest.raises(TypeError, match="middleware"):
        instrument_server(object())


# --- across processes -------------------------------------------------------- #

SERVER_SCRIPT = textwrap.dedent(
    '''
    import sys

    from mcp.server.mcpserver import MCPServer

    from agent_eval_gates.tracing.mcp import serve_stdio

    server = MCPServer("orders")


    @server.tool()
    def lookup_order(order_id: str) -> dict[str, str]:
        """Look up an order."""
        return {"order_id": order_id, "status": "shipped"}


    serve_stdio(server, service_name="orders-mcp", store=sys.argv[1])
    '''
)


def _can_spawn() -> bool:
    try:
        subprocess.run([sys.executable, "-c", "pass"], check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


async def test_stdio_server_process_writes_into_the_same_trace(tmp_path, trace_db):
    if not _can_spawn():
        pytest.skip("cannot spawn a subprocess in this environment")
    script = tmp_path / "orders_server.py"
    script.write_text(SERVER_SCRIPT)
    params = StdioServerParameters(
        command=sys.executable, args=[str(script), str(trace_db)], cwd=str(tmp_path)
    )
    log_path = tmp_path / "server.log"
    with log_path.open("w") as errlog:
        with anyio.fail_after(60):
            async with (
                stdio_client(params, errlog=errlog) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                with agent_span("support") as root:
                    result = await call_tool(
                        session, "lookup_order", {"order_id": "A1"}
                    )
    assert result.structured_content == {"order_id": "A1", "status": "shipped"}, (
        log_path.read_text()
    )

    trace_id = format_trace_id(root.span.get_span_context().trace_id)
    store = TraceStore(trace_db)
    try:
        records = store.spans(trace_id)
    finally:
        store.close()
    assert {r.service for r in records} == {"tests", "orders-mcp"}, log_path.read_text()
    client = one(records, "execute_tool lookup_order", **{C.AEG_MCP_SIDE: "client"})
    send = one(records, "MCP send tools/call lookup_order")
    sdk_server = one(records, "tools/call lookup_order")
    server_tool = one(
        records, "execute_tool lookup_order", **{C.AEG_MCP_SIDE: "server"}
    )
    assert client.service == send.service == "tests"
    assert sdk_server.service == server_tool.service == "orders-mcp"
    assert send.parent_span_id == client.span_id
    assert sdk_server.parent_span_id == send.span_id  # crossed the process boundary
    assert server_tool.parent_span_id == sdk_server.span_id
    [call] = tool_calls(records)
    assert call.transport == C.TRANSPORT_MCP
    assert call.result == {"order_id": "A1", "status": "shipped"}
