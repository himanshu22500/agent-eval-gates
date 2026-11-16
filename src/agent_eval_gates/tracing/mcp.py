"""MCP tool calls as part of the agent's trace, on both sides of the wire.

The mcp SDK (2.x) already emits OpenTelemetry spans: the client dispatcher
opens ``MCP send tools/call {tool}`` (CLIENT) and injects W3C trace context
into ``params._meta`` (SEP-414); the server's built-in middleware opens
``tools/call {tool}`` (SERVER) under the extracted context. Those spans say a
request happened, not what the agent did: they carry no arguments, no result,
and a tool that answered with an error result looks fine on the client side.

This module adds the contract's ``execute_tool`` spans around them::

    execute_tool {tool}            CLIENT    ours: args, result, error (call_tool)
    └── MCP send tools/call {tool} CLIENT    mcp SDK
        └── tools/call {tool}      SERVER    mcp SDK, server process
            └── execute_tool {tool} INTERNAL ours: aeg.mcp.side=server

The client span is what evals read (``tree.tool_calls`` counts the outermost
``execute_tool`` span once); the server span is what a server owner reads.
Both work without the other, and on SDKs without the built-in spans: the
client injects the trace context itself, and the server extracts it from
``_meta`` when no span is current.

    async with ClientSession(read, write) as session:
        await session.initialize()
        result = await call_tool(session, "lookup_order", {"order_id": "A1"})

    server = MCPServer("orders")
    ...
    serve_stdio(server, service_name="orders-mcp")   # in the server process
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import propagate, trace
from opentelemetry.trace import SpanKind

from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing import redaction
from agent_eval_gates.tracing.sdk import (
    CONFIG,
    SpanHandle,
    flush_tracing,
    setup_tracing,
    tool_span,
)

SIDE_CLIENT = "client"
SIDE_SERVER = "server"
_TOOLS_CALL = "tools/call"
_GENERIC_ERROR = "tool returned an error"


# --- reading results ----------------------------------------------------------- #


def _field(result: Any, *names: str) -> Any:
    """The first present field of a result model or its wire dict.

    The client gets a ``CallToolResult`` model (snake_case on mcp 2.x,
    camelCase on 1.x); server middleware gets the serialized wire dict.
    """
    for name in names:
        if isinstance(result, Mapping):
            if name in result:
                return result[name]
        else:
            value = getattr(result, name, None)
            if value is not None:
                return value
    return None


def _block_text(block: Any) -> str:
    kind = _field(block, "type")
    text = _field(block, "text")
    if kind == "text" and isinstance(text, str):
        return text
    return f"[{kind or 'content'}]"


def result_text(result: Any) -> str:
    """A tool result's content blocks as one string (non-text blocks as ``[type]``)."""
    content = _field(result, "content") or []
    return "\n".join(_block_text(block) for block in content)


def result_value(result: Any) -> Any:
    """What a tool call returned: its structured content if any, else its text."""
    structured = _field(result, "structured_content", "structuredContent")
    return structured if structured is not None else result_text(result)


def result_is_error(result: Any) -> bool:
    """Whether a ``tools/call`` result is an error result (``isError: true``).

    Matched as a literal ``True``, like the SDK's own server span, so only
    shapes that reach the wire as an error count.
    """
    return _field(result, "is_error", "isError") is True


def _is_tool_result(result: Any) -> bool:
    return _field(result, "content") is not None


def record_result(handle: SpanHandle, result: Any) -> None:
    """Record a ``tools/call`` result on a tool span; an error result fails it.

    Error results are recorded, not raised: the model sees them and may
    recover, so the agent run goes on, but the trace must show the failure.
    The error text becomes the status message, so it is treated as content:
    generic with capture off, and passed through the active redactors.
    """
    if not handle.span.is_recording() or not _is_tool_result(result):
        # Sampled out, or e.g. an input-required interim result.
        return
    handle.set_result(result_value(result))
    if result_is_error(result):
        text = result_text(result) if CONFIG.capture_content else ""
        if text and redaction.active():
            text = redaction.apply(text)
        handle.fail(text or _GENERIC_ERROR)


# --- client -------------------------------------------------------------------- #


def _session_server_name(session: Any) -> str | None:
    """The server's self-reported name, when the session knows it."""
    try:
        info = getattr(session, "server_info", None)
    except RuntimeError:  # mcp.Client outside its context manager
        return None
    name = getattr(info, "name", None)
    return name if isinstance(name, str) and name else None


def _protocol_version(session: Any) -> str | None:
    try:
        version = getattr(session, "protocol_version", None)
    except RuntimeError:
        return None
    return version if isinstance(version, str) else None


def _accepts_meta(call: Any) -> bool:
    """Whether ``session.call_tool`` takes ``meta=`` (mcp >= 1.x late releases)."""
    try:
        parameters = inspect.signature(call).parameters
    except (TypeError, ValueError):
        return True
    return "meta" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


async def call_tool(
    session: Any,
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    server_name: str | None = None,
    call_id: str | None = None,
    **kwargs: Any,
) -> Any:
    """Call an MCP tool inside an ``execute_tool {name}`` CLIENT span.

    ``session`` is an ``mcp.ClientSession`` or an ``mcp.Client`` (anything
    with ``call_tool(name, arguments, ..., meta=...)``); extra keyword
    arguments go to it unchanged. The current trace context is injected into
    the request's ``_meta``. On mcp 2.x the SDK re-injects it from its own
    ``MCP send`` span, which is more precise; on SDKs without SEP-414 ours
    is what links the server's spans into this trace.

    An error result (``is_error``) marks the span failed and is returned, not
    raised. Protocol errors (unknown tool on a low-level server, a closed
    connection, a timeout) raise as usual and fail the span too.
    """
    with tool_span(
        name,
        arguments=arguments if arguments is not None else {},
        call_id=call_id,
        transport=C.TRANSPORT_MCP,
        kind=SpanKind.CLIENT,
        attributes={
            C.AEG_MCP_SERVER: server_name or _session_server_name(session),
            C.AEG_MCP_SIDE: SIDE_CLIENT,
            C.MCP_METHOD: _TOOLS_CALL,
            C.MCP_PROTOCOL_VERSION: _protocol_version(session),
        },
    ) as handle:
        if _accepts_meta(session.call_tool):
            meta = dict(kwargs.pop("meta", None) or {})
            propagate.inject(meta)
            kwargs["meta"] = meta
        result = await session.call_tool(name, arguments, **kwargs)
        record_result(handle, result)
    return result


class TracedMCPClient:
    """An MCP session bound to a server name, with traced tool calls.

    ``list_tools`` and anything else are passed straight to the session: the
    SDK's own ``MCP send`` spans cover them, and only tool calls are part of
    what the agent did.
    """

    def __init__(self, session: Any, server_name: str | None = None) -> None:
        self.session = session
        self.server_name = server_name

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        return await call_tool(
            self.session, name, arguments, server_name=self.server_name, **kwargs
        )

    async def list_tools(self, **kwargs: Any) -> Any:
        return await self.session.list_tools(**kwargs)

    def __getattr__(self, attribute: str) -> Any:
        return getattr(self.session, attribute)


# --- server -------------------------------------------------------------------- #


def _parent_from_meta(meta: Any) -> otel_context.Context | None:
    """The caller's trace context from ``_meta``, or ``None`` if it has none."""
    if not isinstance(meta, Mapping) or not meta:
        return None
    try:
        parent = propagate.extract(dict(meta))
    except (TypeError, ValueError):
        return None
    if not trace.get_current_span(parent).get_span_context().is_valid:
        return None
    return parent


class ToolTracingMiddleware:
    """Server middleware: an ``execute_tool`` span around each ``tools/call``.

    Added innermost (after the SDK's OpenTelemetry middleware), so on mcp 2.x
    the span nests under the SDK's ``tools/call {tool}`` SERVER span. The
    request is not touched; only the span is added.
    """

    def __init__(self, server_name: str | None = None) -> None:
        self.server_name = server_name

    async def __call__(self, ctx: Any, call_next: Any) -> Any:
        params = getattr(ctx, "params", None) or {}
        name = params.get("name") if isinstance(params, Mapping) else None
        if getattr(ctx, "method", None) != _TOOLS_CALL or not isinstance(name, str):
            return await call_next(ctx)

        token = None
        if not trace.get_current_span().get_span_context().is_valid:
            # No SDK server span (an SDK without built-in OTel, or it was
            # removed): parent on the caller's context from `_meta` instead.
            meta = getattr(ctx, "meta", None)
            if meta is None and isinstance(params, Mapping):
                meta = params.get("_meta")
            parent = _parent_from_meta(meta)
            if parent is not None:
                token = otel_context.attach(parent)
        try:
            arguments = params.get("arguments")
            request_id = getattr(ctx, "request_id", None)
            with tool_span(
                name,
                arguments=arguments if arguments is not None else {},
                transport=C.TRANSPORT_MCP,
                attributes={
                    C.AEG_MCP_SIDE: SIDE_SERVER,
                    C.AEG_MCP_SERVER: self.server_name,
                    C.MCP_METHOD: _TOOLS_CALL,
                    C.JSONRPC_REQUEST_ID: (
                        str(request_id) if request_id is not None else None
                    ),
                },
            ) as handle:
                result = await call_next(ctx)
                record_result(handle, result)
                return result
        finally:
            if token is not None:
                otel_context.detach(token)


def instrument_server(server: Any, *, server_name: str | None = None) -> Any:
    """Add ``ToolTracingMiddleware`` to an ``MCPServer`` or low-level ``Server``.

    Idempotent: a second call only updates the server name. Returns the
    server. Needs an mcp SDK with server middleware (2.x).
    """
    chain = getattr(server, "middleware", None)
    if not isinstance(chain, list):
        raise TypeError(
            f"{type(server).__name__} has no middleware list; instrument_server "
            "needs mcp>=2 (MCPServer or mcp.server.lowlevel.Server)"
        )
    name = server_name or getattr(server, "name", None)
    for middleware in chain:
        if isinstance(middleware, ToolTracingMiddleware):
            middleware.server_name = name
            return server
    chain.append(ToolTracingMiddleware(name))
    return server


async def _run_lowlevel_stdio(server: Any) -> None:
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream, server.create_initialization_options()
        )


def serve_stdio(
    server: Any,
    *,
    service_name: str,
    store: str | Path | None = None,
    server_name: str | None = None,
) -> None:
    """Run an MCP server on stdio with its spans going to the trace store.

    For a short-lived server process launched by a client: each span is
    exported as it ends (``batch=False``), so nothing is lost when the client
    closes stdin and the process exits. ``store`` defaults to
    ``$AEG_TRACE_STORE`` (set it to an empty string for no store); note that MCP stdio clients pass only a small safe
    environment to the server, so set it in the client's server ``env``.
    JSONL and OTLP exporters and the content switch follow the settings too.
    """
    import anyio

    from agent_eval_gates.config import get_settings

    settings = get_settings()
    if store is None:
        # AEG_TRACE_STORE set to "" turns the store off (no SQLite exporter).
        store = (
            None if os.environ.get("AEG_TRACE_STORE") == "" else settings.trace_store
        )
    setup_tracing(
        service_name,
        store=store or None,
        jsonl=settings.trace_jsonl,
        otlp_endpoint=settings.otlp_endpoint or None,
        capture_content=settings.capture_content,
        batch=False,
    )
    instrument_server(server, server_name=server_name)
    try:
        if hasattr(server, "run_stdio_async"):
            anyio.run(server.run_stdio_async)
        else:
            anyio.run(_run_lowlevel_stdio, server)
    finally:
        flush_tracing()


__all__ = [
    "SIDE_CLIENT",
    "SIDE_SERVER",
    "ToolTracingMiddleware",
    "TracedMCPClient",
    "call_tool",
    "instrument_server",
    "record_result",
    "result_is_error",
    "result_text",
    "result_value",
    "serve_stdio",
]
