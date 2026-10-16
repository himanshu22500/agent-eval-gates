"""Decorators and context managers that emit the tracing contract's spans.

Instrumentation only uses the OpenTelemetry *API*, so it costs next to nothing
until an application configures the SDK (``setup_tracing``). Then spans go to
any mix of exporters: the local SQLite store, JSONL, OTLP, the console.

    setup_tracing("support-agent", store=".aeg/traces.db")

    @agent("support-agent")
    async def answer(question: str) -> str: ...

    @tool()
    def lookup_order(order_id: str) -> dict: ...

    with retrieval_span("kb", query=q) as span:
        docs = search(q)
        span.set_documents(docs)
"""

from __future__ import annotations

import functools
import inspect
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from agent_eval_gates import __version__
from agent_eval_gates.tracing import conventions as C

F = TypeVar("F", bound=Callable[..., Any])

TRACER_NAME = "agent_eval_gates"


class _Config:
    # Record prompts, arguments and outputs on spans (the fix loop needs them).
    capture_content: bool = True
    # Longest attribute value kept; longer values are cut with a marker.
    max_attribute_chars: int = 16_000


CONFIG = _Config()


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME, __version__)


def to_attribute(value: Any) -> str:
    """A JSON string for an attribute value, cut to ``max_attribute_chars``."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = repr(value)
    limit = CONFIG.max_attribute_chars
    if len(text) > limit:
        text = text[:limit] + f"…[truncated {len(text) - limit} chars]"
    return text


def _json_attribute(value: Any) -> str:
    """Like ``to_attribute`` but always JSON, so strings round-trip as strings."""
    try:
        text = json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        text = json.dumps(repr(value))
    limit = CONFIG.max_attribute_chars
    if len(text) > limit:
        text = json.dumps(text[:limit] + f"…[truncated {len(text) - limit} chars]")
    return text


class SpanHandle:
    """A thin helper over an OTel span with the contract's setters."""

    def __init__(self, span: Span) -> None:
        self.span = span

    def set_attribute(self, key: str, value: Any) -> None:
        self.span.set_attribute(key, value)

    def set_output(self, value: Any) -> None:
        """An agent run's output (``aeg.output``)."""
        if CONFIG.capture_content:
            self.span.set_attribute(C.AEG_OUTPUT, _json_attribute(value))

    def set_result(self, value: Any) -> None:
        """A tool call's result (``gen_ai.tool.call.result``)."""
        if CONFIG.capture_content:
            self.span.set_attribute(C.TOOL_CALL_RESULT, _json_attribute(value))

    def set_output_messages(self, text: str) -> None:
        """An LLM call's reply, as ``gen_ai.output.messages``."""
        if CONFIG.capture_content:
            messages = [
                {
                    "role": "assistant",
                    "parts": [{"type": "text", "content": text}],
                    "finish_reason": "stop",
                }
            ]
            self.span.set_attribute(C.OUTPUT_MESSAGES, to_attribute(messages))

    def set_documents(self, documents: Any) -> None:
        """Retrieved documents: ids and scores (``gen_ai.retrieval.documents``)."""
        documents = list(documents or [])
        self.span.set_attribute(C.AEG_RETRIEVAL_COUNT, len(documents))
        if CONFIG.capture_content:
            self.span.set_attribute(C.RETRIEVAL_DOCUMENTS, to_attribute(documents))

    def record_usage(
        self, input_tokens: int | None = None, output_tokens: int | None = None
    ) -> None:
        if input_tokens is not None:
            self.span.set_attribute(C.USAGE_INPUT_TOKENS, input_tokens)
        if output_tokens is not None:
            self.span.set_attribute(C.USAGE_OUTPUT_TOKENS, output_tokens)

    def fail(self, error: BaseException | str) -> None:
        """Mark the span failed without raising (e.g. a tool returned an error)."""
        if isinstance(error, BaseException):
            self.span.record_exception(error)
            self.span.set_attribute(C.ERROR_TYPE, type(error).__qualname__)
            message = str(error)
        else:
            self.span.set_attribute(C.ERROR_TYPE, "tool_error")
            message = error
        self.span.set_status(Status(StatusCode.ERROR, message[:500]))


@contextmanager
def _span(
    name: str, *, kind: SpanKind, attributes: dict[str, Any]
) -> Iterator[SpanHandle]:
    tracer = get_tracer()
    # The exception is recorded here (once, with error.type) rather than by
    # start_as_current_span, so the status message stays short.
    with tracer.start_as_current_span(
        name,
        kind=kind,
        attributes={k: v for k, v in attributes.items() if v is not None},
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        handle = SpanHandle(span)
        try:
            yield handle
        except BaseException as exc:
            if not isinstance(exc, GeneratorExit):
                handle.fail(exc)
            raise


@contextmanager
def agent_span(
    name: str,
    *,
    input: Any = None,
    agent_id: str | None = None,
    version: str | None = None,
    conversation_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """One agent run: ``invoke_agent {name}``."""
    attrs: dict[str, Any] = {
        C.OPERATION: C.OP_INVOKE_AGENT,
        C.AGENT_NAME: name,
        C.AGENT_ID: agent_id,
        C.AGENT_VERSION: version,
        C.CONVERSATION_ID: conversation_id,
        **(attributes or {}),
    }
    if CONFIG.capture_content and input is not None:
        attrs[C.AEG_INPUT] = _json_attribute(input)
    with _span(
        f"{C.OP_INVOKE_AGENT} {name}", kind=SpanKind.INTERNAL, attributes=attrs
    ) as h:
        yield h


@contextmanager
def llm_span(
    *,
    model: str,
    provider: str = "anthropic",
    system: str = "",
    prompt: str | None = None,
    purpose: str = "",
    attributes: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """One model call: ``chat {model}``."""
    attrs: dict[str, Any] = {
        C.OPERATION: C.OP_CHAT,
        C.PROVIDER: provider,
        C.REQUEST_MODEL: model,
        C.AEG_LLM_PURPOSE: purpose or None,
        **(attributes or {}),
    }
    if CONFIG.capture_content:
        if system:
            attrs[C.SYSTEM_INSTRUCTIONS] = to_attribute(
                [{"type": "text", "content": system}]
            )
        if prompt is not None:
            attrs[C.INPUT_MESSAGES] = to_attribute(
                [{"role": "user", "parts": [{"type": "text", "content": prompt}]}]
            )
    with _span(f"{C.OP_CHAT} {model}", kind=SpanKind.CLIENT, attributes=attrs) as h:
        yield h


@contextmanager
def tool_span(
    name: str,
    *,
    arguments: Any = None,
    call_id: str | None = None,
    transport: str = C.TRANSPORT_LOCAL,
    tool_type: str = "function",
    description: str | None = None,
    kind: SpanKind = SpanKind.INTERNAL,
    attributes: dict[str, Any] | None = None,
) -> Iterator[SpanHandle]:
    """One tool execution: ``execute_tool {name}``."""
    attrs: dict[str, Any] = {
        C.OPERATION: C.OP_EXECUTE_TOOL,
        C.TOOL_NAME: name,
        C.TOOL_TYPE: tool_type,
        C.TOOL_CALL_ID: call_id,
        C.TOOL_DESCRIPTION: description,
        C.AEG_TOOL_TRANSPORT: transport,
        **(attributes or {}),
    }
    if CONFIG.capture_content and arguments is not None:
        attrs[C.TOOL_CALL_ARGUMENTS] = _json_attribute(arguments)
    with _span(f"{C.OP_EXECUTE_TOOL} {name}", kind=kind, attributes=attrs) as h:
        yield h


@contextmanager
def retrieval_span(
    source: str, *, query: str | None = None, attributes: dict[str, Any] | None = None
) -> Iterator[SpanHandle]:
    """One retrieval: ``retrieval {source}``."""
    attrs: dict[str, Any] = {
        C.OPERATION: C.OP_RETRIEVAL,
        C.DATA_SOURCE_ID: source,
        **(attributes or {}),
    }
    if CONFIG.capture_content and query is not None:
        attrs[C.RETRIEVAL_QUERY] = query
    with _span(
        f"{C.OP_RETRIEVAL} {source}", kind=SpanKind.CLIENT, attributes=attrs
    ) as h:
        yield h


# --- decorators -------------------------------------------------------------- #


def _bound_arguments(fn: Callable[..., Any], args: tuple, kwargs: dict) -> Any:
    """The call's arguments: the value itself for a one-argument function,
    else a name → value dict (``self``/``cls`` left out)."""
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
    except TypeError:
        return {"args": list(args), "kwargs": kwargs}
    bound.apply_defaults()
    values = {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
    if len(values) == 1:
        return next(iter(values.values()))
    return values


def _decorate(fn: F, open_span: Callable[[Any], Any], on_result: str) -> F:
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            with open_span(_bound_arguments(fn, args, kwargs)) as handle:
                result = await fn(*args, **kwargs)
                getattr(handle, on_result)(result)
                return result

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with open_span(_bound_arguments(fn, args, kwargs)) as handle:
            result = fn(*args, **kwargs)
            getattr(handle, on_result)(result)
            return result

    return wrapper  # type: ignore[return-value]


def agent(name: str | None = None, **span_kwargs: Any) -> Callable[[F], F]:
    """Trace each call as an agent run; arguments → input, return → output."""

    def wrap(fn: F) -> F:
        agent_name = name or fn.__name__
        return _decorate(
            fn,
            lambda arguments: agent_span(agent_name, input=arguments, **span_kwargs),
            "set_output",
        )

    return wrap


def tool(name: str | None = None, **span_kwargs: Any) -> Callable[[F], F]:
    """Trace each call as a tool execution; arguments → arguments, return → result."""

    def wrap(fn: F) -> F:
        tool_name = name or fn.__name__
        description = (
            span_kwargs.pop("description", None)
            or (inspect.getdoc(fn) or "").split("\n")[0]
            or None
        )

        def open_span(arguments: Any) -> Any:
            if not isinstance(arguments, dict):
                params = [
                    p
                    for p in inspect.signature(fn).parameters
                    if p not in ("self", "cls")
                ]
                arguments = {params[0]: arguments} if params else {}
            return tool_span(
                tool_name, arguments=arguments, description=description, **span_kwargs
            )

        return _decorate(fn, open_span, "set_result")

    return wrap


def retrieval(source: str | None = None) -> Callable[[F], F]:
    """Trace each call as a retrieval; the first argument is the query and the
    return value (a list) the documents."""

    def wrap(fn: F) -> F:
        source_name = source or fn.__name__

        def open_span(arguments: Any) -> Any:
            query = arguments if isinstance(arguments, str) else None
            if isinstance(arguments, dict):
                query = next(
                    (v for v in arguments.values() if isinstance(v, str)), None
                )
            return retrieval_span(source_name, query=query)

        return _decorate(fn, open_span, "set_documents")

    return wrap


# --- setup -------------------------------------------------------------------- #


class _Router(SpanProcessor):
    """The one processor agent-eval-gates adds to the global provider.

    OpenTelemetry allows one global provider per process, and libraries (the
    mcp SDK among them) cache tracers from it. So exporters are attached here
    instead, where ``reset_tracing`` can swap them without a new provider.
    """

    def __init__(self) -> None:
        self._processors: tuple[SpanProcessor, ...] = ()
        self._lock = threading.Lock()

    @property
    def processors(self) -> tuple[SpanProcessor, ...]:
        return self._processors

    def add(self, processor: SpanProcessor) -> None:
        with self._lock:
            self._processors = (*self._processors, processor)

    def clear(self) -> None:
        with self._lock:
            old, self._processors = self._processors, ()
        for processor in old:
            processor.shutdown()

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        for processor in self._processors:
            processor.on_start(span, parent_context=parent_context)

    def on_end(self, span: ReadableSpan) -> None:
        for processor in self._processors:
            processor.on_end(span)

    def shutdown(self) -> None:
        for processor in self._processors:
            processor.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return all(p.force_flush(timeout_millis) for p in self._processors)


ROUTER = _Router()


def sdk_provider() -> TracerProvider | None:
    """The global tracer provider if it's an SDK provider, else ``None``."""
    provider = trace.get_tracer_provider()
    return provider if isinstance(provider, TracerProvider) else None


def ensure_tracing(service_name: str = "agent") -> TracerProvider:
    """The global SDK provider (created if missing) with the router attached.

    When the application already set its own SDK provider, the router is added
    to it, and its resource (service name) is kept.
    """
    provider = sdk_provider()
    if provider is None:
        provider = TracerProvider(
            resource=Resource.create({C.SERVICE_NAME: service_name})
        )
        trace.set_tracer_provider(provider)
        provider = sdk_provider() or provider
    if not getattr(provider, "_aeg_router", False):
        provider.add_span_processor(ROUTER)
        provider._aeg_router = True  # type: ignore[attr-defined]
    return provider


def add_span_processor(processor: SpanProcessor) -> None:
    ensure_tracing()
    ROUTER.add(processor)


def setup_tracing(
    service_name: str = "agent",
    *,
    store: str | Path | None = None,
    jsonl: str | Path | None = None,
    otlp_endpoint: str | None = None,
    console: bool = False,
    exporters: list[SpanExporter] | None = None,
    capture_content: bool | None = None,
    batch: bool = True,
) -> TracerProvider:
    """Configure the OpenTelemetry SDK with the given exporters.

    Exporters add up across calls; ``reset_tracing`` removes them. ``batch=
    False`` exports each span as it ends (for short-lived processes, such as
    an MCP server on stdio, and for tests).
    """
    if capture_content is not None:
        CONFIG.capture_content = capture_content
    processor_cls = BatchSpanProcessor if batch else SimpleSpanProcessor
    chosen: list[SpanExporter] = list(exporters or [])
    if store:
        from agent_eval_gates.tracing.store import SQLiteSpanExporter

        chosen.append(SQLiteSpanExporter(store))
    if jsonl:
        from agent_eval_gates.tracing.store import JSONLSpanExporter

        chosen.append(JSONLSpanExporter(jsonl))
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        chosen.append(OTLPSpanExporter(endpoint=otlp_endpoint))
    if console:
        chosen.append(ConsoleSpanExporter())
    provider = ensure_tracing(service_name)
    for exporter in chosen:
        ROUTER.add(processor_cls(exporter))
    return provider


def reset_tracing() -> None:
    """Flush and remove every exporter added by ``setup_tracing``."""
    ROUTER.force_flush()
    ROUTER.clear()


def flush_tracing(timeout_millis: int = 10_000) -> None:
    ROUTER.force_flush(timeout_millis)
