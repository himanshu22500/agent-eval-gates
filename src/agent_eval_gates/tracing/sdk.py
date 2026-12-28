"""Decorators and context managers that emit the tracing contract's spans.

Instrumentation only uses the OpenTelemetry *API*. Until an application
configures the SDK (``setup_tracing``) the spans are non-recording and the
helpers skip all content encoding, so an instrumented library costs little in
an app that doesn't trace. Once configured, spans go to any mix of exporters
(the local SQLite store, JSONL, OTLP, the console) through a batching,
retrying, fail-open pipeline (``export.py``).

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
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.sampling import Decision, Sampler, SamplingResult
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.util.types import Attributes

from agent_eval_gates import __version__
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing import redaction
from agent_eval_gates.tracing.export import ExportStats, ResilientBatchSpanProcessor

F = TypeVar("F", bound=Callable[..., Any])

TRACER_NAME = "agent_eval_gates"


class _Config:
    # Record prompts, arguments and outputs on spans (the fix loop needs them).
    capture_content: bool = True
    # Longest attribute value kept; longer values are cut with a marker.
    max_attribute_chars: int = 16_000


CONFIG = _Config()

# A ProxyTracer: it binds to the global provider on first use after one is
# set, so caching it here is safe and saves a lookup per span.
_TRACER = trace.get_tracer(TRACER_NAME, __version__)


def get_tracer() -> trace.Tracer:
    return _TRACER


def _cut(text: str) -> str:
    limit = CONFIG.max_attribute_chars
    if len(text) > limit:
        text = text[:limit] + f"…[truncated {len(text) - limit} chars]"
    return text


def to_attribute(value: Any) -> str:
    """A string attribute value: text as is, anything else as JSON; cut to
    ``max_attribute_chars`` and passed through the active redactors."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = repr(value)
    text = _cut(text)
    return redaction.apply(text) if redaction.active() else text


def _json_attribute(value: Any) -> str:
    """Like ``to_attribute`` but always JSON, so strings round-trip as strings."""
    try:
        text = json.dumps(value, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        text = json.dumps(repr(value))
    limit = CONFIG.max_attribute_chars
    if len(text) > limit:
        text = json.dumps(text[:limit] + f"…[truncated {len(text) - limit} chars]")
    return redaction.apply(text) if redaction.active() else text


def _capturing(span: Span) -> bool:
    return CONFIG.capture_content and span.is_recording()


class SpanHandle:
    """A thin helper over an OTel span with the contract's setters.

    Content setters do nothing (and encode nothing) when content capture is
    off or the span isn't recording (no SDK, or sampled out)."""

    __slots__ = ("span",)

    def __init__(self, span: Span) -> None:
        self.span = span

    def set_attribute(self, key: str, value: Any) -> None:
        self.span.set_attribute(key, value)

    def set_output(self, value: Any) -> None:
        """An agent run's output (``aeg.output``)."""
        if _capturing(self.span):
            self.span.set_attribute(C.AEG_OUTPUT, _json_attribute(value))

    def set_environment(self, state: Any) -> None:
        """The state an agent run left its environment in (``aeg.environment``).

        Read it from the environment itself (the database, the cloud, a
        simulator) after the run, never from what the agent says it did:
        the ``environment`` scorer exists to compare the two.
        """
        if _capturing(self.span):
            self.span.set_attribute(C.AEG_ENVIRONMENT, _json_attribute(state))

    def set_result(self, value: Any) -> None:
        """A tool call's result (``gen_ai.tool.call.result``)."""
        if _capturing(self.span):
            self.span.set_attribute(C.TOOL_CALL_RESULT, _json_attribute(value))

    def set_output_messages(self, text: str) -> None:
        """An LLM call's reply, as ``gen_ai.output.messages``."""
        if _capturing(self.span):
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
        if not self.span.is_recording():
            return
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


ContentFn = Callable[[], dict[str, Any]]


class _SpanScope:
    """Start a span, make it current, and end it: a class rather than a
    generator context manager, because this is the per-span hot path."""

    __slots__ = ("_attributes", "_content", "_handle", "_kind", "_name", "_token")

    def __init__(
        self,
        name: str,
        kind: SpanKind,
        attributes: dict[str, Any],
        content: ContentFn | None = None,
    ) -> None:
        self._name = name
        self._kind = kind
        self._attributes = attributes
        self._content = content

    def __enter__(self) -> SpanHandle:
        span = _TRACER.start_span(
            self._name,
            kind=self._kind,
            attributes={k: v for k, v in self._attributes.items() if v is not None},
        )
        if self._content is not None and _capturing(span):
            for key, value in self._content().items():
                if value is not None:
                    span.set_attribute(key, value)
        self._token = otel_context.attach(trace.set_span_in_context(span))
        self._handle = SpanHandle(span)
        return self._handle

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> None:
        try:
            if exc is not None and not isinstance(exc, GeneratorExit):
                self._handle.fail(exc)
        finally:
            otel_context.detach(self._token)
            self._handle.span.end()


def agent_span(
    name: str,
    *,
    input: Any = None,
    agent_id: str | None = None,
    version: str | None = None,
    conversation_id: str | None = None,
    attributes: dict[str, Any] | None = None,
    _input_fn: Callable[[], Any] | None = None,
) -> _SpanScope:
    """One agent run: ``invoke_agent {name}``."""
    attrs: dict[str, Any] = {
        C.OPERATION: C.OP_INVOKE_AGENT,
        C.AGENT_NAME: name,
        C.AGENT_ID: agent_id,
        C.AGENT_VERSION: version,
        C.CONVERSATION_ID: conversation_id,
        **(attributes or {}),
    }

    def content() -> dict[str, Any]:
        value = _input_fn() if _input_fn is not None else input
        return {C.AEG_INPUT: _json_attribute(value) if value is not None else None}

    return _SpanScope(f"{C.OP_INVOKE_AGENT} {name}", SpanKind.INTERNAL, attrs, content)


def llm_span(
    *,
    model: str,
    provider: str = "anthropic",
    system: str = "",
    prompt: str | None = None,
    purpose: str = "",
    attributes: dict[str, Any] | None = None,
) -> _SpanScope:
    """One model call: ``chat {model}``."""
    attrs: dict[str, Any] = {
        C.OPERATION: C.OP_CHAT,
        C.PROVIDER: provider,
        C.REQUEST_MODEL: model,
        C.AEG_LLM_PURPOSE: purpose or None,
        **(attributes or {}),
    }

    def content() -> dict[str, Any]:
        return {
            C.SYSTEM_INSTRUCTIONS: to_attribute([{"type": "text", "content": system}])
            if system
            else None,
            C.INPUT_MESSAGES: to_attribute(
                [{"role": "user", "parts": [{"type": "text", "content": prompt}]}]
            )
            if prompt is not None
            else None,
        }

    return _SpanScope(f"{C.OP_CHAT} {model}", SpanKind.CLIENT, attrs, content)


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
    _arguments_fn: Callable[[], Any] | None = None,
) -> _SpanScope:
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

    def content() -> dict[str, Any]:
        value = _arguments_fn() if _arguments_fn is not None else arguments
        return {
            C.TOOL_CALL_ARGUMENTS: _json_attribute(value) if value is not None else None
        }

    return _SpanScope(f"{C.OP_EXECUTE_TOOL} {name}", kind, attrs, content)


def retrieval_span(
    source: str, *, query: str | None = None, attributes: dict[str, Any] | None = None
) -> _SpanScope:
    """One retrieval: ``retrieval {source}``."""
    attrs: dict[str, Any] = {
        C.OPERATION: C.OP_RETRIEVAL,
        C.DATA_SOURCE_ID: source,
        **(attributes or {}),
    }

    def content() -> dict[str, Any]:
        return {C.RETRIEVAL_QUERY: to_attribute(query) if query is not None else None}

    return _SpanScope(f"{C.OP_RETRIEVAL} {source}", SpanKind.CLIENT, attrs, content)


# --- decorators -------------------------------------------------------------- #


def _binder(fn: Callable[..., Any]) -> Callable[[tuple, dict], Any]:
    """A function turning a call's (args, kwargs) into its recorded arguments:
    the value itself for a one-argument function, else a name → value dict
    (``self``/``cls`` left out). The signature is read once, at decoration."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):  # builtins without a signature
        return lambda args, kwargs: {"args": list(args), "kwargs": kwargs}
    params = [p for p in signature.parameters if p not in ("self", "cls")]

    def bind(args: tuple, kwargs: dict) -> Any:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            return {"args": list(args), "kwargs": kwargs}
        bound.apply_defaults()
        values = {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
        if len(values) == 1 and len(params) == 1:
            return next(iter(values.values()))
        return values

    return bind


def _decorate(
    fn: F, open_span: Callable[[tuple, dict], _SpanScope], on_result: str
) -> F:
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            with open_span(args, kwargs) as handle:
                result = await fn(*args, **kwargs)
                getattr(handle, on_result)(result)
                return result

        return async_wrapper  # type: ignore[return-value]

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with open_span(args, kwargs) as handle:
            result = fn(*args, **kwargs)
            getattr(handle, on_result)(result)
            return result

    return wrapper  # type: ignore[return-value]


def agent(name: str | None = None, **span_kwargs: Any) -> Callable[[F], F]:
    """Trace each call as an agent run; arguments → input, return → output."""

    def wrap(fn: F) -> F:
        agent_name = name or fn.__name__
        bind = _binder(fn)
        return _decorate(
            fn,
            lambda args, kwargs: agent_span(
                agent_name, _input_fn=lambda: bind(args, kwargs), **span_kwargs
            ),
            "set_output",
        )

    return wrap


def tool(name: str | None = None, **span_kwargs: Any) -> Callable[[F], F]:
    """Trace each call as a tool execution; arguments → arguments, return → result."""

    def wrap(fn: F) -> F:
        tool_name = name or fn.__name__
        description = span_kwargs.pop("description", None) or (
            (inspect.getdoc(fn) or "").split("\n")[0] or None
        )
        bind = _binder(fn)
        params = [
            p for p in inspect.signature(fn).parameters if p not in ("self", "cls")
        ]

        def arguments(args: tuple, kwargs: dict) -> Any:
            # Tool arguments are always recorded as a name → value object.
            value = bind(args, kwargs)
            return {params[0]: value} if len(params) == 1 else value

        return _decorate(
            fn,
            lambda args, kwargs: tool_span(
                tool_name,
                description=description,
                _arguments_fn=lambda: arguments(args, kwargs),
                **span_kwargs,
            ),
            "set_result",
        )

    return wrap


def retrieval(source: str | None = None) -> Callable[[F], F]:
    """Trace each call as a retrieval; the first string argument is the query
    and the return value (an iterable) the documents."""

    def wrap(fn: F) -> F:
        source_name = source or fn.__name__

        def open_span(args: tuple, kwargs: dict) -> _SpanScope:
            values = [*args, *kwargs.values()]
            query = next((v for v in values if isinstance(v, str)), None)
            return retrieval_span(source_name, query=query)

        return _decorate(fn, open_span, "set_documents")

    return wrap


# --- sampling ------------------------------------------------------------------ #


class AegSampler(Sampler):
    """Parent-based head sampling with eval runs always kept.

    A span with a parent follows the parent's decision (so a trace is whole
    or absent, also across MCP processes). A root span carrying
    ``aeg.eval.run_id`` is always sampled: an eval run must be fully traced.
    Other roots are kept with probability ``ratio``, decided from the trace
    id so every process makes the same call for the same trace.
    """

    _ID_MASK = (1 << 64) - 1

    def __init__(self, ratio: float = 1.0) -> None:
        self.ratio = ratio

    @property
    def ratio(self) -> float:
        return self._ratio

    @ratio.setter
    def ratio(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("sample ratio must be between 0 and 1")
        self._ratio = value
        self._bound = round(value * (self._ID_MASK + 1))

    def should_sample(
        self,
        parent_context: otel_context.Context | None,
        trace_id: int,
        name: str,
        kind: SpanKind | None = None,
        attributes: Attributes = None,
        links: Any = None,
        trace_state: Any = None,
    ) -> SamplingResult:
        parent = trace.get_current_span(parent_context).get_span_context()
        if parent.is_valid:
            sampled = parent.trace_flags.sampled
        elif attributes and C.AEG_EVAL_RUN_ID in attributes:
            sampled = True
        else:
            sampled = (trace_id & self._ID_MASK) < self._bound
        decision = Decision.RECORD_AND_SAMPLE if sampled else Decision.DROP
        return SamplingResult(
            decision, attributes if sampled else None, parent.trace_state
        )

    def get_description(self) -> str:
        return f"AegSampler{{ratio={self._ratio}}}"


SAMPLER = AegSampler(1.0)


# --- setup ---------------------------------------------------------------------- #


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

    A provider created here uses ``SAMPLER``. When the application already set
    its own SDK provider, the router is added to it, and its resource (service
    name) and sampler are kept.
    """
    provider = sdk_provider()
    if provider is None:
        provider = TracerProvider(
            resource=Resource.create({C.SERVICE_NAME: service_name}),
            sampler=SAMPLER,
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
    sample_ratio: float | None = None,
    redact: str | list[str] | None = None,
    queue_size: int | None = None,
    batch_size: int | None = None,
    delay_ms: int | None = None,
    max_retries: int | None = None,
) -> TracerProvider:
    """Configure the OpenTelemetry SDK with the given exporters.

    Exporters add up across calls; ``reset_tracing`` removes them. With
    ``batch`` (the default) each exporter sits behind a
    ``ResilientBatchSpanProcessor``; ``batch=False`` exports each span as it
    ends (short-lived processes such as an MCP server on stdio, and tests).
    Unset options come from settings (``AEG_*``, see ``.env.example``).
    """
    from agent_eval_gates.config import get_settings

    settings = get_settings()
    CONFIG.capture_content = (
        settings.capture_content if capture_content is None else capture_content
    )
    SAMPLER.ratio = settings.sample_ratio if sample_ratio is None else sample_ratio
    names = settings.redact if redact is None else redact
    if isinstance(names, str):
        names = names.split(",")
    redaction.enable(*names)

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
        if batch:
            ROUTER.add(
                ResilientBatchSpanProcessor(
                    exporter,
                    max_queue_size=queue_size or settings.export_queue_size,
                    max_batch_size=batch_size or settings.export_batch_size,
                    schedule_delay_ms=delay_ms or settings.export_delay_ms,
                    max_retries=settings.export_max_retries
                    if max_retries is None
                    else max_retries,
                )
            )
        else:
            ROUTER.add(SimpleSpanProcessor(exporter))
    return provider


def export_stats() -> dict[str, int]:
    """Totals over every batching exporter: received, exported, dropped, retries."""
    total = ExportStats()
    for processor in ROUTER.processors:
        if isinstance(processor, ResilientBatchSpanProcessor):
            for key, value in processor.stats.as_dict().items():
                setattr(total, key, getattr(total, key) + value)
    return total.as_dict()


def reset_tracing() -> None:
    """Flush and remove every exporter added by ``setup_tracing``; turn
    redaction off and sampling back to 100%."""
    ROUTER.force_flush()
    ROUTER.clear()
    redaction.clear()
    SAMPLER.ratio = 1.0


def flush_tracing(timeout_millis: int = 10_000) -> bool:
    return ROUTER.force_flush(timeout_millis)
