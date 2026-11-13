"""An in-process span processor that keeps finished spans by trace id.

The eval runner uses it to read each case's trace straight from memory: no
exporter, flush or store round-trip is needed to score tool calls.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import cast

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.trace import SpanContext, format_trace_id

from agent_eval_gates.tracing.sdk import ROUTER, add_span_processor
from agent_eval_gates.tracing.store import SpanRecord, span_to_record


class SpanCollector(SpanProcessor):
    """Collects spans only for trace ids it was asked to ``watch``."""

    def __init__(self) -> None:
        self._spans: dict[str, list[SpanRecord]] = defaultdict(list)
        self._watched: set[str] = set()
        self._lock = threading.Lock()

    def watch(self, trace_id: str) -> None:
        with self._lock:
            self._watched.add(trace_id)

    def pop(self, trace_id: str) -> list[SpanRecord]:
        with self._lock:
            self._watched.discard(trace_id)
            return self._spans.pop(trace_id, [])

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        # A finished SDK span always carries its context.
        context = cast(SpanContext, span.get_span_context())
        trace_id = format_trace_id(context.trace_id)
        with self._lock:
            if trace_id not in self._watched:
                return
        record = span_to_record(span)
        with self._lock:
            self._spans[trace_id].append(record)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


_COLLECTOR: SpanCollector | None = None
_INSTALL_LOCK = threading.Lock()


def collector() -> SpanCollector:
    """The process's collector, attached to the global SDK provider once."""
    global _COLLECTOR
    with _INSTALL_LOCK:
        if _COLLECTOR is None or _COLLECTOR not in ROUTER.processors:
            # (Re)attach after reset_tracing() removed it.
            _COLLECTOR = SpanCollector()
            add_span_processor(_COLLECTOR)
        return _COLLECTOR
