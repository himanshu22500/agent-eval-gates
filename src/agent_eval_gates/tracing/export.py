"""The export pipeline: batching, retry with backoff, and fail-open behaviour.

Tracing must never break or stall the application it observes. So the hot
path (``on_end``) only appends to a bounded in-memory queue; a background
thread drains it in batches. When the queue is full, new spans are dropped and
counted (the app never blocks on a slow exporter). When an export fails or
raises, the batch is retried with exponential backoff and jitter, then
dropped and counted. Exceptions never propagate into the application.

``stats()`` reports what happened to every span, so drops are visible instead
of silent (OpenTelemetry's stock ``BatchSpanProcessor`` discards the oldest
spans without a counter).
"""

from __future__ import annotations

import collections
import logging
import random
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

_LOG = logging.getLogger(__name__)


@dataclass
class ExportStats:
    received: int = 0
    exported: int = 0
    dropped_queue_full: int = 0
    dropped_export_failed: int = 0
    retries: int = 0
    batches: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


class ResilientBatchSpanProcessor(SpanProcessor):
    """A batching span processor that retries, counts drops, and fails open."""

    def __init__(
        self,
        exporter: SpanExporter,
        *,
        max_queue_size: int = 50_000,
        max_batch_size: int = 2_048,
        schedule_delay_ms: int = 250,
        max_retries: int = 5,
        backoff_base_s: float = 0.05,
        backoff_max_s: float = 5.0,
        seed: int | None = None,
    ) -> None:
        if max_queue_size <= 0 or max_batch_size <= 0:
            raise ValueError("queue and batch sizes must be positive")
        self.exporter = exporter
        self.max_queue_size = max_queue_size
        self.max_batch_size = min(max_batch_size, max_queue_size)
        self.schedule_delay_s = schedule_delay_ms / 1000
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.stats = ExportStats()
        self._queue: collections.deque[ReadableSpan] = collections.deque()
        self._cond = threading.Condition(threading.Lock())
        self._idle = threading.Condition(threading.Lock())
        self._in_flight = 0
        self._flush_requested = False
        self._shutdown = threading.Event()
        self._rng = random.Random(seed)
        self._warned = False
        self._thread = threading.Thread(
            target=self._run, name="aeg-span-export", daemon=True
        )
        self._thread.start()

    # --- hot path ---------------------------------------------------------- #

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        if self._shutdown.is_set() or not span.context.trace_flags.sampled:
            return
        with self._cond:
            if len(self._queue) >= self.max_queue_size:
                self.stats.dropped_queue_full += 1
                if not self._warned:
                    self._warned = True
                    _LOG.warning(
                        "span export queue full (%d): dropping spans; "
                        "see ExportStats.dropped_queue_full",
                        self.max_queue_size,
                    )
                return
            self._queue.append(span)
            self.stats.received += 1
            if len(self._queue) >= self.max_batch_size:
                self._cond.notify()

    # --- worker ------------------------------------------------------------ #

    def _take_batch(self) -> list[ReadableSpan]:
        """Wait for a full batch, the timer, a flush or shutdown; take a batch."""
        with self._cond:
            if (
                len(self._queue) < self.max_batch_size
                and not self._flush_requested
                and not self._shutdown.is_set()
            ):
                self._cond.wait(self.schedule_delay_s)
            count = min(len(self._queue), self.max_batch_size)
            batch = [self._queue.popleft() for _ in range(count)]
            if not self._queue:
                self._flush_requested = False
            self._in_flight = len(batch)
            return batch

    def _run(self) -> None:
        while True:
            batch = self._take_batch()
            if batch:
                self._export(batch)
            with self._idle:
                self._in_flight = 0
                self._idle.notify_all()
            if self._shutdown.is_set():
                with self._cond:
                    if not self._queue:
                        return

    def _export(self, batch: Sequence[ReadableSpan]) -> None:
        attempt = 0
        while True:
            try:
                result = self.exporter.export(batch)
            except Exception:  # fail open: an exporter bug must not escape
                _LOG.exception("span exporter raised; will retry")
                result = SpanExportResult.FAILURE
            if result is SpanExportResult.SUCCESS:
                self.stats.exported += len(batch)
                self.stats.batches += 1
                return
            attempt += 1
            if attempt > self.max_retries or self._shutdown.is_set():
                self.stats.dropped_export_failed += len(batch)
                _LOG.warning(
                    "dropping %d spans after %d failed export attempts",
                    len(batch),
                    attempt,
                )
                return
            self.stats.retries += 1
            delay = min(self.backoff_max_s, self.backoff_base_s * 2 ** (attempt - 1))
            # Jitter (50-100% of the delay) spreads retries from many processes.
            time.sleep(delay * (0.5 + self._rng.random() / 2))

    # --- control ----------------------------------------------------------- #

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        deadline = time.monotonic() + timeout_millis / 1000
        while time.monotonic() < deadline:
            with self._cond:
                pending = len(self._queue)
                if pending:
                    self._flush_requested = True
                    self._cond.notify()
            with self._idle:
                if not pending and self._in_flight == 0:
                    return True
                self._idle.wait(min(0.05, max(0.0, deadline - time.monotonic())))
        return False

    def shutdown(self) -> None:
        if self._shutdown.is_set():
            return
        self.force_flush()
        self._shutdown.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=5)
        try:
            self.exporter.shutdown()
        except Exception:  # pragma: no cover - fail open
            _LOG.exception("span exporter shutdown raised")
