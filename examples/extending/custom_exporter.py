"""A custom exporter: POST each batch of finished spans to an HTTP endpoint.

Any OpenTelemetry ``SpanExporter`` works. Pass it to ``setup_tracing``:

    setup_tracing("support-agent", exporters=[WebhookSpanExporter(url)])

and it runs behind a ``ResilientBatchSpanProcessor``, like the built-in
exporters: spans reach ``export`` in batches on a background thread, a
``FAILURE`` result (or an exception) is retried with backoff, and a batch that
still fails is dropped and counted in ``export_stats()``. The application
thread never waits on the endpoint.

The contract for ``export``: return ``SUCCESS`` only when the batch is stored;
return ``FAILURE`` to have it retried. Raising works too, but returning is
clearer.

    uv run python examples/extending/custom_exporter.py
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import httpx
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from agent_eval_gates.tracing.store import span_to_dict


class WebhookSpanExporter(SpanExporter):
    """Sends ``{"spans": [...]}`` (the store's span fields) as one JSON POST."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 5.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url
        self.headers = {"content-type": "application/json", **(headers or {})}
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout_s)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        body = json.dumps(
            {"spans": [span_to_dict(span) for span in spans]},
            default=str,
            ensure_ascii=False,
        )
        try:
            response = self._client.post(self.url, content=body, headers=self.headers)
        except httpx.HTTPError:
            return SpanExportResult.FAILURE  # retried with backoff
        if response.is_success:
            return SpanExportResult.SUCCESS
        return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        if self._owns_client:
            self._client.close()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True  # nothing buffered here; the processor owns the queue


if __name__ == "__main__":
    from agent_eval_gates.tracing import (
        agent_span,
        flush_tracing,
        reset_tracing,
        setup_tracing,
    )
    from agent_eval_gates.tracing.sdk import export_stats

    received: list[dict] = []

    def collector(request: httpx.Request) -> httpx.Response:
        received.extend(json.loads(request.content)["spans"])
        return httpx.Response(202)

    exporter = WebhookSpanExporter(
        "https://collector.invalid/spans",
        client=httpx.Client(transport=httpx.MockTransport(collector)),
    )
    setup_tracing("support-agent", exporters=[exporter])
    with agent_span("support", input="Where is A1?") as span:
        span.set_output("It shipped.")
    flush_tracing()
    print([s["name"] for s in received], export_stats())
    reset_tracing()  # flushes again, then shuts the exporter down
