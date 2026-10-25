"""Production runtime: the export pipeline, redaction, sampling, concurrent writers."""

from __future__ import annotations

import json
import multiprocessing
import time

import pytest
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from agent_eval_gates.tracing import TraceStore, agent_span, redaction, sdk, tool_span
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.export import ResilientBatchSpanProcessor


class FlakyExporter(SpanExporter):
    """Fails (or raises) a set number of times, then succeeds."""

    def __init__(self, failures: int = 0, raises: bool = False) -> None:
        self.failures = failures
        self.raises = raises
        self.attempts = 0
        self.exported: list = []

    def export(self, spans):
        self.attempts += 1
        if self.attempts <= self.failures:
            if self.raises:
                raise ConnectionError("collector down")
            return SpanExportResult.FAILURE
        self.exported.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self):
        return None


def _processor(exporter, **kwargs):
    kwargs.setdefault("schedule_delay_ms", 10)
    kwargs.setdefault("backoff_base_s", 0.001)
    processor = ResilientBatchSpanProcessor(exporter, seed=1, **kwargs)
    sdk.ROUTER.add(processor)
    return processor


def _make_spans(n: int) -> None:
    for i in range(n):
        with tool_span("t", arguments={"i": i}):
            pass


def test_batches_and_flushes():
    exporter = FlakyExporter()
    processor = _processor(exporter, max_batch_size=4)
    _make_spans(10)
    assert processor.force_flush(5_000)
    assert len(exporter.exported) == 10
    assert processor.stats.exported == 10 and processor.stats.batches >= 3


@pytest.mark.parametrize("raises", [False, True])
def test_retries_with_backoff_then_succeeds(raises):
    exporter = FlakyExporter(failures=2, raises=raises)
    processor = _processor(exporter, max_retries=5)
    _make_spans(3)
    assert processor.force_flush(5_000)
    assert len(exporter.exported) == 3
    assert processor.stats.retries == 2
    assert processor.stats.dropped_export_failed == 0


def test_gives_up_and_counts_after_max_retries():
    exporter = FlakyExporter(failures=100, raises=True)
    processor = _processor(exporter, max_retries=2)
    _make_spans(5)  # the app never sees the exporter's exception
    processor.force_flush(5_000)
    assert processor.stats.dropped_export_failed == 5
    assert processor.stats.exported == 0


def test_full_queue_drops_new_spans_without_blocking():
    class Stuck(FlakyExporter):
        def export(self, spans):
            time.sleep(0.2)
            return super().export(spans)

    processor = _processor(Stuck(), max_queue_size=5, max_batch_size=5)
    started = time.perf_counter()
    _make_spans(50)
    assert time.perf_counter() - started < 0.2  # never waited on the exporter
    assert processor.stats.dropped_queue_full > 0
    processor.force_flush(5_000)
    stats = processor.stats
    assert stats.received + stats.dropped_queue_full == 50


def test_export_stats_totals():
    _processor(FlakyExporter())
    _make_spans(3)
    sdk.flush_tracing()
    assert sdk.export_stats()["exported"] == 3


def test_redaction_built_ins():
    redaction.enable("email", "card", "secret", "phone", "ip")
    text = (
        "mail a.b@example.com card 4111 1111 1111 1111 key sk-ant-abcdefghijklmnopqrstu "
        "call +1 415 555 0100 from 10.0.0.12; order 1234"
    )
    out = redaction.apply(text)
    for secret in ("a.b@example.com", "4111", "sk-ant", "555 0100", "10.0.0.12"):
        assert secret not in out
    assert "[REDACTED:email]" in out and "[REDACTED:card]" in out
    assert "order 1234" in out  # short numbers are left alone
    # A non-Luhn 16-digit number is not a card.
    assert "1234567812345678" in redaction.apply("1234567812345678")
    with pytest.raises(ValueError):
        redaction.enable("ssn")


def test_redaction_applies_before_export(spans):
    sdk.setup_tracing("tests", redact="email")
    with agent_span("support", input={"from": "jane@example.com"}) as span:
        span.set_output("reply sent to jane@example.com")
    (finished,) = spans.get_finished_spans()
    assert json.loads(finished.attributes[C.AEG_INPUT]) == {"from": "[REDACTED:email]"}
    assert "jane@" not in finished.attributes[C.AEG_OUTPUT]


def test_custom_redactor(spans):
    redaction.add(lambda text: text.replace("ACME-INTERNAL", "[REDACTED:host]"))
    with tool_span("t", arguments={"host": "ACME-INTERNAL"}):
        pass
    (finished,) = spans.get_finished_spans()
    assert "ACME-INTERNAL" not in finished.attributes[C.TOOL_CALL_ARGUMENTS]


def test_sampling_keeps_eval_runs_and_whole_traces(spans):
    sdk.setup_tracing("tests", sample_ratio=0.0)
    with agent_span("prod"):
        with tool_span("t"):
            pass
    assert spans.get_finished_spans() == ()  # sampled out, children too
    with agent_span("eval", attributes={C.AEG_EVAL_RUN_ID: "r1"}):
        with tool_span("t"):
            pass
    assert len(spans.get_finished_spans()) == 2


def test_sample_ratio_is_roughly_honoured(spans):
    sdk.setup_tracing("tests", sample_ratio=0.25)
    for _ in range(2000):
        with agent_span("prod"):
            pass
    kept = len(spans.get_finished_spans())
    assert 350 < kept < 650
    with pytest.raises(ValueError):
        sdk.SAMPLER.ratio = 1.5


def test_unsampled_spans_skip_content_encoding(spans, monkeypatch):
    sdk.setup_tracing("tests", sample_ratio=0.0)
    calls = []
    monkeypatch.setattr(sdk, "_json_attribute", lambda v: calls.append(v) or "x")
    with agent_span("prod", input={"big": "payload"}) as span:
        span.set_output("out")
    assert calls == []


def _writer(path: str, worker: int, n: int) -> None:
    from agent_eval_gates.tracing.store import SpanRecord, TraceStore

    store = TraceStore(path)
    for start in range(0, n, 50):
        store.write(
            SpanRecord(
                trace_id=f"{worker:032x}",
                span_id=f"{worker:04x}{i:012x}",
                name="w",
                start_ns=i,
                end_ns=i + 1,
            )
            for i in range(start, min(n, start + 50))
        )


def test_store_handles_concurrent_writer_processes(tmp_path):
    path = str(tmp_path / "shared.db")
    TraceStore(path).close()
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(path, w, 1000)) for w in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    store = TraceStore(path)
    assert sum(t.span_count for t in store.traces(limit=10)) == 4000
