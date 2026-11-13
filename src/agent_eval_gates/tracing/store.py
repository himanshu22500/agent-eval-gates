"""The local trace store: SQLite (queryable) and JSONL (append-only) exporters.

Both are ordinary OpenTelemetry ``SpanExporter``s, so the store is just one
more place spans go; OTLP can run alongside. The SQLite file is safe to share
between processes (WAL mode, busy timeout): an MCP server in another process
writes its spans to the same file, so one trace holds both sides of the call.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import SpanContext, format_span_id, format_trace_id
from pydantic import BaseModel, Field

from agent_eval_gates.tracing import conventions as C


class SpanRecord(BaseModel):
    """One finished span, as stored."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    kind: str = "INTERNAL"
    start_ns: int
    end_ns: int
    status: str = "UNSET"  # UNSET | OK | ERROR
    status_message: str | None = None
    service: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    events: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        return max(0, self.end_ns - self.start_ns) / 1e6

    @property
    def operation(self) -> str | None:
        return self.attributes.get(C.OPERATION)

    @property
    def is_error(self) -> bool:
        return self.status == "ERROR"

    def json_attribute(self, key: str, default: Any = None) -> Any:
        """An attribute stored as JSON, decoded (raw value if it isn't JSON)."""
        value = self.attributes.get(key)
        if value is None:
            return default
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value


def span_to_dict(span: ReadableSpan) -> dict[str, Any]:
    """A finished span as a plain dict with ``SpanRecord``'s fields.

    Built by hand rather than through pydantic validation: this runs once per
    exported span, off the application's thread but on the export path."""
    # A finished SDK span always carries its context.
    context = cast(SpanContext, span.get_span_context())
    parent = span.parent
    status = span.status
    resource = span.resource
    return {
        "trace_id": format_trace_id(context.trace_id),
        "span_id": format_span_id(context.span_id),
        "parent_span_id": format_span_id(parent.span_id) if parent else None,
        "name": span.name,
        "kind": span.kind.name if span.kind is not None else "INTERNAL",
        "start_ns": span.start_time or 0,
        "end_ns": span.end_time or span.start_time or 0,
        "status": status.status_code.name if status else "UNSET",
        "status_message": status.description if status else None,
        "service": resource.attributes.get(C.SERVICE_NAME) if resource else None,
        "attributes": dict(span.attributes or {}),
        "events": [
            {
                "name": event.name,
                "time_ns": event.timestamp,
                "attributes": dict(event.attributes or {}),
            }
            for event in span.events
        ]
        if span.events
        else [],
    }


def span_to_record(span: ReadableSpan) -> SpanRecord:
    return SpanRecord.model_construct(**span_to_dict(span))


def _row(d: dict[str, Any]) -> tuple[Any, ...]:
    attributes = d["attributes"]
    return (
        d["span_id"],
        d["trace_id"],
        d["parent_span_id"],
        d["name"],
        d["kind"],
        d["start_ns"],
        d["end_ns"],
        d["status"],
        d["status_message"],
        d["service"],
        attributes.get(C.OPERATION),
        attributes.get(C.AEG_EVAL_RUN_ID),
        json.dumps(attributes, default=str, ensure_ascii=False),
        json.dumps(d["events"], default=str, ensure_ascii=False)
        if d["events"]
        else "[]",
    )


_SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    parent_span_id TEXT,
    name TEXT NOT NULL,
    kind TEXT,
    start_ns INTEGER NOT NULL,
    end_ns INTEGER NOT NULL,
    status TEXT,
    status_message TEXT,
    service TEXT,
    operation TEXT,
    eval_run_id TEXT,
    attributes TEXT NOT NULL,
    events TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS spans_trace ON spans (trace_id);
CREATE INDEX IF NOT EXISTS spans_start ON spans (start_ns);
"""


_COLUMNS = 14
_INSERT_BATCH = (
    "INSERT OR REPLACE INTO spans SELECT "
    + ", ".join(f"json_extract(value, '$[{i}]')" for i in range(_COLUMNS))
    + " FROM json_each(?)"
)


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA busy_timeout=30000")
    _retry_locked(lambda: conn.execute("PRAGMA journal_mode=WAL"))
    # NORMAL is durable against application crashes in WAL mode (an OS crash
    # can lose the last transactions): the right trade for trace data.
    conn.execute("PRAGMA synchronous=NORMAL")
    _retry_locked(lambda: conn.executescript(_SCHEMA))
    return conn


def _retry_locked(fn: Any, *, attempts: int = 8, base_s: float = 0.02) -> Any:
    """Run ``fn``, retrying on SQLite's "database is locked/busy" errors.

    ``busy_timeout`` covers most contention between writer processes; this
    covers the cases SQLite reports immediately (e.g. switching to WAL while
    another connection holds the file)."""
    for attempt in range(attempts):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if ("locked" not in message and "busy" not in message) or (
                attempt == attempts - 1
            ):
                raise
            time.sleep(base_s * 2**attempt)
    return None  # pragma: no cover


class TraceSummary(BaseModel):
    trace_id: str
    root_name: str
    service: str | None
    start_ns: int
    duration_ms: float
    span_count: int
    error: bool
    eval_case_id: str | None = None


class TraceStore:
    """Read and write spans in the SQLite store."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._conn = connect(self.path)
        self._lock = threading.Lock()

    def close(self) -> None:
        self._conn.close()

    def write(self, records: Iterable[SpanRecord]) -> int:
        return self.write_rows(_row(r.model_dump()) for r in records)

    def write_rows(self, rows: Iterable[tuple[Any, ...]]) -> int:
        """Insert rows (one transaction), retrying while another writer holds
        the database."""
        batch = list(rows)

        if not batch:
            return 0
        # One statement for the whole batch: SQLite unpacks a JSON array of
        # rows itself. `executemany` releases and re-takes the GIL around
        # every row, and next to a busy application thread each re-take waits
        # out the interpreter's switch interval (a GIL convoy): an export
        # thread inserting row by row was measured at near zero spans/s
        # under load. This costs one GIL hand-off per batch.
        payload = json.dumps(batch, default=str, ensure_ascii=False)

        def insert() -> None:
            with self._lock, self._conn:
                self._conn.execute(_INSERT_BATCH, (payload,))

        _retry_locked(insert)
        return len(batch)

    @staticmethod
    def _record(row: Sequence[Any]) -> SpanRecord:
        return SpanRecord(
            span_id=row[0],
            trace_id=row[1],
            parent_span_id=row[2],
            name=row[3],
            kind=row[4] or "INTERNAL",
            start_ns=row[5],
            end_ns=row[6],
            status=row[7] or "UNSET",
            status_message=row[8],
            service=row[9],
            attributes=json.loads(row[12]),
            events=json.loads(row[13]),
        )

    def spans(self, trace_id: str) -> list[SpanRecord]:
        """Every stored span of a trace, oldest first (prefixes accepted)."""
        trace_id = self.resolve(trace_id)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_ns, span_id",
                (trace_id,),
            ).fetchall()
        return [self._record(row) for row in rows]

    def resolve(self, prefix: str) -> str:
        """The full trace id for an id or a unique prefix of one."""
        prefix = prefix.strip().lower()
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT trace_id FROM spans WHERE trace_id LIKE ? LIMIT 2",
                (prefix + "%",),
            ).fetchall()
        if not rows:
            raise KeyError(f"no trace matching {prefix!r} in {self.path}")
        if len(rows) > 1:
            raise KeyError(f"trace id prefix {prefix!r} is ambiguous")
        return rows[0][0]

    def traces(
        self,
        *,
        limit: int = 20,
        errors_only: bool = False,
        service: str | None = None,
        eval_run_id: str | None = None,
    ) -> list[TraceSummary]:
        """The newest traces, one summary each."""
        where, params = [], []
        if service:
            where.append("trace_id IN (SELECT trace_id FROM spans WHERE service = ?)")
            params.append(service)
        if eval_run_id:
            where.append(
                "trace_id IN (SELECT trace_id FROM spans WHERE eval_run_id = ?)"
            )
            params.append(eval_run_id)
        having = "HAVING SUM(status = 'ERROR') > 0" if errors_only else ""
        sql = f"""
            SELECT trace_id, MIN(start_ns), MAX(end_ns), COUNT(*),
                   SUM(status = 'ERROR') > 0
            FROM spans {"WHERE " + " AND ".join(where) if where else ""}
            GROUP BY trace_id {having}
            ORDER BY MIN(start_ns) DESC LIMIT ?
        """
        with self._lock:
            groups = self._conn.execute(sql, (*params, limit)).fetchall()
            summaries = []
            for trace_id, start, end, count, error in groups:
                root = self._conn.execute(
                    """SELECT name, service, attributes FROM spans
                       WHERE trace_id = ? AND (parent_span_id IS NULL OR parent_span_id
                             NOT IN (SELECT span_id FROM spans WHERE trace_id = ?))
                       ORDER BY start_ns LIMIT 1""",
                    (trace_id, trace_id),
                ).fetchone()
                attributes = json.loads(root[2]) if root else {}
                summaries.append(
                    TraceSummary(
                        trace_id=trace_id,
                        root_name=root[0] if root else "?",
                        service=root[1] if root else None,
                        start_ns=start,
                        duration_ms=(end - start) / 1e6,
                        span_count=count,
                        error=bool(error),
                        eval_case_id=attributes.get(C.AEG_EVAL_CASE_ID),
                    )
                )
        return summaries

    def import_jsonl(self, path: str | Path) -> int:
        """Load spans written by ``JSONLSpanExporter``."""
        records = [
            SpanRecord.model_validate_json(line)
            for line in Path(path).read_text().splitlines()
            if line.strip()
        ]
        return self.write(records)


class SQLiteSpanExporter(SpanExporter):
    """Exports finished spans into a ``TraceStore`` file."""

    def __init__(self, path: str | Path) -> None:
        self.store = TraceStore(path)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            self.store.write_rows(_row(span_to_dict(span)) for span in spans)
        except sqlite3.Error:
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self.store.close()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


class JSONLSpanExporter(SpanExporter):
    """Appends one JSON object per finished span to a file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = [
            json.dumps(span_to_dict(span), default=str, ensure_ascii=False)
            for span in spans
        ]
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write("".join(line + "\n" for line in lines))
        except OSError:
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True
