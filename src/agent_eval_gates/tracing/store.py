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
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import format_span_id, format_trace_id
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


def span_to_record(span: ReadableSpan) -> SpanRecord:
    context = span.get_span_context()
    parent = span.parent
    status = span.status
    return SpanRecord(
        trace_id=format_trace_id(context.trace_id),
        span_id=format_span_id(context.span_id),
        parent_span_id=format_span_id(parent.span_id) if parent else None,
        name=span.name,
        kind=span.kind.name if span.kind is not None else "INTERNAL",
        start_ns=span.start_time or 0,
        end_ns=span.end_time or span.start_time or 0,
        status=status.status_code.name if status else "UNSET",
        status_message=status.description if status else None,
        service=(
            span.resource.attributes.get(C.SERVICE_NAME) if span.resource else None
        ),
        attributes=dict(span.attributes or {}),
        events=[
            {
                "name": event.name,
                "time_ns": event.timestamp,
                "attributes": dict(event.attributes or {}),
            }
            for event in span.events
        ],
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


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.executescript(_SCHEMA)
    return conn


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
        rows = [
            (
                r.span_id,
                r.trace_id,
                r.parent_span_id,
                r.name,
                r.kind,
                r.start_ns,
                r.end_ns,
                r.status,
                r.status_message,
                r.service,
                r.operation,
                r.attributes.get(C.AEG_EVAL_RUN_ID),
                json.dumps(r.attributes, default=str),
                json.dumps(r.events, default=str),
            )
            for r in records
        ]
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO spans VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
        return len(rows)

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
            self.store.write(span_to_record(span) for span in spans)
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
        lines = [span_to_record(span).model_dump_json() for span in spans]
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
