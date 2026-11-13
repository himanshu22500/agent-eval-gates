"""A small web viewer for the trace store: a trace list and a span waterfall.

    aeg traces serve --store .aeg/traces.db       # http://127.0.0.1:8811/

Routes::

    GET /                      newest traces (?errors=1, ?service=, ?limit=)
    GET /traces/{trace_id}     waterfall; ids may be unique prefixes
    GET /api/traces            the same list as JSON
    GET /api/traces/{trace_id} every span of a trace, plus its digest, as JSON
    GET /healthz               liveness + store check; never needs the key

The pages are server-rendered HTML with inline CSS and no JavaScript, so the
viewer works offline and behind a strict Content-Security-Policy. Span
attributes hold untrusted content (prompts, tool arguments, model output),
so every value from the store is HTML-escaped, and the CSP forbids scripts
outright as a second line of defence.

With an ``api_key``, every route except ``/healthz`` needs it, sent as
``Authorization: Bearer <key>`` or ``X-API-Key: <key>``. A browser opens
``/?key=<key>`` once: that sets an HttpOnly, SameSite=Strict cookie holding a
token derived from the key (not the key itself) and redirects to the same
URL without the key, so it does not stay in history or referrers.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from agent_eval_gates import __version__
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.store import SpanRecord, TraceStore, TraceSummary
from agent_eval_gates.tracing.tree import build_tree, digest, walk
from agent_eval_gates.tracing.viewer import trace_payload

COOKIE_NAME = "aeg_viewer"
COOKIE_MAX_AGE = 7 * 24 * 3600
DEFAULT_LIMIT = 50
MAX_LIMIT = 500
_TRACE_ID = re.compile(r"^[0-9a-fA-F]{1,32}$")
_PUBLIC_PATHS = frozenset({"/healthz"})

_SECURITY_HEADERS = {
    # No scripts at all; inline styles only. Attribute values are escaped,
    # and this makes an escaping slip inert rather than exploitable.
    "Content-Security-Policy": (
        "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; "
        "form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}

_OPERATION_CLASS = {
    C.OP_INVOKE_AGENT: "op-agent",
    C.OP_CHAT: "op-chat",
    C.OP_EXECUTE_TOOL: "op-tool",
    C.OP_RETRIEVAL: "op-retrieval",
}

_CSS = """
:root{color-scheme:light dark;--bg:#fafaf9;--panel:#fff;--fg:#1c1c1e;--muted:#6b6b72;
--line:#e5e5e8;--track:#f0f0f2;--link:#1d4ed8;--err:#c62828;--ok:#2e7d32;
--agent:#2563eb;--chat:#9333ea;--tool:#d97706;--retrieval:#0e7490;--other:#8a8a93}
@media (prefers-color-scheme:dark){:root{--bg:#111113;--panel:#18181b;--fg:#ececef;
--muted:#9d9da6;--line:#2b2b30;--track:#24242a;--link:#7aa7ff;--err:#f87171;--ok:#4ade80;
--agent:#60a5fa;--chat:#c084fc;--tool:#fbbf24;--retrieval:#22d3ee;--other:#a1a1aa}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1120px;margin:0 auto;padding:16px}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:1.25rem;margin:.25rem 0 .5rem;overflow-wrap:anywhere}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.92em}
.muted{color:var(--muted)}.err{color:var(--err)}.ok{color:var(--ok)}
.badge{display:inline-block;white-space:nowrap;padding:0 .45em;border-radius:4px;font-size:.8em;font-weight:600;
border:1px solid currentColor}
nav{display:flex;gap:1rem;flex-wrap:wrap;align-items:baseline;margin-bottom:.75rem}
nav .on{font-weight:600;color:var(--fg)}
.meta{display:flex;flex-wrap:wrap;gap:.35rem 1rem;margin:.25rem 0 1rem;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);
border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:.5rem .6rem;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--muted);font-size:.85em}
tr:last-child td{border-bottom:0}td.num,th.num{text-align:right;white-space:nowrap}
td{overflow-wrap:anywhere}
.wf{background:var(--panel);border:1px solid var(--line);border-radius:8px}
.wf summary,.axis{display:grid;grid-template-columns:minmax(0,2fr) 5.5rem minmax(0,3fr);
gap:.6rem;align-items:center;padding:.35rem .6rem}
.wf summary{cursor:pointer;list-style:none;border-top:1px solid var(--line)}
.wf summary::-webkit-details-marker{display:none}
.wf details:first-of-type summary{border-top:0}
.wf summary:hover{background:var(--track)}
.name{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.dot{display:inline-block;width:.6em;height:.6em;border-radius:50%;margin-right:.4em;
background:var(--c,var(--other))}
.dur{text-align:right;color:var(--muted);white-space:nowrap}
.track{position:relative;height:.7rem;background:var(--track);border-radius:3px}
.bar{position:absolute;top:0;bottom:0;min-width:2px;border-radius:3px;background:var(--c,var(--other))}
.axis{color:var(--muted);font-size:.8em;border-bottom:1px solid var(--line)}
.axis .ticks{display:flex;justify-content:space-between}
.op-agent{--c:var(--agent)}.op-chat{--c:var(--chat)}.op-tool{--c:var(--tool)}
.op-retrieval{--c:var(--retrieval)}.is-err{--c:var(--err)}.is-err .name{color:var(--err)}
.detail{padding:.25rem .8rem .8rem;border-top:1px dashed var(--line)}
dl{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:.15rem .8rem;margin:.5rem 0}
dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}
pre{margin:.4rem 0 0;padding:.6rem;background:var(--track);border-radius:6px;
white-space:pre-wrap;overflow-wrap:anywhere;font-size:.85em}
.empty{padding:2rem 1rem;text-align:center;color:var(--muted);background:var(--panel);
border:1px solid var(--line);border-radius:8px}
@media (max-width:640px){.wide{display:none}
.wf summary,.axis{grid-template-columns:minmax(0,1fr) auto}
.wf .track,.axis .ticks{grid-column:1/-1}.axis .spacer{display:none}}
"""


def _e(value: Any) -> str:
    """HTML-escape any value for text or a quoted attribute."""
    return html.escape("" if value is None else str(value), quote=True)


def _started(start_ns: int) -> str:
    return datetime.fromtimestamp(start_ns / 1e9).strftime("%Y-%m-%d %H:%M:%S")


def _page(title: str, body: str, *, status_code: int = 200) -> HTMLResponse:
    document = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{_e(title)}</title><style>{_CSS}</style></head>"
        f"<body><main>{body}</main></body></html>"
    )
    return HTMLResponse(document, status_code=status_code, headers=_SECURITY_HEADERS)


def _json(data: Any, *, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        data, status_code=status_code, headers={"Cache-Control": "no-store"}
    )


def _trace_href(trace_id: str) -> str:
    return "/traces/" + quote(trace_id, safe="")


def _list_query(request: Request) -> dict[str, Any]:
    params = request.query_params
    try:
        limit = int(params.get("limit", DEFAULT_LIMIT))
    except ValueError:
        limit = DEFAULT_LIMIT
    return {
        "limit": min(max(limit, 1), MAX_LIMIT),
        "errors_only": params.get("errors", "").lower() in ("1", "true", "yes", "on"),
        "service": params.get("service") or None,
    }


def _resolve_spans(store: TraceStore, trace_id: str) -> list[SpanRecord] | None:
    """A trace's spans, or ``None`` when the id is malformed, unknown or ambiguous."""
    # Hex only: the store matches prefixes with LIKE, where % and _ are wildcards.
    if not _TRACE_ID.match(trace_id):
        return None
    try:
        spans = store.spans(trace_id)
    except KeyError:
        return None
    return spans or None


# --- pages --------------------------------------------------------------------- #


def _trace_rows(summaries: Sequence[TraceSummary]) -> str:
    rows = []
    for s in summaries:
        status = (
            "<span class='badge err'>ERROR</span>"
            if s.error
            else "<span class='ok'>ok</span>"
        )
        rows.append(
            "<tr>"
            f"<td class='mono'><a href='{_e(_trace_href(s.trace_id))}'>"
            f"{_e(s.trace_id[:16])}</a></td>"
            f"<td class='wide mono'>{_e(_started(s.start_ns))}</td>"
            f"<td>{_e(s.root_name)}"
            + (
                f" <span class='muted'>· {_e(s.eval_case_id)}</span>"
                if s.eval_case_id
                else ""
            )
            + "</td>"
            f"<td class='wide'>{_e(s.service)}</td>"
            f"<td class='num wide'>{s.span_count}</td>"
            f"<td class='num'>{s.duration_ms:.1f} ms</td>"
            f"<td>{status}</td>"
            "</tr>"
        )
    return "".join(rows)


def _list_page(summaries: Sequence[TraceSummary], query: dict[str, Any]) -> str:
    errors_only = query["errors_only"]
    nav = (
        "<nav><h1>Traces</h1>"
        f"<a href='/' class='{'' if errors_only else 'on'}'>All</a>"
        f"<a href='/?errors=1' class='{'on' if errors_only else ''}'>Errors only</a>"
        + (
            f"<span class='muted'>service: {_e(query['service'])}</span>"
            if query["service"]
            else ""
        )
        + "</nav>"
    )
    if not summaries:
        empty = "No failing traces." if errors_only else "No traces in this store yet."
        return nav + f"<div class='empty'>{empty}</div>"
    table = (
        "<table><thead><tr><th>trace</th><th class='wide'>started</th><th>root</th>"
        "<th class='wide'>service</th><th class='num wide'>spans</th>"
        "<th class='num'>duration</th><th>status</th></tr></thead>"
        f"<tbody>{_trace_rows(summaries)}</tbody></table>"
    )
    return nav + table


def _pretty_attributes(span: SpanRecord) -> str:
    decoded = {key: span.json_attribute(key) for key in sorted(span.attributes)}
    return json.dumps(decoded, indent=2, ensure_ascii=False, default=str)


def _span_detail(span: SpanRecord) -> str:
    facts = [
        ("kind", span.kind),
        ("service", span.service),
        (
            "status",
            span.status + (f": {span.status_message}" if span.status_message else ""),
        ),
        ("duration", f"{span.duration_ms:.2f} ms"),
        ("span id", span.span_id),
        ("parent", span.parent_span_id),
    ]
    rows = "".join(
        f"<dt>{_e(label)}</dt><dd class='mono'>{_e(value)}</dd>"
        for label, value in facts
        if value
    )
    body = f"<dl>{rows}</dl><pre>{_e(_pretty_attributes(span))}</pre>"
    for event in span.events:
        body += (
            f"<div class='muted'>event: {_e(event.get('name'))}</div>"
            f"<pre>{_e(json.dumps(event.get('attributes', {}), indent=2, ensure_ascii=False, default=str))}</pre>"
        )
    return body


def _trace_page(spans: list[SpanRecord]) -> str:
    summary = digest(spans)
    t0 = min(s.start_ns for s in spans)
    total_ns = max(max(s.end_ns for s in spans) - t0, 1)
    roots = build_tree(spans)
    root_name = roots[0].span.name if roots else spans[0].name
    has_error = any(s.is_error for s in spans)

    facts = [
        f"<span class='mono'>{_e(summary.trace_id)}</span>",
        f"<span>{len(spans)} spans</span>",
        f"<span>{summary.duration_ms:.1f} ms</span>",
        f"<span>tool calls {len(summary.tool_calls)}</span>",
        f"<span>LLM calls {summary.llm_calls}</span>",
    ]
    if summary.input_tokens or summary.output_tokens:
        facts.append(
            f"<span>tokens {summary.input_tokens} in / {summary.output_tokens} out</span>"
        )
    if summary.services:
        facts.append(f"<span>services {_e(', '.join(summary.services))}</span>")
    if has_error:
        facts.append("<span class='badge err'>ERROR</span>")

    rows = []
    for node in walk(roots):
        span = node.span
        left = min((span.start_ns - t0) / total_ns * 100, 99.6)
        width = min(
            max((span.end_ns - span.start_ns) / total_ns * 100, 0.4), 100 - left
        )
        classes = _OPERATION_CLASS.get(span.operation or "", "")
        if span.is_error:
            classes += " is-err"
        indent = min(node.depth * 0.9, 8)
        rows.append(
            f"<details class='{classes.strip()}'><summary>"
            f"<span class='name' style='padding-left:{indent:.1f}rem' "
            f"title='{_e(span.name)}'><span class='dot'></span>{_e(span.name)}"
            + (" <span class='badge err'>ERROR</span>" if span.is_error else "")
            + "</span>"
            f"<span class='dur'>{span.duration_ms:.1f} ms</span>"
            f"<span class='track'><span class='bar' "
            f"style='left:{left:.3f}%;width:{width:.3f}%'></span></span>"
            f"</summary><div class='detail'>{_span_detail(span)}</div></details>"
        )
    axis = (
        "<div class='axis'><span class='spacer'></span><span class='spacer'></span>"
        f"<span class='ticks'><span>0 ms</span><span>{total_ns / 2e6:.1f} ms</span>"
        f"<span>{total_ns / 1e6:.1f} ms</span></span></div>"
    )
    return (
        "<nav><a href='/'>← traces</a></nav>"
        f"<h1>{_e(root_name)}</h1>"
        f"<div class='meta muted'>{''.join(facts)}</div>"
        f"<div class='wf'>{axis}{''.join(rows)}</div>"
    )


# --- auth ---------------------------------------------------------------------- #


def _cookie_token(key: bytes) -> str:
    """The cookie value: derived from the key, so the key never sits in a cookie jar."""
    return hmac.new(key, b"aeg-viewer-cookie-v1", hashlib.sha256).hexdigest()


def _same_path_without_key(request: Request) -> str:
    # Collapse leading slashes/backslashes: "//host" would be an open redirect.
    path = "/" + request.url.path.lstrip("/\\")
    remaining = [(k, v) for k, v in request.query_params.multi_items() if k != "key"]
    return path + (f"?{urlencode(remaining)}" if remaining else "")


class APIKeyMiddleware:
    """Requires the viewer's API key on every route but ``/healthz``."""

    def __init__(self, app: ASGIApp, api_key: str) -> None:
        self.app = app
        self._key = api_key.encode("utf-8")
        self._cookie = _cookie_token(self._key)

    def _matches(self, supplied: str | None) -> bool:
        if not supplied:
            return False
        return hmac.compare_digest(supplied.encode("utf-8"), self._key)

    def _authorized(self, request: Request) -> bool:
        authorization = request.headers.get("authorization", "")
        scheme, _, credential = authorization.partition(" ")
        if scheme.lower() == "bearer" and self._matches(credential.strip()):
            return True
        if self._matches(request.headers.get("x-api-key")):
            return True
        cookie = request.cookies.get(COOKIE_NAME)
        if not cookie:
            return False
        return hmac.compare_digest(cookie.encode("utf-8"), self._cookie.encode("utf-8"))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in _PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        response: Response
        if request.method in ("GET", "HEAD") and self._matches(
            request.query_params.get("key")
        ):
            response = RedirectResponse(
                _same_path_without_key(request), status_code=303
            )
            response.set_cookie(
                COOKIE_NAME,
                self._cookie,
                max_age=COOKIE_MAX_AGE,
                path="/",
                httponly=True,
                samesite="strict",
                secure=request.url.scheme == "https",
            )
            response.headers["Referrer-Policy"] = "no-referrer"
            await response(scope, receive, send)
            return
        if self._authorized(request):
            await self.app(scope, receive, send)
            return
        challenge = {"WWW-Authenticate": 'Bearer realm="aeg traces"'}
        if scope["path"].startswith("/api/"):
            response = JSONResponse(
                {"error": "unauthorized: send Authorization: Bearer <key>"},
                status_code=401,
                headers=challenge,
            )
        else:
            response = _page(
                "Unauthorized",
                "<h1>API key required</h1><p class='muted'>Open this page once as "
                "<span class='mono'>/?key=&lt;key&gt;</span> to sign in, or send "
                "<span class='mono'>Authorization: Bearer &lt;key&gt;</span>.</p>",
                status_code=401,
            )
            response.headers.update(challenge)
        await response(scope, receive, send)


# --- app ----------------------------------------------------------------------- #


def _store_healthy(path: Path) -> bool:
    """Whether the store can be queried, on a fresh read-only connection."""
    try:
        conn = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5
        )
        try:
            conn.execute("SELECT 1 FROM spans LIMIT 1").fetchall()
        finally:
            conn.close()
    except (sqlite3.Error, OSError):
        return False
    return True


def create_app(store_path: str | Path, *, api_key: str | None = None) -> Starlette:
    """The viewer app over one SQLite trace store (created if missing)."""
    path = Path(store_path)
    store = TraceStore(path)

    def index(request: Request) -> Response:
        query = _list_query(request)
        return _page("Traces", _list_page(store.traces(**query), query))

    def trace_page(request: Request) -> Response:
        trace_id = request.path_params["trace_id"]
        spans = _resolve_spans(store, trace_id)
        if spans is None:
            return _page(
                "Trace not found",
                "<nav><a href='/'>← traces</a></nav><h1>Trace not found</h1>"
                f"<p class='muted'>No single trace matches "
                f"<span class='mono'>{_e(trace_id)}</span>.</p>",
                status_code=404,
            )
        return _page(spans[0].name, _trace_page(spans))

    def api_traces(request: Request) -> Response:
        summaries = store.traces(**_list_query(request))
        return _json({"traces": [s.model_dump(mode="json") for s in summaries]})

    def api_trace(request: Request) -> Response:
        trace_id = request.path_params["trace_id"]
        spans = _resolve_spans(store, trace_id)
        if spans is None:
            return _json({"error": f"no trace matching {trace_id!r}"}, status_code=404)
        return _json(trace_payload(spans))

    def healthz(request: Request) -> Response:
        healthy = _store_healthy(path)
        return _json(
            {
                "status": "ok" if healthy else "error",
                "version": __version__,
                "store": "ok" if healthy else "error",
            },
            status_code=200 if healthy else 503,
        )

    # Sync endpoints run in Starlette's threadpool; the store's connection is
    # shared across threads behind its own lock.
    app = Starlette(
        routes=[
            Route("/", index),
            Route("/traces/{trace_id}", trace_page),
            Route("/api/traces", api_traces),
            Route("/api/traces/{trace_id}", api_trace),
            Route("/healthz", healthz),
        ]
    )
    if api_key:
        app.add_middleware(APIKeyMiddleware, api_key=api_key)
    app.state.store = store
    return app


__all__ = ["APIKeyMiddleware", "COOKIE_NAME", "create_app"]
