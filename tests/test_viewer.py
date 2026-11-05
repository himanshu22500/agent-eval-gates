"""Trace viewers: the rich tree and table, the web app (auth included), the CLI."""

from __future__ import annotations

import json

import pytest
from rich.console import Console
from starlette.testclient import TestClient
from typer.testing import CliRunner

from agent_eval_gates import __version__
from agent_eval_gates.cli import app as cli_app
from agent_eval_gates.config import get_settings
from agent_eval_gates.tracing import TraceStore
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.store import SpanRecord, TraceSummary
from agent_eval_gates.tracing.viewer import render_trace_list, render_tree
from agent_eval_gates.tracing.web import COOKIE_NAME, create_app

OK_TRACE = "a1" * 16
ERR_TRACE = "b2" * 16
XSS = "<script>alert(1)</script>"
MS = 1_000_000
T0 = 1_765_000_000_000_000_000


def span(trace_id, span_id, parent, name, start_ms, end_ms, **fields) -> SpanRecord:
    return SpanRecord(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent,
        name=name,
        start_ns=T0 + start_ms * MS,
        end_ns=T0 + end_ms * MS,
        **{"service": "support-agent", **fields},
    )


def ok_trace() -> list[SpanRecord]:
    """An agent run: chat, retrieval, and an MCP tool call into another process."""
    t = OK_TRACE
    return [
        span(t, "0" * 15 + "1", None, "invoke_agent support", 0, 900,
             attributes={C.OPERATION: C.OP_INVOKE_AGENT, C.AGENT_NAME: "support",
                         C.AEG_INPUT: json.dumps("where is A1?")}),
        span(t, "0" * 15 + "2", "0" * 15 + "1", "chat claude-opus-5-5", 10, 400,
             kind="CLIENT",
             attributes={C.OPERATION: C.OP_CHAT, C.REQUEST_MODEL: "claude-opus-5-5",
                         C.USAGE_INPUT_TOKENS: 120, C.USAGE_OUTPUT_TOKENS: 30,
                         C.AEG_LLM_PURPOSE: "agent"}),
        span(t, "0" * 15 + "3", "0" * 15 + "1", "retrieval kb", 410, 450,
             kind="CLIENT",
             attributes={C.OPERATION: C.OP_RETRIEVAL, C.RETRIEVAL_QUERY: "refund policy",
                         C.AEG_RETRIEVAL_COUNT: 2}),
        span(t, "0" * 15 + "4", "0" * 15 + "1", "execute_tool lookup_order", 460, 880,
             kind="CLIENT",
             attributes={C.OPERATION: C.OP_EXECUTE_TOOL, C.TOOL_NAME: "lookup_order",
                         C.AEG_TOOL_TRANSPORT: C.TRANSPORT_MCP, C.AEG_MCP_SIDE: "client",
                         C.AEG_MCP_SERVER: "orders",
                         C.TOOL_CALL_ARGUMENTS: json.dumps({"order_id": "[bold]A1"}),
                         C.TOOL_CALL_RESULT: json.dumps({"status": "shipped"})}),
        span(t, "0" * 15 + "5", "0" * 15 + "4", "MCP send tools/call lookup_order",
             465, 875, kind="CLIENT",
             attributes={C.MCP_METHOD: "tools/call", C.JSONRPC_REQUEST_ID: "2"}),
        span(t, "0" * 15 + "6", "0" * 15 + "5", "tools/call lookup_order", 500, 850,
             kind="SERVER", service="orders-mcp",
             attributes={C.MCP_METHOD: "tools/call", C.OPERATION: C.OP_EXECUTE_TOOL,
                         C.TOOL_NAME: "lookup_order"}),
        span(t, "0" * 15 + "7", "0" * 15 + "6", "execute_tool lookup_order", 510, 840,
             service="orders-mcp",
             attributes={C.OPERATION: C.OP_EXECUTE_TOOL, C.TOOL_NAME: "lookup_order",
                         C.AEG_TOOL_TRANSPORT: C.TRANSPORT_MCP, C.AEG_MCP_SIDE: "server",
                         C.AEG_MCP_SERVER: "orders",
                         C.TOOL_CALL_ARGUMENTS: json.dumps({"order_id": XSS}),
                         C.TOOL_CALL_RESULT: json.dumps({"status": "shipped"})}),
    ]  # fmt: skip


def err_trace() -> list[SpanRecord]:
    t = ERR_TRACE
    return [
        span(t, "1" * 16, None, "invoke_agent support", 5000, 5300,
             attributes={C.OPERATION: C.OP_INVOKE_AGENT, C.AGENT_NAME: "support",
                         C.AEG_EVAL_CASE_ID: "refund-1"}),
        span(t, "2" * 16, "1" * 16, "execute_tool cancel_order", 5100, 5200,
             status="ERROR", status_message="order already shipped",
             attributes={C.OPERATION: C.OP_EXECUTE_TOOL, C.TOOL_NAME: "cancel_order",
                         C.ERROR_TYPE: "tool_error"}),
    ]  # fmt: skip


@pytest.fixture
def store_path(tmp_path):
    path = tmp_path / "traces.db"
    store = TraceStore(path)
    store.write(ok_trace() + err_trace())
    store.close()
    return path


def as_text(renderable) -> str:
    console = Console(record=True, width=120)
    console.print(renderable)
    return console.export_text()


# --- rich ----------------------------------------------------------------------- #


def test_render_tree_shows_the_shape_and_key_attributes():
    text = as_text(render_tree(ok_trace()))
    assert f"trace {OK_TRACE}" in text and "7 spans" in text
    assert "invoke_agent support" in text and "900.0 ms" in text
    assert "model claude-opus-5-5" in text and "tokens 120 in / 30 out" in text
    assert "query refund policy" in text and "2 docs" in text
    assert "mcp orders (client)" in text and '"status": "shipped"' in text
    # Untrusted content is printed as typed, never interpreted as markup.
    assert XSS in text and '"[bold]A1"' in text
    # The service shows on the root and where the call crossed processes.
    assert text.count("[support-agent]") == 1
    assert text.count("[orders-mcp]") == 1
    lines = text.splitlines()
    depth = {
        name: next(line.index(name) for line in lines if name in line)
        for name in ("invoke_agent", "MCP send", "tools/call lookup_order")
    }
    assert depth["invoke_agent"] < depth["MCP send"] < depth["tools/call lookup_order"]
    assert "ERROR" not in text


def test_render_tree_marks_errors_and_handles_an_empty_trace():
    text = as_text(render_tree(err_trace()))
    assert "ERROR order already shipped" in text
    assert "(empty trace)" in as_text(render_tree([]))


def test_render_trace_list():
    summaries = [
        TraceSummary(trace_id=ERR_TRACE, root_name="invoke_agent support",
                     service="support-agent", start_ns=err_trace()[0].start_ns,
                     duration_ms=300.0, span_count=2, error=True,
                     eval_case_id="refund-1"),
        TraceSummary(trace_id=OK_TRACE, root_name="invoke_agent support",
                     service="support-agent", start_ns=T0, duration_ms=900.0,
                     span_count=7, error=False),
    ]  # fmt: skip
    text = as_text(render_trace_list(summaries))
    assert ERR_TRACE[:16] in text and OK_TRACE[:16] in text
    assert "ERROR" in text and "ok" in text and "refund-1" in text
    assert "900.0" in text


# --- web ------------------------------------------------------------------------ #


def test_web_list_page_and_errors_filter(store_path):
    client = TestClient(create_app(store_path))
    page = client.get("/")
    assert page.status_code == 200
    assert f"/traces/{OK_TRACE}" in page.text and f"/traces/{ERR_TRACE}" in page.text
    assert "script-src" not in page.headers["content-security-policy"]
    assert "default-src 'none'" in page.headers["content-security-policy"]
    errors = client.get("/?errors=1")
    assert f"/traces/{ERR_TRACE}" in errors.text
    assert f"/traces/{OK_TRACE}" not in errors.text


def test_web_trace_page_is_a_waterfall_with_escaped_attributes(store_path):
    client = TestClient(create_app(store_path))
    page = client.get(f"/traces/{OK_TRACE[:8]}")  # a prefix is enough
    assert page.status_code == 200
    body = page.text
    assert body.count("<details") == 7
    assert "tools/call lookup_order" in body and "orders-mcp" in body
    assert "left:0.000%;width:100.000%" in body  # the root spans the whole trace
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
    assert XSS not in body and "<script" not in body


def test_web_unknown_or_malformed_trace_is_404(store_path):
    client = TestClient(create_app(store_path))
    assert client.get("/traces/ffff").status_code == 404
    # LIKE wildcards must not match "any trace".
    assert client.get("/traces/%25").status_code == 404
    missing = client.get("/traces/%3Cscript%3E")
    assert missing.status_code == 404 and "<script>" not in missing.text
    api = client.get("/api/traces/ffff")
    assert api.status_code == 404 and "error" in api.json()


def test_web_json_api(store_path):
    client = TestClient(create_app(store_path))
    listing = client.get("/api/traces").json()["traces"]
    assert [t["trace_id"] for t in listing] == [ERR_TRACE, OK_TRACE]  # newest first
    assert listing[0]["error"] is True and listing[0]["eval_case_id"] == "refund-1"
    assert len(client.get("/api/traces?errors=1&limit=5").json()["traces"]) == 1
    trace = client.get(f"/api/traces/{OK_TRACE}").json()
    assert trace["trace_id"] == OK_TRACE and len(trace["spans"]) == 7
    [call] = trace["digest"]["tool_calls"]
    assert call["transport"] == "mcp" and call["arguments"]["order_id"] == "[bold]A1"
    assert sorted(trace["digest"]["services"]) == ["orders-mcp", "support-agent"]


def test_healthz_reports_the_store(store_path):
    client = TestClient(create_app(store_path))
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": __version__, "store": "ok"}
    store_path.unlink()
    broken = client.get("/healthz")
    assert broken.status_code == 503 and broken.json()["store"] == "error"


def test_api_key_is_required_everywhere_but_healthz(store_path):
    client = TestClient(create_app(store_path, api_key="s3cret"))
    assert client.get("/healthz").status_code == 200
    denied = client.get("/api/traces")
    assert denied.status_code == 401 and "error" in denied.json()
    assert denied.headers["www-authenticate"].startswith("Bearer")
    page = client.get("/")
    assert page.status_code == 401 and "API key required" in page.text
    assert client.get(f"/traces/{OK_TRACE}").status_code == 401
    assert client.get("/nowhere").status_code == 401  # no route probing either
    bad = {"Authorization": "Bearer nope"}
    assert client.get("/api/traces", headers=bad).status_code == 401
    good = {"Authorization": "Bearer s3cret"}
    assert client.get("/api/traces", headers=good).status_code == 200
    assert client.get("/api/traces", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_browser_key_link_sets_a_cookie_and_drops_the_key(store_path):
    client = TestClient(create_app(store_path, api_key="s3cret"))
    assert client.get("/?key=wrong").status_code == 401
    login = client.get("/?errors=1&key=s3cret", follow_redirects=False)
    assert login.status_code == 303
    assert login.headers["location"] == "/?errors=1"
    cookie = login.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE_NAME}=")
    assert "httponly" in cookie.lower() and "samesite=strict" in cookie.lower()
    assert "s3cret" not in cookie  # a derived token, not the key
    page = client.get("/?errors=1")  # the client now holds the cookie
    assert page.status_code == 200 and f"/traces/{ERR_TRACE}" in page.text
    assert client.get("/api/traces").status_code == 200
    # A forged cookie is not accepted.
    other = TestClient(create_app(store_path, api_key="s3cret"))
    other.cookies.set(COOKIE_NAME, "forged")
    assert other.get("/").status_code == 401


def test_key_redirect_cannot_leave_the_site(store_path):
    client = TestClient(create_app(store_path, api_key="s3cret"))
    login = client.get("/%2F%2Fevil.example?key=s3cret", follow_redirects=False)
    assert login.status_code == 303
    location = login.headers["location"]
    assert location.startswith("/") and not location.startswith("//")


# --- CLI ------------------------------------------------------------------------ #

runner = CliRunner()


def invoke(*args: str):
    return runner.invoke(cli_app, ["traces", *args])


def test_cli_list_and_errors(store_path):
    result = invoke("list", "--store", str(store_path))
    assert result.exit_code == 0, result.output
    assert OK_TRACE[:16] in result.output and ERR_TRACE[:16] in result.output
    errors = invoke("list", "--store", str(store_path), "--errors")
    assert ERR_TRACE[:16] in errors.output and OK_TRACE[:16] not in errors.output


def test_cli_store_defaults_to_settings(store_path, monkeypatch):
    monkeypatch.setenv("AEG_TRACE_STORE", str(store_path))
    result = invoke("list", "--limit", "1")
    assert result.exit_code == 0, result.output
    assert ERR_TRACE[:16] in result.output and OK_TRACE[:16] not in result.output


def test_cli_show_tree_and_json(store_path):
    tree = invoke("show", OK_TRACE[:6], "--store", str(store_path))
    assert tree.exit_code == 0, tree.output
    assert (
        "invoke_agent support" in tree.output
        and "tools/call lookup_order" in tree.output
    )
    raw = invoke("show", OK_TRACE[:6], "--store", str(store_path), "--json")
    assert raw.exit_code == 0, raw.output
    payload = json.loads(raw.stdout)
    assert payload["trace_id"] == OK_TRACE and len(payload["spans"]) == 7
    assert payload["digest"]["agent"] == "support"


def test_cli_missing_trace_or_store_exits_1(store_path, tmp_path):
    missing = invoke("show", "ffff", "--store", str(store_path))
    assert missing.exit_code == 1 and "no trace matching" in missing.output
    missing_store = tmp_path / "none.db"
    for args in (["list"], ["show", OK_TRACE], ["serve"]):
        result = invoke(*args, "--store", str(missing_store))
        assert result.exit_code == 1 and "no trace store" in result.output
    assert not missing_store.exists()  # a read never creates an empty store


def test_cli_import_jsonl(tmp_path):
    source = tmp_path / "spans.jsonl"
    source.write_text("".join(r.model_dump_json() + "\n" for r in err_trace()))
    store = tmp_path / "imported.db"
    result = invoke("import", str(source), "--store", str(store))
    assert result.exit_code == 0, result.output
    assert "imported 2 spans" in result.output
    assert ERR_TRACE[:16] in invoke("list", "--store", str(store)).output
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    assert invoke("import", str(bad), "--store", str(store)).exit_code == 1
    assert invoke("import", str(tmp_path / "nope.jsonl")).exit_code == 1


@pytest.fixture
def served(monkeypatch):
    """Captures uvicorn.run instead of binding a port."""
    import uvicorn

    calls: list[dict] = []
    monkeypatch.setattr(
        uvicorn, "run", lambda app, **kwargs: calls.append({"app": app, **kwargs})
    )
    return calls


def test_cli_serve_binds_loopback_by_default(store_path, served):
    result = invoke("serve", "--store", str(store_path))
    assert result.exit_code == 0, result.output
    [call] = served
    assert (call["host"], call["port"]) == ("127.0.0.1", 8811)
    assert TestClient(call["app"]).get("/api/traces").status_code == 200  # no key


def test_cli_serve_refuses_public_host_without_a_key(store_path, served, monkeypatch):
    refused = invoke("serve", "--store", str(store_path), "--host", "0.0.0.0")
    assert refused.exit_code == 1 and "refusing" in refused.output and not served

    keyed = invoke("serve", "--store", str(store_path), "--host", "0.0.0.0",
                   "--api-key", "k1")  # fmt: skip
    assert keyed.exit_code == 0, keyed.output
    assert "k1" not in keyed.output  # the key is never echoed
    assert TestClient(served[-1]["app"]).get("/api/traces").status_code == 401

    insecure = invoke("serve", "--store", str(store_path), "--host", "0.0.0.0",
                      "--insecure")  # fmt: skip
    assert insecure.exit_code == 0, insecure.output

    monkeypatch.setenv("AEG_VIEWER_API_KEY", "from-env")
    get_settings.cache_clear()
    from_env = invoke("serve", "--store", str(store_path), "--host", "10.0.0.5")
    assert from_env.exit_code == 0, from_env.output
    app = served[-1]["app"]
    headers = {"Authorization": "Bearer from-env"}
    assert TestClient(app).get("/api/traces", headers=headers).status_code == 200

    monkeypatch.delenv("AEG_VIEWER_API_KEY")
    get_settings.cache_clear()
    for host in ("localhost", "::1", "127.0.0.2"):
        assert (
            invoke("serve", "--store", str(store_path), "--host", host).exit_code == 0
        )
    assert all(call["app"] for call in served)
