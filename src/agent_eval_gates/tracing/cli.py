"""``aeg traces``: list, show, serve and import stored traces.

Every command reads the SQLite store at ``--store``, else ``AEG_TRACE_STORE``
(default ``.aeg/traces.db``). A missing store or trace is an error with exit
code 1, so scripts and CI can rely on the exit status.
"""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError
from rich.console import Console

from agent_eval_gates.config import get_settings
from agent_eval_gates.tracing.store import TraceStore

app = typer.Typer(no_args_is_help=True)

StoreOption = Annotated[
    Path | None,
    typer.Option(
        "--store",
        help="Trace store (SQLite). Default: AEG_TRACE_STORE or .aeg/traces.db.",
    ),
]

_LOOPBACK_NAMES = frozenset({"localhost"})


def _fail(message: str) -> NoReturn:
    typer.echo(f"error: {message}", err=True)
    raise typer.Exit(1)


def _store_path(store: Path | None) -> Path:
    return store or get_settings().trace_store


def _open_store(store: Path | None) -> TraceStore:
    """The store, refusing to create an empty one for a read command."""
    path = _store_path(store)
    if not path.is_file():
        _fail(f"no trace store at {path} (pass --store or set AEG_TRACE_STORE)")
    return TraceStore(path)


def is_loopback(host: str) -> bool:
    """Whether binding ``host`` keeps the viewer on this machine."""
    host = host.strip().strip("[]").lower()
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@app.command("list")
def list_traces(
    store: StoreOption = None,
    limit: Annotated[int, typer.Option(min=1, help="How many traces.")] = 20,
    errors: Annotated[
        bool, typer.Option("--errors", help="Only traces with a failed span.")
    ] = False,
) -> None:
    """The newest traces, newest first."""
    from agent_eval_gates.tracing.viewer import render_trace_list

    trace_store = _open_store(store)
    try:
        summaries = trace_store.traces(limit=limit, errors_only=errors)
    finally:
        trace_store.close()
    if not summaries:
        typer.echo("no failing traces" if errors else "no traces")
        return
    Console().print(render_trace_list(summaries))


@app.command("show")
def show_trace(
    trace_id: Annotated[str, typer.Argument(help="A trace id or a unique prefix.")],
    store: StoreOption = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print spans and digest as JSON.")
    ] = False,
) -> None:
    """One trace as a span tree (or JSON)."""
    from agent_eval_gates.tracing.viewer import render_tree, trace_payload

    trace_store = _open_store(store)
    try:
        spans = trace_store.spans(trace_id)
    except KeyError as exc:
        _fail(str(exc.args[0]) if exc.args else f"no trace matching {trace_id!r}")
    finally:
        trace_store.close()
    if json_output:
        typer.echo(json.dumps(trace_payload(spans), indent=2, ensure_ascii=False))
        return
    Console().print(render_tree(spans))


@app.command("serve")
def serve(
    store: StoreOption = None,
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8811,
    api_key: Annotated[
        str | None,
        typer.Option(
            "--api-key",
            help="Require this key on every route but /healthz. "
            "Default: AEG_VIEWER_API_KEY.",
            show_default=False,
        ),
    ] = None,
    insecure: Annotated[
        bool,
        typer.Option(
            "--insecure",
            help="Allow a non-loopback host without an API key.",
        ),
    ] = False,
) -> None:
    """Serve the web viewer (trace list and waterfall)."""
    path = _store_path(store)
    if not path.is_file():
        _fail(f"no trace store at {path} (pass --store or set AEG_TRACE_STORE)")
    key = api_key or get_settings().viewer_api_key or None
    if not key and not is_loopback(host) and not insecure:
        _fail(
            f"refusing to serve traces on {host} without an API key: traces hold "
            "prompts and tool data. Set --api-key / AEG_VIEWER_API_KEY, bind "
            "127.0.0.1, or pass --insecure."
        )

    import uvicorn

    from agent_eval_gates.tracing.web import create_app

    shown_host = f"[{host}]" if ":" in host else host
    typer.echo(f"serving {path} on http://{shown_host}:{port}/", err=True)
    if key:
        typer.echo(
            f"API key required; in a browser open http://{shown_host}:{port}/?key=<key>",
            err=True,
        )
    uvicorn.run(create_app(path, api_key=key), host=host, port=port, log_level="info")


@app.command("import")
def import_traces(
    file: Annotated[Path, typer.Argument(help="A JSONL file of spans.")],
    store: StoreOption = None,
) -> None:
    """Load spans written by the JSONL exporter into the store."""
    if not file.is_file():
        _fail(f"no such file: {file}")
    path = _store_path(store)
    trace_store = TraceStore(path)
    try:
        count = trace_store.import_jsonl(file)
    except (ValidationError, ValueError) as exc:
        _fail(f"{file} is not span JSONL: {str(exc).splitlines()[0]}")
    finally:
        trace_store.close()
    typer.echo(f"imported {count} spans into {path}")
