"""Custom redactors: keep internal identifiers out of traces.

A redactor is any ``str -> str`` function. Registered with
``redaction.add``, it runs inside the process on every captured content
attribute (prompts, model output, tool arguments and results, agent inputs and
outputs, retrieval queries and documents) after JSON encoding and before any
exporter, collector or the trace store sees it. Custom redactors run after
the built-in ones (``AEG_REDACT`` / ``setup_tracing(redact=...)``).

Two rules keep the trace usable:

- The replacement must not contain a double quote or a backslash, so a JSON
  value stays valid JSON.
- A marker of the form ``[REDACTED:<word>]`` (letters, digits, ``_``, ``-``)
  is what ``aeg fix from-trace`` recognises when it warns that a regression
  case replays a placeholder instead of the real value.

``pseudonymize_customer_ids`` replaces a customer id with a keyed hash, so
spans from the same customer still correlate while the id itself never
leaves the process.

    uv run python examples/extending/custom_redactor.py
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Callable

from agent_eval_gates.tracing import redaction

_CUSTOMER_ID = re.compile(r"\bCUST-\d{6}\b")
_INTERNAL_HOST = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.corp\.internal\b")


def redact_internal_hosts(text: str) -> str:
    return _INTERNAL_HOST.sub("[REDACTED:host]", text)


def pseudonymize_customer_ids(key: bytes) -> Callable[[str], str]:
    """A redactor mapping each customer id to ``[REDACTED:customer-<hash>]``.

    The same id and key always give the same marker. Keep the key out of the
    trace pipeline (a secret store, not the code), or the hash can be
    reversed by trying every id.
    """

    def redact(text: str) -> str:
        def marker(match: re.Match[str]) -> str:
            digest = hmac.new(key, match.group().encode(), hashlib.sha256)
            return f"[REDACTED:customer-{digest.hexdigest()[:10]}]"

        return _CUSTOMER_ID.sub(marker, text)

    return redact


def install(key: bytes) -> None:
    """Register both redactors. ``reset_tracing()`` removes them again."""
    redaction.add(redact_internal_hosts)
    redaction.add(pseudonymize_customer_ids(key))


if __name__ == "__main__":
    import json

    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from agent_eval_gates.tracing import conventions as C
    from agent_eval_gates.tracing import setup_tracing, tool_span

    memory = InMemorySpanExporter()
    setup_tracing("support-agent", exporters=[memory], batch=False, redact="email")
    install(key=b"load-me-from-a-secret-store")
    with tool_span(
        "lookup_customer",
        arguments={"customer": "CUST-004211", "contact": "ana@example.com"},
    ) as span:
        span.set_result({"crm": "https://crm.eu1.corp.internal/c/CUST-004211"})
    [exported] = memory.get_finished_spans()
    for key in (C.TOOL_CALL_ARGUMENTS, C.TOOL_CALL_RESULT):
        print(key, json.loads(exported.attributes[key]))
