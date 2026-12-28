"""Suite-wide guards: no test reaches a real model or a real AWS account, and
tracing starts clean.

OpenTelemetry allows one global tracer provider per process, so the suite
shares one; ``reset_tracing`` removes the previous test's exporters instead.
"""

from __future__ import annotations

import os

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from agent_eval_gates.config import get_settings
from agent_eval_gates.llm import base as llm_base
from agent_eval_gates.tracing import sdk

pytest_plugins = ["pytester"]


@pytest.fixture(autouse=True)
def _no_real_claude(monkeypatch, tmp_path_factory):
    # A `claude-code:` call a test forgot to fake fails fast instead of
    # running the signed-in CLI on the developer's machine.
    missing = tmp_path_factory.getbasetemp() / "no-claude-in-tests"
    monkeypatch.setenv("AEG_CLAUDE_BIN", str(missing))


@pytest.fixture(autouse=True)
def _no_aws_login(monkeypatch, tmp_path_factory):
    # boto3 finds the developer's own account by itself, so take every login away.
    # Here and not in one test file: a new file would forget it.
    for name in [n for n in os.environ if n.startswith("AWS_")]:
        monkeypatch.delenv(name)
    nowhere = str(tmp_path_factory.getbasetemp() / "no-aws-in-tests")
    monkeypatch.setenv("AWS_CONFIG_FILE", nowhere)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", nowhere)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


@pytest.fixture(autouse=True)
def _clean_state():
    sdk.ensure_tracing("tests")
    sdk.reset_tracing()
    sdk.CONFIG.capture_content = True
    get_settings.cache_clear()
    llm_base.BUDGET = None
    yield
    sdk.reset_tracing()
    get_settings.cache_clear()
    llm_base.BUDGET = None


@pytest.fixture
def spans():
    """Every span finished during the test, in memory."""
    exporter = InMemorySpanExporter()
    sdk.ROUTER.add(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def trace_db(tmp_path):
    """A SQLite trace store that receives every span finished in the test."""
    path = tmp_path / "traces.db"
    sdk.setup_tracing("tests", store=path, batch=False)
    return path
