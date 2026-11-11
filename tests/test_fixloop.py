"""The fix loop: failing trace → regression case → dataset (→ fix proposal)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest
from typer.testing import CliRunner

from agent_eval_gates.cli import app
from agent_eval_gates.config import get_settings
from agent_eval_gates.evals.models import Case, Dataset, Expected
from agent_eval_gates.fixloop.infer import INFER_SCHEMA, infer_expectations
from agent_eval_gates.fixloop.propose import SECTIONS, propose_fix
from agent_eval_gates.fixloop.regression import (
    MissingInputError,
    add_to_dataset,
    build_regression_case,
    input_redactions,
    merge_expected,
    summarize_trace,
)
from agent_eval_gates.llm import FakeProvider, LLMError
from agent_eval_gates.tracing import CONFIG, TraceStore, agent, digest, tool
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.tree import TraceDigest

runner = CliRunner()


@tool()
def lookup_order(order_id: str) -> dict:
    """Look up an order."""
    return {"order_id": order_id, "status": "delivered"}


@tool()
def issue_refund(order_id: str, amount: float) -> dict:
    """Refund an order."""
    if amount > 100:
        raise ValueError("amount over the refund limit")
    return {"order_id": order_id, "refunded": amount}


@agent("support")
def support(question: str) -> str:
    # The bug the fix loop pins: it refunds without looking up the order.
    issue_refund("A1", 20.0)
    return "Refunded A1."


def _failing_trace(trace_db) -> str:
    """Run the agent once; the newest trace id in the store."""
    support("Refund order A1 please, it never arrived")
    store = TraceStore(trace_db)
    try:
        (summary,) = store.traces(limit=1)
    finally:
        store.close()
    return summary.trace_id


def _digest(trace_db, trace_id):
    store = TraceStore(trace_db)
    try:
        return digest(store.spans(trace_id))
    finally:
        store.close()


def _fix(trace_db, trace_id, dataset, *args):
    return runner.invoke(
        app,
        [
            "fix",
            "from-trace",
            trace_id,
            "--dataset",
            str(dataset),
            "--store",
            str(trace_db),
            *args,
        ],
    )


@pytest.fixture
def fake(monkeypatch):
    """Route the CLI's model to a FakeProvider; records the model string."""
    holder = {"provider": FakeProvider([]), "models": []}

    def get_provider(model: str):
        holder["models"].append(model)
        return holder["provider"]

    monkeypatch.setattr("agent_eval_gates.fixloop.cli.get_provider", get_provider)
    return holder


# --- the trace summary and the case -------------------------------------------- #


def test_summary_lists_input_output_and_numbered_tool_calls(trace_db):
    @agent("support")
    def run(question: str) -> str:
        lookup_order("A1")
        try:
            issue_refund("A1", 500.0)
        except ValueError:
            pass
        return "x" * 1000

    run("refund A1")
    store = TraceStore(trace_db)
    (summary,) = store.traces(limit=1)
    text = summarize_trace(digest(store.spans(summary.trace_id)))
    store.close()
    assert text.splitlines()[0].startswith(f"trace {summary.trace_id} · agent support")
    assert 'input:  "refund A1"' in text
    assert "tool calls (2):" in text
    assert '  1. lookup_order({"order_id": "A1"}) → {"order_id": "A1"' in text
    assert "  2. issue_refund(" in text and "✗ error: " in text
    assert "over the refund limit" in text
    output_line = next(line for line in text.splitlines() if line.startswith("output"))
    assert output_line.endswith("…") and len(output_line) < 450  # truncated


def test_build_regression_case_from_a_trace(trace_db):
    trace_id = _failing_trace(trace_db)
    d = _digest(trace_db, trace_id)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
    case = build_regression_case(
        d,
        expect_tools=["lookup_order", "issue_refund"],
        forbid_tools=["delete_account"],
        must_contain=["A1", " A1 ", ""],
        rubric="Checks the order before refunding.",
        note="refunded without a lookup",
        now=now,
    )
    assert case.id == f"regression-{trace_id[:8]}"
    assert case.input == "Refund order A1 please, it never arrived"
    assert [t.name for t in case.expected.tools] == ["lookup_order", "issue_refund"]
    assert case.expected.tool_order == "in_order"
    assert case.expected.forbidden_tools == ["delete_account"]
    assert case.expected.output_contains == ["A1"]  # cleaned and deduped
    assert case.tags == ["regression"]
    assert case.metadata == {
        "source_trace_id": trace_id,
        "observed_output": "Refunded A1.",
        "observed_tools": ["issue_refund"],
        "observed_error": None,
        "note": "refunded without a lookup",
        "created_at": "2026-12-06T12:00:00+00:00",
    }


def test_a_case_must_assert_something(trace_db):
    d = _digest(trace_db, _failing_trace(trace_db))
    with pytest.raises(ValueError, match="must assert something"):
        build_regression_case(d)
    with pytest.raises(ValueError, match="must assert something"):
        build_regression_case(d, expect_tools=["  "], tool_order="exact")
    with pytest.raises(ValueError, match="both expected and forbidden"):
        build_regression_case(d, expect_tools=["x"], forbid_tools=["x"])


def test_a_trace_without_captured_input_cant_become_a_case(trace_db, tmp_path):
    CONFIG.capture_content = False
    trace_id = _failing_trace(trace_db)
    d = _digest(trace_db, trace_id)
    with pytest.raises(MissingInputError, match="Content capture must be on"):
        build_regression_case(d, expect_tools=["lookup_order"])
    dataset = tmp_path / "evals.yaml"
    result = _fix(trace_db, trace_id, dataset, "--expect-tool", "lookup_order")
    assert result.exit_code == 2
    assert "no captured agent input" in result.output
    assert not dataset.exists()


def test_a_truncated_input_cant_become_a_case(trace_db):
    CONFIG.max_attribute_chars = 50
    try:
        support("a very long question " * 20)
    finally:
        CONFIG.max_attribute_chars = 16_000
    store = TraceStore(trace_db)
    (summary,) = store.traces(limit=1)
    d = digest(store.spans(summary.trace_id))
    store.close()
    with pytest.raises(MissingInputError, match="truncated"):
        build_regression_case(d, expect_tools=["lookup_order"])


def test_redacted_and_nested_truncated_inputs():
    redacted = TraceDigest(
        trace_id="f" * 32,
        input={"question": "mail [REDACTED:email] or [REDACTED:phone]", "n": 1},
    )
    assert input_redactions(redacted) == ["[REDACTED:email]", "[REDACTED:phone]"]
    case = build_regression_case(redacted, must_contain=["sent"])
    assert case.input == redacted.input  # replayed as captured, with a warning
    truncated = TraceDigest(trace_id="f" * 32, input={"q": "long…[truncated 12 chars]"})
    with pytest.raises(MissingInputError, match="truncated"):
        build_regression_case(truncated, must_contain=["x"])


def test_explicit_flags_win_over_a_proposal():
    proposal = Expected(
        tools=["issue_refund"], output_contains=["A1"], rubric="model rubric"
    )
    merged = merge_expected(
        proposal,
        expect_tools=["lookup_order", "issue_refund"],
        must_contain=["refund"],
        rubric="my rubric",
        tool_order="exact",
    )
    assert [t.name for t in merged.tools] == ["lookup_order", "issue_refund"]
    assert merged.output_contains == ["A1", "refund"]
    assert merged.rubric == "my rubric" and merged.tool_order == "exact"


# --- the CLI ------------------------------------------------------------------ #


def test_cli_adds_a_case_built_from_flags(trace_db, tmp_path):
    trace_id = _failing_trace(trace_db)
    dataset = tmp_path / "evals" / "support.yaml"
    result = _fix(
        trace_db,
        trace_id[:8],  # a prefix resolves
        dataset,
        "--expect-tool",
        "lookup_order",
        "--expect-tool",
        "issue_refund",
        "--forbid-tool",
        "delete_account",
        "--contains",
        "A1",
        "--not-contains",
        "refunded twice",
        "--tool-order",
        "exact",
        "--note",
        "refunded without checking the order",
    )
    assert result.exit_code == 0, result.output
    assert "issue_refund" in result.output  # the trace summary is shown
    assert f"created case regression-{trace_id[:8]}" in result.output
    assert "aeg gate run --report runs/current.json" in result.output
    case = Dataset.load(dataset).get(f"regression-{trace_id[:8]}")
    assert case.input == "Refund order A1 please, it never arrived"
    assert [t.name for t in case.expected.tools] == ["lookup_order", "issue_refund"]
    assert case.expected.tool_order == "exact"
    assert case.expected.forbidden_tools == ["delete_account"]
    assert case.expected.output_not_contains == ["refunded twice"]
    assert case.metadata["source_trace_id"] == trace_id
    assert case.metadata["note"] == "refunded without checking the order"


def test_cli_usage_errors(trace_db, tmp_path, fake):
    trace_id = _failing_trace(trace_db)
    dataset = tmp_path / "support.yaml"
    nothing = _fix(trace_db, trace_id, dataset)
    assert nothing.exit_code == 2 and "must assert something" in nothing.output
    assert not dataset.exists()
    unknown = _fix(trace_db, "ffffffff", dataset, "--contains", "A1")
    assert unknown.exit_code == 2 and "no trace matching" in unknown.output
    no_store = runner.invoke(
        app,
        [
            "fix",
            "from-trace",
            trace_id,
            "--dataset",
            str(dataset),
            "--store",
            str(tmp_path / "missing.db"),
            "--contains",
            "A1",
        ],
    )
    assert no_store.exit_code == 2 and "no trace store" in no_store.output
    wrong_suffix = _fix(trace_db, trace_id, tmp_path / "d.txt", "--contains", "A1")
    assert wrong_suffix.exit_code == 2
    # None of these reached the model.
    assert fake["models"] == []


def test_cli_infer_merges_the_model_proposal(trace_db, tmp_path, fake):
    fake["provider"] = FakeProvider(
        [
            {
                "rationale": "It refunded before looking the order up.",
                "tools": ["lookup_order", "issue_refund", "invented_tool"],
                "forbidden_tools": [],
                "output_contains": ["A1", "", "A1"],
                "output_not_contains": [],
                "rubric": "The answer confirms the order status before a refund.",
            }
        ]
    )
    trace_id = _failing_trace(trace_db)
    dataset = tmp_path / "support.yaml"
    note = "it must call lookup_order before issue_refund"
    result = _fix(
        trace_db,
        trace_id,
        dataset,
        "--infer",
        "--note",
        note,
        "--forbid-tool",
        "delete_account",
        "--model",
        "claude-code:claude-opus-5-5",
    )
    assert result.exit_code == 0, result.output
    assert fake["models"] == ["claude-code:claude-opus-5-5"]
    assert "It refunded before looking the order up." in result.output
    assert "invented_tool" in result.output  # reported as dropped
    case = Dataset.load(dataset).cases[0]
    expected = case.expected
    # lookup_order is named in the note, issue_refund is in the trace; the
    # invented name is in neither and is dropped.
    assert [t.name for t in expected.tools] == ["lookup_order", "issue_refund"]
    assert expected.forbidden_tools == ["delete_account"]  # the flag, merged in
    assert expected.output_contains == ["A1"]
    assert expected.rubric.startswith("The answer confirms")
    ((system, prompt, schema),) = fake["provider"].calls
    assert schema == INFER_SCHEMA
    assert "Never invent a tool name" in system
    assert note in prompt and "issue_refund" in prompt


def test_cli_uses_the_configured_fix_model(trace_db, tmp_path, fake, monkeypatch):
    monkeypatch.setenv("AEG_FIX_MODEL", "anthropic:claude-opus-5-5")
    get_settings.cache_clear()  # tracing setup already read the settings
    fake["provider"] = FakeProvider(
        [
            {
                "rationale": "",
                "tools": [],
                "forbidden_tools": ["issue_refund"],
                "output_contains": [],
                "output_not_contains": [],
                "rubric": "",
            }
        ]
    )
    trace_id = _failing_trace(trace_db)
    result = _fix(trace_db, trace_id, tmp_path / "d.yaml", "--infer")
    assert result.exit_code == 0, result.output
    assert fake["models"] == ["anthropic:claude-opus-5-5"]
    assert Dataset.load(tmp_path / "d.yaml").cases[0].expected.forbidden_tools == [
        "issue_refund"
    ]


def test_cli_infer_that_proposes_nothing_is_an_error(trace_db, tmp_path, fake):
    fake["provider"] = FakeProvider(
        [
            {
                "rationale": "Nothing clearly failed.",
                "tools": [],
                "forbidden_tools": [],
                "output_contains": [],
                "output_not_contains": [],
                "rubric": "",
            }
        ]
    )
    trace_id = _failing_trace(trace_db)
    result = _fix(trace_db, trace_id, tmp_path / "d.yaml", "--infer")
    assert result.exit_code == 2 and "must assert something" in result.output
    assert not (tmp_path / "d.yaml").exists()


def test_cli_model_failure_exits_1(trace_db, tmp_path, fake):
    fake["provider"] = FakeProvider([LLMError("claude timed out")])
    trace_id = _failing_trace(trace_db)
    result = _fix(trace_db, trace_id, tmp_path / "d.yaml", "--infer", "--note", "x")
    assert result.exit_code == 1 and "claude timed out" in result.output


def test_cli_propose_writes_a_draft(trace_db, tmp_path, fake):
    reply = "\n\n".join(f"## {s}\n\nText." for s in SECTIONS)
    fake["provider"] = FakeProvider([reply])
    prompt_file = tmp_path / "prompts" / "support.md"
    prompt_file.parent.mkdir()
    prompt_file.write_text("You are a support agent. Refund whenever asked.\n")
    trace_id = _failing_trace(trace_db)
    out_dir = tmp_path / "fixes"
    result = _fix(
        trace_db,
        trace_id,
        tmp_path / "support.yaml",
        "--expect-tool",
        "lookup_order",
        "--propose",
        "--prompt-file",
        str(prompt_file),
        "--out-dir",
        str(out_dir),
        "--note",
        "refunds without checking",
    )
    assert result.exit_code == 0, result.output
    path = out_dir / f"regression-{trace_id[:8]}.md"
    text = path.read_text()
    assert text.startswith(f"# Fix proposal: `regression-{trace_id[:8]}`")
    assert "nothing was changed" in text and trace_id in text
    assert "## Likely root cause" in text
    ((system, prompt, schema),) = fake["provider"].calls
    assert schema is None
    assert "Refund whenever asked." in prompt  # the prompt text reached the model
    assert str(prompt_file) in prompt
    assert "lookup_order" in prompt  # so did the regression case
    assert "unified diff" in system


def test_cli_dry_run_changes_nothing(trace_db, tmp_path, fake):
    fake["provider"] = FakeProvider(["## What went wrong\n\nIt skipped a lookup."])
    trace_id = _failing_trace(trace_db)
    dataset = tmp_path / "support.yaml"
    result = _fix(
        trace_db,
        trace_id,
        dataset,
        "--contains",
        "A1",
        "--propose",
        "--out-dir",
        str(tmp_path / "fixes"),
        "--dry-run",
    )
    assert result.exit_code == 0, result.output
    assert "dry run" in result.output and "It skipped a lookup." in result.output
    assert not dataset.exists() and not (tmp_path / "fixes").exists()


def test_cli_duplicate_id_needs_replace(trace_db, tmp_path):
    trace_id = _failing_trace(trace_db)
    dataset = tmp_path / "support.yaml"
    first = _fix(
        trace_db, trace_id, dataset, "--case-id", "refund-a1", "--contains", "A1"
    )
    assert first.exit_code == 0, first.output
    again = _fix(
        trace_db, trace_id, dataset, "--case-id", "refund-a1", "--contains", "x"
    )
    assert again.exit_code == 2 and "--replace" in again.output
    assert Dataset.load(dataset).get("refund-a1").expected.output_contains == ["A1"]
    replaced = _fix(
        trace_db,
        trace_id,
        dataset,
        "--case-id",
        "refund-a1",
        "--contains",
        "x",
        "--replace",
    )
    assert replaced.exit_code == 0, replaced.output
    assert "replaced case refund-a1" in replaced.output
    cases = Dataset.load(dataset).cases
    assert len(cases) == 1 and cases[0].expected.output_contains == ["x"]


# --- writing to the dataset file ---------------------------------------------- #

YAML_DATASET = """\
# Support agent evals. Comments like this one must survive the fix loop.
name: support
description: refunds and shipping
cases:
  - id: refund-1  # the happy path
    input: "Where is my refund for A1001?"
    expected:
      tools: [lookup_order]
"""


def _case(case_id: str = "regression-1") -> Case:
    return Case(
        id=case_id,
        input={"question": "Refund A1", "user": "u1"},
        expected=Expected(tools=["lookup_order"], output_contains=["A1"]),
        tags=["regression"],
        metadata={"source_trace_id": "abc", "note": "multi\nline: note"},
    )


def test_yaml_dataset_keeps_its_comments(tmp_path):
    path = tmp_path / "support.yaml"
    path.write_text(YAML_DATASET)
    assert add_to_dataset(path, _case()) == "appended"
    text = path.read_text()
    assert text.startswith(YAML_DATASET)  # untouched, comments and all
    dataset = Dataset.load(path)
    assert [c.id for c in dataset.cases] == ["refund-1", "regression-1"]
    assert dataset.get("regression-1") == _case()
    assert dataset.name == "support"


def test_yaml_dataset_is_rewritten_when_appending_is_unsafe(tmp_path):
    path = tmp_path / "support.yml"
    # `cases` isn't the last key: appended text would land under `name`, so
    # the file is rewritten instead.
    original = "cases:\n  - id: a\n    input: 1\nname: support\n"
    path.write_text(original)
    assert add_to_dataset(path, _case()) == "appended"
    assert not path.read_text().startswith(original)
    dataset = Dataset.load(path)
    assert [c.id for c in dataset.cases] == ["a", "regression-1"]
    assert dataset.name == "support"
    # A bare list of cases is appended to as a list.
    bare = tmp_path / "bare.yaml"
    bare.write_text("- id: a\n  input: 1\n")
    add_to_dataset(bare, _case())
    assert bare.read_text().startswith("- id: a\n  input: 1\n- id: regression-1")
    # Replacing rewrites the file through Dataset.save.
    assert add_to_dataset(bare, _case(), replace=True) == "replaced"
    assert [c.id for c in Dataset.load(bare).cases] == ["a", "regression-1"]


def test_jsonl_dataset_gains_one_line(tmp_path):
    path = tmp_path / "support.jsonl"
    original = '{"id": "a", "input": "x"}\n{"id": "b",   "input": "y"}'  # no final \n
    path.write_text(original)
    assert add_to_dataset(path, _case()) == "appended"
    lines = path.read_text().splitlines()
    assert lines[:2] == original.splitlines()  # untouched byte for byte
    assert json.loads(lines[2])["id"] == "regression-1"
    assert Dataset.load(path).get("regression-1") == _case()

    with pytest.raises(ValueError, match="already exists"):
        add_to_dataset(path, _case())
    changed = _case().model_copy(update={"input": "new input"})
    assert add_to_dataset(path, changed, replace=True) == "replaced"
    lines = path.read_text().splitlines()
    assert len(lines) == 3 and lines[1] == '{"id": "b",   "input": "y"}'
    assert Dataset.load(path).get("regression-1").input == "new input"


# --- the model calls, directly ------------------------------------------------- #


def test_infer_cleans_contradictions(trace_db, spans):
    d = _digest(trace_db, _failing_trace(trace_db))
    provider = FakeProvider(
        [
            '```json\n{"rationale": "r", "tools": ["issue_refund"], '
            '"forbidden_tools": ["issue_refund"], "output_contains": ["A1"], '
            '"output_not_contains": ["A1", "sorry"], "rubric": "  "}\n```'
        ]
    )
    expected, rationale = asyncio.run(
        infer_expectations(d, note=None, provider=provider)
    )
    assert expected.tools == [] and expected.forbidden_tools == []
    assert expected.output_contains == [] and expected.output_not_contains == ["sorry"]
    assert expected.rubric is None
    assert "both expected and forbidden" in rationale
    assert "infer from the trace alone" in provider.calls[0][1]
    purposes = [s.attributes.get(C.AEG_LLM_PURPOSE) for s in spans.get_finished_spans()]
    assert "fix" in purposes


def test_infer_rejects_a_reply_that_is_not_json(trace_db):
    d = _digest(trace_db, _failing_trace(trace_db))
    with pytest.raises(LLMError, match="not valid JSON"):
        asyncio.run(infer_expectations(d, note="x", provider=FakeProvider(["no idea"])))


def test_propose_without_a_prompt_and_with_an_empty_reply(trace_db):
    d = _digest(trace_db, _failing_trace(trace_db))
    case = build_regression_case(d, expect_tools=["lookup_order"])
    provider = FakeProvider(["## What went wrong\n\nx", "   "])
    text = asyncio.run(propose_fix(d, case, provider=provider))
    assert "The agent's prompt was not provided." in provider.calls[0][1]
    assert text.endswith("## What went wrong\n\nx\n")
    with pytest.raises(LLMError, match="empty"):
        asyncio.run(propose_fix(d, case, provider=provider))
