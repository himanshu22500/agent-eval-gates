"""Datasets load/save in YAML and JSONL; metrics are computed one way."""

from __future__ import annotations

import pytest

from agent_eval_gates.evals.models import (
    AgentRun,
    Case,
    CaseResult,
    Dataset,
    Expected,
    RunReport,
    Score,
    compute_metrics,
)
from agent_eval_gates.tracing.tree import ToolCall

YAML = """
name: support
description: refunds and shipping
cases:
  - id: refund-1
    input: "Where is my refund for A1001?"
    expected:
      tools: [lookup_order]
      output_contains: [A1001]
    tags: [refunds]
  - id: json-1
    input: {question: "status", order_id: "A2"}
    expected:
      json_schema: {type: object, required: [status]}
"""


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "support.yaml"
    path.write_text(YAML)
    dataset = Dataset.load(path)
    assert dataset.name == "support" and len(dataset.cases) == 2
    case = dataset.get("refund-1")
    assert case.expected.tools[0].name == "lookup_order"  # str shorthand
    assert case.expected.tool_order == "in_order"
    dataset.save(tmp_path / "copy.yaml")
    assert Dataset.load(tmp_path / "copy.yaml") == dataset


def test_jsonl_round_trip(tmp_path):
    dataset = Dataset(
        name="d", cases=[Case(id="a", input="x"), Case(id="b", input={"k": 1})]
    )
    dataset.save(tmp_path / "d.jsonl")
    assert Dataset.load(tmp_path / "d.jsonl") == dataset


def test_duplicate_ids_and_unknown_fields_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        Dataset(name="d", cases=[Case(id="a", input=1), Case(id="a", input=2)])
    with pytest.raises(ValueError):
        Expected.model_validate({"tools_called": ["x"]})


def test_add_case():
    dataset = Dataset(name="d")
    dataset.add_case(Case(id="a", input=1))
    with pytest.raises(ValueError):
        dataset.add_case(Case(id="a", input=2))
    dataset.add_case(Case(id="a", input=3), replace=True)
    assert dataset.get("a").input == 3


def _result(case_id, passed, latency, tools=0, error=None):
    return CaseResult(
        case_id=case_id,
        run=AgentRun(
            case_id=case_id,
            latency_ms=latency,
            error=error,
            llm_calls=2,
            tool_calls=[ToolCall(name="t")] * tools,
        ),
        scores=[Score(name="contains", value=1.0 if passed else 0.0, passed=passed)],
    )


def test_metrics():
    cases = [
        _result("a", True, 100, tools=1),
        _result("b", True, 200, tools=2),
        _result("c", False, 300, error="boom"),
        _result("d", True, 400, tools=1),
    ]
    m = compute_metrics(cases)
    assert m["pass_rate"] == 0.75 and m["error_rate"] == 0.25
    assert m["contains.pass_rate"] == 0.75 and m["contains.mean"] == 0.75
    assert m["latency_p50_ms"] == 200 and m["latency_p95_ms"] == 400
    assert m["tool_calls_mean"] == 1.0 and m["llm_calls_mean"] == 2.0


def test_report_round_trip(tmp_path):
    report = RunReport(
        run_id="r1", dataset="d", agent="a", cases=[_result("a", False, 1)]
    )
    report.metrics = compute_metrics(report.cases)
    report.save(tmp_path / "r.json")
    loaded = RunReport.load(tmp_path / "r.json")
    assert loaded == report
    assert [c.case_id for c in loaded.failing] == ["a"]
