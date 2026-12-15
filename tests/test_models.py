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


# --- repeats --------------------------------------------------------------------- #

# A report as 0.1.0 wrote it, before repeats existed.
OLD_REPORT = """{
  "schema_version": 1,
  "run_id": "20261206-142233-1a2b3c",
  "dataset": "support",
  "agent": "support",
  "agent_version": "v1",
  "started_at": "2026-12-06T14:22:33Z",
  "duration_s": 1.5,
  "concurrency": 4,
  "metrics": {"n_cases": 2.0, "pass_rate": 0.5},
  "cases": [
    {"case_id": "a", "run": {"case_id": "a", "trace_id": "ab"},
     "scores": [{"name": "contains", "value": 1.0, "passed": true}]},
    {"case_id": "b", "run": {"case_id": "b", "error": "boom"}, "scores": []}
  ]
}"""


def _attempt(passed, latency=100.0, error=None, tools=0):
    return _result("x", passed, latency, tools=tools, error=error)


def test_a_report_without_repeats_still_loads(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(OLD_REPORT)
    report = RunReport.load(path)
    assert report.repeats == 1
    a, b = report.cases
    assert (a.n_attempts, a.passes, a.passed, a.intermittent) == (1, 1, True, False)
    assert (b.n_attempts, b.passes, b.passed) == (1, 0, False)
    assert a.attempts == [] and a.stats is None
    assert len(a.all_attempts) == 1 and a.all_attempts[0].run.trace_id == "ab"


def test_a_single_run_is_written_as_before(tmp_path):
    report = RunReport(
        run_id="r1", dataset="d", agent="a", cases=[_result("a", True, 1)]
    )
    report.metrics = compute_metrics(report.cases)
    data = report.model_dump(mode="json")
    assert "repeats" not in data
    assert set(data["cases"][0]) == {"case_id", "run", "scores"}
    assert "pass_at_k" not in report.metrics and "pass_all_k" not in report.metrics


def test_a_repeated_case_keeps_every_attempt():
    attempts = [
        _attempt(True, 100, tools=1).all_attempts[0],
        _attempt(False, 300, tools=2, error="boom").all_attempts[0],
        _attempt(True, 200, tools=3).all_attempts[0],
    ]
    case = CaseResult.from_attempts("x", attempts)
    assert case.n_attempts == 3 and case.passes == 2
    assert case.intermittent and not case.passed
    # run and scores are the first failing attempt's: readers that know one
    # run, and the trace id the gate prints, point at a failure.
    assert case.run.error == "boom"
    stats = case.stats
    assert (stats.attempts, stats.passes) == (3, 2)
    assert (stats.pass_at_k, stats.pass_all_k) == (1.0, 0.0)
    assert stats.metrics["latency_ms"].mean == 200.0
    assert stats.metrics["latency_ms"].variance == 10000.0  # sample variance
    assert stats.metrics["tool_calls"].mean == 2.0
    assert stats.metrics["contains.value"].mean == pytest.approx(0.666667)
    # Every attempt passing: the first is shown.
    clean = CaseResult.from_attempts("y", [attempts[0], attempts[2]])
    assert clean.passed and clean.run.latency_ms == 100
    # One attempt is today's single-run result.
    single = CaseResult.from_attempts("z", [attempts[1]])
    assert single.attempts == [] and single.stats is None and not single.passed
    with pytest.raises(ValueError):
        CaseResult.from_attempts("none", [])


def test_metrics_over_attempts():
    def case(case_id, *outcomes):
        return CaseResult.from_attempts(
            case_id, [_attempt(ok).all_attempts[0] for ok in outcomes]
        )

    cases = [
        case("always", True, True, True, True),
        case("flaky", True, False, True, False),
        case("broken", False, False, False, False),
    ]
    m = compute_metrics(cases)
    assert m["n_cases"] == 3
    assert m["pass_rate"] == pytest.approx(6 / 12)  # per attempt
    assert m["contains.pass_rate"] == pytest.approx(6 / 12)
    assert m["pass_at_k"] == pytest.approx(2 / 3)  # always, flaky
    assert m["pass_all_k"] == pytest.approx(1 / 3)  # always


def test_a_repeated_report_round_trips(tmp_path):
    case = CaseResult.from_attempts(
        "x", [_attempt(True).all_attempts[0], _attempt(False).all_attempts[0]]
    )
    report = RunReport(run_id="r", dataset="d", agent="a", repeats=2, cases=[case])
    report.metrics = compute_metrics(report.cases)
    report.save(tmp_path / "r.json")
    loaded = RunReport.load(tmp_path / "r.json")
    assert loaded == report
    assert loaded.repeats == 2 and loaded.cases[0].passes == 1
    with pytest.raises(ValueError):
        RunReport(run_id="r", dataset="d", agent="a", repeats=0)
