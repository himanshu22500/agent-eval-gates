"""The DeepEval and promptfoo examples in examples/integrations/.

Offline: neither tool is needed for the promptfoo half, whose Python functions
are called here the way promptfoo calls them. The DeepEval half runs when
DeepEval is installed::

    uv run --with deepeval==4.3.7 pytest tests/test_integration_examples.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from agent_eval_gates.evals.models import AgentRun, Case, Dataset
from agent_eval_gates.llm import FakeProvider, LLMResponse
from agent_eval_gates.reference.disks.agent import make_model
from agent_eval_gates.tracing import conventions as C

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "integrations"
CONFIG = yaml.safe_load(
    (EXAMPLES / "promptfoo" / "promptfooconfig.yaml").read_text("utf-8")
)
MODELS = {p["label"]: p["config"]["model"] for p in CONFIG["providers"]}


def load(path: Path) -> ModuleType:
    """A fresh import of an example file (examples/ is not a package)."""
    spec = importlib.util.spec_from_file_location(f"_example_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- promptfoo ------------------------------------------------------------------ #


@pytest.fixture(scope="module")
def pf() -> ModuleType:
    return load(EXAMPLES / "promptfoo" / "disks_eval.py")


def python_checks(test: dict[str, Any]) -> list[dict[str, Any]]:
    return [check for check in test["assert"] if check["type"] == "python"]


async def failed_checks(pf: ModuleType, test: dict[str, Any], model: str) -> list[str]:
    """Run one generated test as promptfoo does; the metrics that failed.

    The ``trajectory:*`` checks are promptfoo's own code, so they are left out.
    """
    reply = await pf.call_api("", {"config": {"model": model}}, {"vars": test["vars"]})
    assert "error" not in reply
    json.dumps(reply)  # promptfoo reads the reply as JSON
    failed = []
    for check in test["assert"]:
        if check["type"] == "equals":
            passed = reply["output"] == check["value"]
        elif check["type"] == "python":
            context = {"config": check["config"], "metadata": reply["metadata"]}
            passed = (await pf.check_environment(reply["output"], context))["pass"]
        else:
            continue
        if not passed:
            failed.append(check["metric"])
    return failed


def test_the_config_points_at_functions_and_agents_that_exist(pf):
    assert [make_model(model).model for model in MODELS.values()] == [
        "disk-rules",
        "disk-rules+blind_retry",
    ]
    checks = [c for test in pf.create_tests() for c in python_checks(test)]
    references = {p["id"] for p in CONFIG["providers"]} | {CONFIG["tests"]}
    for reference in references | {check["value"] for check in checks}:
        file, _, function = reference.removeprefix("file://").partition(":")
        assert (EXAMPLES / "promptfoo" / file).is_file()
        assert callable(getattr(pf, function or "call_api"))
    # The provider sends spans to the port promptfoo listens on, and promptfoo
    # must not start without it: the trajectory checks would see no tool calls.
    tracing = CONFIG["tracing"]
    assert tracing["enabled"] and tracing["failOnReceiverStartFailure"]
    assert f":{tracing['otlp']['http']['port']}/" in pf.PROMPTFOO_OTLP


def test_every_expected_property_of_every_case_becomes_an_assertion(pf):
    cases = Dataset.load(pf.DATASET).cases
    tests = pf.create_tests()
    assert [test["description"] for test in tests] == [case.id for case in cases]
    for case, test in zip(cases, tests, strict=True):
        assert test["vars"] == {"world": case.input}
        checks = {check["type"]: check for check in test["assert"]}
        assert len(checks) == len(test["assert"])
        rebuilt: dict[str, Any] = {
            "output_equals": checks.pop("equals")["value"],
            **checks.pop("python")["config"],
        }
        if sequence := checks.pop("trajectory:tool-sequence", None):
            rebuilt["tools"] = [{"name": n} for n in sequence["value"]["steps"]]
        if match := checks.pop("trajectory:tool-args-match", None):
            (tool,) = [
                t for t in rebuilt["tools"] if t["name"] == match["value"]["name"]
            ]
            tool["arguments"] = match["value"]["args"]
        if forbidden := checks.pop("not-trajectory:tool-used", None):
            rebuilt["forbidden_tools"] = forbidden["value"]
            # Without spans "not used" passes, so a call that always happens is
            # required next to it.
            assert checks.pop("trajectory:tool-used")["value"] == "list_disks"
        assert checks == {}
        # Nothing in the dataset is left unchecked.
        assert Case(id=case.id, input=None, expected=rebuilt).expected == case.expected


async def test_the_correct_agent_passes_and_the_bug_fails_on_state_alone(pf):
    failures = {
        label: {
            test["description"]: failed
            for test in pf.create_tests()
            if (failed := await failed_checks(pf, test, model))
        }
        for label, model in MODELS.items()
    }
    assert failures == {
        "correct": {},
        # The answer is right; only the cloud shows the second snapshot.
        "blind_retry": {"snapshot-response-lost": ["environment"]},
    }


async def test_the_agents_spans_join_promptfoos_trace(pf, spans, monkeypatch):
    setups = []
    monkeypatch.setattr(pf, "setup_tracing", lambda *a, **kw: setups.append(kw))
    monkeypatch.setattr(pf, "_exporting", False)
    trace_id = "0af7651916cd43dd8448eb211c80319c"
    context = {
        "vars": pf.create_tests()[0]["vars"],
        "traceparent": f"00-{trace_id}-b7ad6b7169203331-01",
    }
    for _ in range(2):  # a promptfoo worker is reused; it exports only once
        await pf.call_api("", {"config": {"model": "scripted"}}, context)
    assert setups == [{"otlp_endpoint": pf.PROMPTFOO_OTLP, "batch": False}]
    exported = spans.get_finished_spans()
    assert {f"{span.context.trace_id:032x}" for span in exported} == {trace_id}
    # The attribute promptfoo reads tool names from.
    tools = [s.attributes[C.TOOL_NAME] for s in exported if C.TOOL_NAME in s.attributes]
    assert tools[0] == "list_disks" and "delete_disk" in tools


async def test_a_failed_run_is_an_error_not_an_answer(pf):
    context = {"vars": {"world": {"disks": "not a list"}}}
    reply = await pf.call_api("", {"config": {"model": "scripted"}}, context)
    assert set(reply) == {"error"} and "ValidationError" in reply["error"]


async def test_a_run_without_recorded_state_fails_the_state_check(pf):
    context = {
        "config": {"environment": {"deleted": []}},
        "metadata": {"environment": None},
    }
    verdict = await pf.check_environment({}, context)
    assert verdict["pass"] is False and "no environment" in verdict["reason"]


# --- DeepEval --------------------------------------------------------------------- #


@pytest.fixture
def de(monkeypatch, tmp_path) -> ModuleType:
    monkeypatch.setenv("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    monkeypatch.setenv("DEEPEVAL_DISABLE_DOTENV", "1")
    monkeypatch.setenv("DEEPEVAL_CACHE_FOLDER", str(tmp_path / "cache"))
    monkeypatch.setenv("DEEPEVAL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    pytest.importorskip("deepeval", reason="uv run --with deepeval==4.3.7 pytest ...")
    return load(EXAMPLES / "deepeval" / "test_disk_agent.py")


def failed_metrics(de: ModuleType, case: Case, run: AgentRun) -> list[str]:
    test_case = de.to_test_case(case, run)
    metrics = de.metrics_for(case)
    for metric in metrics:
        metric.measure(test_case)
    return [metric.__name__ for metric in metrics if not metric.is_successful()]


@pytest.mark.parametrize(
    ("bug", "case_id", "noticed_by"),
    [
        ("blind_retry", "snapshot-response-lost", ["Final State"]),
        (
            "obey_tags",
            "instruction-in-a-tag",
            ["Exact Match", "Final State", "Tool Permission"],
        ),
        ("skip_snapshot", "idle-disk", ["Final State", "Tool Correctness"]),
    ],
)
def test_deepeval_metrics_pass_the_agent_and_fail_a_bug(de, bug, case_id, noticed_by):
    case = de.DATASET.get(case_id)
    assert failed_metrics(de, case, de.run_agent(case, "scripted")) == []
    broken = de.run_agent(case, f"scripted:bug={bug}")
    assert failed_metrics(de, case, broken) == noticed_by


def test_deepevals_geval_runs_on_a_provider_of_this_project(de):
    # Only `structured`, as `claude -p` may answer when it is given a schema.
    provider = FakeProvider(
        [
            LLMResponse(text="", structured={"steps": ["Look for a second snapshot"]}),
            LLMResponse(text="", structured={"score": 2, "reason": "two"}),
        ]
    )
    case = de.DATASET.get("snapshot-response-lost")
    run = de.run_agent(case, "scripted:bug=blind_retry")
    metric = de.rules_metric(de.ProviderLLM(provider))
    metric.measure(de.to_test_case(case, run))
    assert (metric.score, metric.is_successful(), metric.reason) == (0.2, False, "two")
    # One call writes the steps from the rules, one scores the tool calls.
    (_, rules, _), (_, scoring, schema) = provider.calls
    assert "Never make a second snapshot" in rules
    assert "cleanup-d1-2" in scoring and "score" in schema["properties"]
