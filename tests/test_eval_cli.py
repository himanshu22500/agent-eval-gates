"""`aeg eval run` / `aeg eval compare` end to end, with a small agent module
written to a temp dir and a scripted judge."""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

from agent_eval_gates.cli import app
from agent_eval_gates.evals import cli as eval_cli
from agent_eval_gates.evals.models import RunReport
from agent_eval_gates.llm import FakeProvider
from agent_eval_gates.tracing.store import TraceStore

AGENT = """\
from agent_eval_gates.tracing import agent, tool

STATUS = {"A1": "shipped", "B2": "pending"}


@tool()
def lookup_order(order_id: str) -> dict:
    return {"order_id": order_id, "status": STATUS.get(order_id, "unknown")}


@agent("support")
def support(question):
    order = lookup_order(question["order_id"])
    return f"Order {order['order_id']} is {order['status']}."


class Session:
    \"\"\"Stands in for an agent that holds an MCP session.\"\"\"

    version = "session-v1"
    entered = 0

    async def __aenter__(self):
        Session.entered += 1
        return support

    async def __aexit__(self, *exc):
        return None


session = Session()
"""

DATASET = {
    "name": "support",
    "cases": [
        {
            "id": "a1",
            "input": {"order_id": "A1"},
            "expected": {
                "output_contains": ["shipped"],
                "tools": [{"name": "lookup_order", "arguments": {"order_id": "A1"}}],
            },
        },
        {
            "id": "b2",
            "input": {"order_id": "B2"},
            "expected": {"output_contains": ["shipped"], "tools": ["lookup_order"]},
        },
    ],
}

WIDE = {"COLUMNS": "200"}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A temp project: the agent module, a dataset, and the cwd set there."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "cli_support_agent.py").write_text(AGENT)
    (tmp_path / "support.yaml").write_text(yaml.safe_dump(DATASET))
    return tmp_path


def invoke(*args: str):
    return CliRunner().invoke(app, list(args), env=WIDE)


def test_eval_run_end_to_end(project):
    result = invoke(
        "eval",
        "run",
        "--dataset",
        "support.yaml",
        "--agent",
        "cli_support_agent:support",
        "--agent-version",
        "v1",
        "--no-judge",
        "--store",
        "traces.db",
        "--out",
        "runs/report.json",
    )
    # A failing case is not a failing command: the gate decides.
    assert result.exit_code == 0, result.output
    report = RunReport.load(project / "runs" / "report.json")
    assert (report.dataset, report.agent, report.agent_version) == (
        "support",
        "support",
        "v1",
    )
    assert [c.passed for c in report.cases] == [True, False]
    failing = report.case("b2")
    assert failing.run.tool_calls[0].arguments == {"order_id": "B2"}
    markdown = (project / "runs" / "report.md").read_text()
    assert "## Failing cases (1)" in markdown and failing.run.trace_id in markdown

    out = result.output
    assert "support@v1 on support: 1/2 passed (50.0 %)" in out
    assert "contains: missing: 'shipped'" in out
    assert failing.run.trace_id in out

    # Every case's trace is in the store, tagged with the run id.
    store = TraceStore(project / "traces.db")
    traces = store.traces(eval_run_id=report.run_id)
    assert {t.eval_case_id for t in traces} == {"a1", "b2"}
    names = {s.name for s in store.spans(failing.run.trace_id)}
    assert names == {
        "eval case b2",
        "invoke_agent support",
        "execute_tool lookup_order",
    }
    store.close()


FLAKY_AGENT = """\
CALLS = {}


def support(question):
    order_id = question["order_id"]
    CALLS[order_id] = CALLS.get(order_id, 0) + 1
    # A1 fails every second attempt; B2 never ships.
    if order_id == "A1" and CALLS[order_id] % 2 == 0:
        return "Order A1 is lost."
    return "Order A1 is shipped." if order_id == "A1" else "Order B2 is pending."
"""


def test_eval_run_with_repeats(project):
    (project / "cli_flaky_agent.py").write_text(FLAKY_AGENT)
    data = {
        "name": "support",
        "cases": [
            {
                "id": c["id"],
                "input": c["input"],
                "expected": {"output_contains": ["shipped"]},
            }
            for c in DATASET["cases"]
        ],
    }
    (project / "flaky.yaml").write_text(yaml.safe_dump(data))
    result = invoke(
        "eval",
        "run",
        "-d",
        "flaky.yaml",
        "-a",
        "cli_flaky_agent:support",
        "--no-judge",
        "--store",
        "",
        "--repeats",
        "4",
        "-c",
        "1",
    )
    assert result.exit_code == 0, result.output
    report = RunReport.load(project / "runs" / "report.json")
    assert report.repeats == 4
    a1, b2 = report.cases
    assert (a1.n_attempts, a1.passes, b2.passes) == (4, 2, 0)
    assert report.metrics["pass_rate"] == 0.25
    assert report.metrics["pass_at_k"] == 0.5 and report.metrics["pass_all_k"] == 0.0
    out = result.output
    assert "2 cases x 4 attempts, pass rate 25.0 % of attempts" in out
    assert "pass@4 50.0 %, pass^4 0.0 %" in out
    assert "(0 passed every attempt, 1 intermittent, 1 failed every attempt)" in out
    assert "2/4" in out and "0/4" in out
    markdown = (project / "runs" / "report.md").read_text()
    assert "## Intermittent cases (1)" in markdown

    zero = invoke(
        "eval",
        "run",
        "-d",
        "flaky.yaml",
        "-a",
        "cli_flaky_agent:support",
        "--repeats",
        "0",
    )
    assert zero.exit_code == 2


def test_eval_run_enters_an_async_context_manager(project):
    result = invoke(
        "eval",
        "run",
        "-d",
        "support.yaml",
        "-a",
        f"{project / 'cli_support_agent.py'}:session",
        "--no-judge",
        "--store",
        "",
        "--markdown",
        "out.md",
        "-o",
        "out.json",
        "-c",
        "1",
    )
    assert result.exit_code == 0, result.output
    report = RunReport.load(project / "out.json")
    assert report.agent == "session" and report.agent_version == "session-v1"
    assert report.concurrency == 1
    assert (project / "out.md").exists()
    assert not (project / ".aeg" / "traces.db").exists()  # --store '' disables it


def test_eval_run_with_a_judge_and_cache(project, monkeypatch):
    data = dict(DATASET)
    data["cases"] = [
        {**DATASET["cases"][0], "expected": {"rubric": "Gives the order status."}}
    ]
    (project / "judged.yaml").write_text(yaml.safe_dump(data))
    provider = FakeProvider(lambda s, p, j: {"reasoning": "States it.", "score": 5})
    models = []

    def fake_provider(model):
        models.append(model)
        return provider

    monkeypatch.setattr(eval_cli, "get_provider", fake_provider)
    args = [
        "eval",
        "run",
        "-d",
        "judged.yaml",
        "-a",
        "cli_support_agent:support",
        "--agent-version",
        "v1",
        "--judge-model",
        "claude-code:claude-opus-5-5",
        "--cache",
        "--store",
        "",
    ]
    assert invoke(*args).exit_code == 0
    assert invoke(*args).exit_code == 0
    report = RunReport.load(project / "runs" / "report.json")
    (judge,) = [s for s in report.cases[0].scores if s.name == "judge"]
    assert judge.passed and judge.detail == "5/5: States it."
    assert report.cases[0].run.cached  # second run reused the first
    assert len(provider.calls) == 1  # and the verdict
    assert models == ["claude-code:claude-opus-5-5"] * 2


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["-d", "missing.yaml", "-a", "cli_support_agent:support"],
            "can't read dataset",
        ),
        (["-d", "support.yaml", "-a", "cli_support_agent:nope"], "can't load agent"),
        (["-d", "support.yaml", "-a", "no_such_module_xyz:agent"], "can't load agent"),
        (["-d", "v99.yaml", "-a", "cli_support_agent:support"], "schema_version"),
        (
            [
                "-d",
                "support.yaml",
                "-a",
                "cli_support_agent:support",
                "--judge-model",
                "x",
            ],
            "judge model",
        ),
    ],
)
def test_eval_run_usage_errors(project, args, message):
    (project / "v99.yaml").write_text(yaml.safe_dump({**DATASET, "schema_version": 99}))
    result = CliRunner().invoke(app, ["eval", "run", *args], env=WIDE)
    assert result.exit_code == 2
    assert message in result.output


def test_eval_compare(project, monkeypatch):
    for version in ("v1", "v2"):
        result = invoke(
            "eval",
            "run",
            "-d",
            "support.yaml",
            "-a",
            "cli_support_agent:support",
            "--agent-version",
            version,
            "--no-judge",
            "--store",
            "",
            "-o",
            f"{version}.json",
        )
        assert result.exit_code == 0, result.output

    def judge(system, prompt, schema):
        return {"reasoning": "same answer", "winner": "tie"}

    monkeypatch.setattr(eval_cli, "get_provider", lambda model: FakeProvider(judge))
    result = invoke(
        "eval",
        "compare",
        "v1.json",
        "v2.json",
        "--dataset",
        "support.yaml",
        "--rubric",
        "Which is clearer?",
        "--markdown",
        "ab.md",
        "--out",
        "ab.json",
    )
    assert result.exit_code == 0, result.output
    assert "B support@v2 vs A support@v1 on support" in result.output
    assert "ties 2" in result.output and "B win rate 50.0%" in result.output
    assert "| B wins / A wins / ties | 0 / 0 / 2 |" in (project / "ab.md").read_text()
    assert json.loads((project / "ab.json").read_text())["ties"] == 2

    missing = invoke("eval", "compare", "v1.json", "nope.json", "-d", "support.yaml")
    assert missing.exit_code == 2 and "can't read report" in missing.output
