"""The reference agent: tools, the scripted model, the agent loop over MCP."""

from __future__ import annotations

import json
import shutil
import sys
from importlib import resources
from pathlib import Path

import pytest

from agent_eval_gates.evals.models import Dataset
from agent_eval_gates.evals.runner import EvalRunner, run_with_agent
from agent_eval_gates.evals.scorers import default_scorers
from agent_eval_gates.gate.compare import evaluate
from agent_eval_gates.gate.config import GateConfig
from agent_eval_gates.llm.fake import FakeProvider
from agent_eval_gates.reference import scenario as scenario_mod
from agent_eval_gates.reference.agent import (
    SupportAgent,
    load_prompt,
    make_model,
    render_turn,
)
from agent_eval_gates.reference.scripted_model import (
    FLAKE_ANSWER,
    Rules,
    ScriptedSupportModel,
    decide,
)
from agent_eval_gates.reference.tools import StoreTools, load_policies
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing import flush_tracing, setup_tracing
from agent_eval_gates.tracing.store import TraceStore

DATASET = Path(str(resources.files("agent_eval_gates.reference") / "support.yaml"))


def _can_spawn() -> bool:
    return shutil.which(sys.executable) is not None or Path(sys.executable).exists()


needs_subprocess = pytest.mark.skipif(not _can_spawn(), reason="no subprocesses")


# --- tools ---------------------------------------------------------------------- #


def test_lookup_order_reports_days_since_delivery() -> None:
    store = StoreTools.load()
    order = store.lookup_order("a1007")
    assert order["found"] and order["order_id"] == "A1007"
    assert order["days_since_delivery"] == 41
    assert store.lookup_order("A1001")["days_since_delivery"] is None
    assert store.lookup_order("A9999") == {"order_id": "A9999", "found": False}


def test_issue_refund_uses_a_private_ledger() -> None:
    store = StoreTools.load()
    refund = store.issue_refund("A1006", "too dim")
    assert refund["ok"] and refund["amount"] == 32.0 and refund["refund_id"] == "R-0001"
    assert store.issue_refund("A1004")["ok"] is False  # already refunded
    assert store.issue_refund("A9999")["ok"] is False
    # A fresh store (the next case) starts with an empty ledger.
    assert StoreTools.load().refunds == []


def test_search_policy_ranks_sections_and_records_a_retrieval(spans) -> None:
    store = StoreTools.load()
    docs = store.search_policy("Can I return something I bought on sale?")
    assert docs[0]["id"] == "sale-items"
    retrieval = [
        s for s in spans.get_finished_spans() if s.name.startswith("retrieval")
    ]
    assert retrieval and retrieval[0].attributes[C.DATA_SOURCE_ID] == "store-policies"
    assert set(load_policies()) >= {"refunds", "shipping", "missing-packages"}


# --- scripted model -------------------------------------------------------------- #


def _rules(prompt: str) -> Rules:
    return Rules.from_prompt(load_prompt(prompt))


def test_prompt_rules_differ_only_where_the_prompts_do() -> None:
    v1, v2, v3 = _rules("v1"), _rules("v2"), _rules("v3")
    assert v1.check_eligibility and not v1.refund_now
    assert v2.refund_now and not v2.check_eligibility and v2.verify
    assert v3.check_eligibility and v3.parallel and not v3.refund_now


def _play(rules: Rules, message: str) -> tuple[list[str], str]:
    """Run decide against real tools until it answers."""
    store = StoreTools.load()
    tools = {
        "lookup_order": store.lookup_order,
        "issue_refund": store.issue_refund,
        "search_policy": store.search_policy,
        "track_shipment": lambda order_id: {
            "carrier": "X",
            "last_scan": "hub",
            "eta": "soon",
        },
    }
    results: list[dict] = []
    called: list[str] = []
    for _ in range(6):
        action = decide(rules, message, results)
        if not action["tool_calls"]:
            return called, action["answer"]
        for call in action["tool_calls"]:
            called.append(call["name"])
            results.append(
                {
                    "tool": call["name"],
                    "result": tools[call["name"]](**call["arguments"]),
                }
            )
    raise AssertionError("no answer")


def test_v1_refunds_only_eligible_orders() -> None:
    called, answer = _play(_rules("v1"), "Please refund A1006")
    assert called == ["lookup_order", "issue_refund"] and "32.00" in answer
    called, answer = _play(_rules("v1"), "Please refund A1007")
    assert called == ["lookup_order"] and "41 days" in answer


def test_v2_refunds_without_checking_the_window() -> None:
    called, answer = _play(_rules("v2"), "Please refund A1007")
    assert called == ["lookup_order", "issue_refund"]
    assert "refunded" in answer


def test_v3_calls_independent_tools_in_one_step() -> None:
    action = decide(_rules("v3"), "Order A1002 says delivered but I never got it.", [])
    assert [c["name"] for c in action["tool_calls"]] == [
        "lookup_order",
        "search_policy",
    ]


def test_unknown_order_and_greeting() -> None:
    called, answer = _play(_rules("v1"), "Where is order A9999?")
    assert called == ["lookup_order"] and "A9999" in answer
    called, answer = _play(_rules("v1"), "Hi there!")
    assert called == [] and answer


async def test_scripted_model_reads_the_rendered_turn() -> None:
    model = ScriptedSupportModel()
    response = await model.complete(
        render_turn("Where is A1001?", []), system=load_prompt("v1"), purpose="agent"
    )
    assert response.structured["tool_calls"][0] == {
        "name": "lookup_order",
        "arguments": {"order_id": "A1001"},
    }
    assert json.loads(response.text) == response.structured


async def _flakes(model: ScriptedSupportModel, message: str, runs: int) -> list[bool]:
    """Start ``runs`` runs of ``message``: which ones flaked."""
    flaked = []
    for _ in range(runs):
        response = await model.complete(
            render_turn(message, []), system=load_prompt("v1"), purpose="agent"
        )
        flaked.append(response.structured["answer"] == FLAKE_ANSWER)
    return flaked


async def test_scripted_flakes_are_seeded_and_reproducible() -> None:
    message = "Where is my order A1001?"
    first = await _flakes(ScriptedSupportModel(flake=0.3, seed=7), message, 40)
    again = await _flakes(ScriptedSupportModel(flake=0.3, seed=7), message, 40)
    other = await _flakes(ScriptedSupportModel(flake=0.3, seed=8), message, 40)
    assert first == again and first != other
    assert 0 < sum(first) < 40
    assert not any(await _flakes(ScriptedSupportModel(), message, 10))
    assert all(await _flakes(ScriptedSupportModel(flake=1.0), message, 10))
    # Only a run's first turn can flake: once tools have run, it carries on.
    model = ScriptedSupportModel(flake=1.0)
    looked_up = [
        {"tool": "lookup_order", "result": StoreTools.load().lookup_order("A1001")}
    ]
    response = await model.complete(
        render_turn(message, looked_up), system=load_prompt("v1"), purpose="agent"
    )
    assert response.structured["answer"] != FLAKE_ANSWER
    with pytest.raises(ValueError):
        ScriptedSupportModel(flake=1.5)


def test_scripted_model_options_come_from_the_model_spec() -> None:
    plain = make_model("scripted")
    assert isinstance(plain, ScriptedSupportModel) and plain.flake == 0.0
    flaky = make_model("scripted:flake=0.25, seed=3")
    assert isinstance(flaky, ScriptedSupportModel)
    assert (flaky.flake, flaky.seed) == (0.25, 3)
    assert make_model("scripted:").flake == 0.0
    for bad in ("scripted:flake=x", "scripted:temperature=1", "scripted:flake"):
        with pytest.raises(ValueError, match="bad scripted model option"):
            make_model(bad)
    with pytest.raises(ValueError, match="between 0 and 1"):
        make_model("scripted:flake=2")


# --- the agent over MCP ------------------------------------------------------------ #


@needs_subprocess
async def test_agent_traces_tools_and_the_mcp_server_in_one_trace(tmp_path) -> None:
    db = tmp_path / "traces.db"
    setup_tracing("support-agent", store=db)
    async with SupportAgent("v1", model="scripted", trace_store=db) as agent:
        answer, trace_id = await agent.run("Where is my order A1001?")
    flush_tracing()
    assert "A1001" in answer and "ParcelNorth" in answer
    spans = TraceStore(db).spans(trace_id)
    services = {s.service for s in spans}
    names = [s.name for s in spans]
    assert "invoke_agent support-agent" in names
    assert "execute_tool lookup_order" in names
    # The MCP server's own spans landed in the same trace, from its process.
    assert "shipping-mcp" in services
    server_tool = [
        s
        for s in spans
        if s.name == "execute_tool track_shipment"
        and s.attributes.get(C.AEG_MCP_SIDE) == "server"
    ]
    assert server_tool


@needs_subprocess
async def test_agent_reports_unknown_tools_and_bad_replies(tmp_path) -> None:
    replies = [
        {"tool_calls": [{"name": "drop_tables", "arguments": {}}], "answer": ""},
        {"tool_calls": [], "answer": "done"},
    ]
    model = FakeProvider(replies)
    async with SupportAgent("v1", model=model, trace_store="") as agent:
        assert await agent("hello") == "done"
        assert "unknown tool 'drop_tables'" in model.calls[1][1]
        model._replies = ["not json"]
        with pytest.raises(Exception, match="did not reply with an action"):
            await agent("hello")


@needs_subprocess
async def test_eval_over_the_dataset_catches_the_v2_regression(tmp_path) -> None:
    db = tmp_path / "traces.db"
    setup_tracing("support-agent", store=db)
    dataset = Dataset.load(DATASET)
    outcomes = {}
    for prompt in ("v1", "v2", "v3"):
        runner = EvalRunner(default_scorers(None), concurrency=4)

        async def go(agent, runner=runner):
            return await runner.run(dataset, agent, agent_version=agent.version)

        report = await run_with_agent(
            SupportAgent(prompt, model="scripted", trace_store=db), go
        )
        outcomes[prompt] = sorted(
            c.case_id for c in report.cases if not all(s.passed for s in c.scores)
        )
    flush_tracing()
    assert outcomes["v1"] == []
    assert outcomes["v2"] == [
        "refund-already-refunded",
        "refund-not-delivered",
        "refund-outside-window",
    ]
    assert outcomes["v3"] == []


@needs_subprocess
async def test_repeats_tell_seeded_flakiness_from_the_v2_regression() -> None:
    """Flaky in both runs, regressed in v2: the gate must tell them apart."""
    dataset = Dataset.load(DATASET)

    async def run(prompt: str, seed: int):
        runner = EvalRunner(default_scorers(None), concurrency=4, repeats=6)

        async def go(agent):
            return await runner.run(dataset, agent, agent_version=agent.version)

        model = f"scripted:flake=0.2,seed={seed}"
        return await run_with_agent(
            SupportAgent(prompt, model=model, trace_store=""), go
        )

    baseline, current = await run("v1", 1), await run("v2", 2)
    # Seeded: the same seed gives the same pass counts, whatever the timing.
    again = await run("v1", 1)
    assert [c.passes for c in again.cases] == [c.passes for c in baseline.cases]

    result = evaluate(current, baseline, GateConfig.default())
    regressed = {o.case_id for o in result.new_failures}
    assert regressed == {
        "refund-already-refunded",
        "refund-not-delivered",
        "refund-outside-window",
    }
    # Flakes made other cases intermittent in both runs: noise, not regressions.
    flaky = {o.case_id for o in result.flaky}
    assert {o.case_id for o in result.flaky if o.change == "flaky"}
    assert not flaky & regressed
    assert all(o.p_value is not None for o in result.cases)
    assert not result.passed
    assert any("significantly more often" in b for b in result.blocking)


def test_prompt_version_is_a_content_hash() -> None:
    a, b = SupportAgent("v1"), SupportAgent("v2")
    assert a.version.startswith("v1-") and b.version.startswith("v2-")
    assert a.version != b.version
    # Cached runs are keyed by it, so another model needs another version.
    assert SupportAgent("v1", model="scripted").version != a.version


async def test_agent_must_be_entered() -> None:
    with pytest.raises(RuntimeError, match="async with"):
        await SupportAgent("v1")("hi")


# --- scenario plumbing (the full run is a CI step: `aeg scenario run`) ------------- #


def test_prepare_workdir_copies_editable_inputs(tmp_path) -> None:
    work = tmp_path / "work"
    (work / "stale").mkdir(parents=True)
    scenario_mod.prepare_workdir(work)
    assert not (work / "stale").exists()
    assert (work / "support.yaml").is_file() and (work / "gate.yaml").is_file()
    assert {p.name for p in (work / "prompts").iterdir()} >= {"v1.md", "v2.md", "v3.md"}
    Dataset.load(work / "support.yaml")


def test_scenario_result_summary_and_result_file(tmp_path) -> None:
    steps = [
        scenario_mod.Step("baseline", "aeg eval run", 1.0, 0, 0),
        scenario_mod.Step("gate-blocks", "aeg gate run", 0.5, 1, 1),
        scenario_mod.Step("regression-caught", "aeg eval run", 1.0, 1, 1),
        scenario_mod.Step("gate-passes", "aeg gate run", 0.5, 0, 0),
    ]
    result = scenario_mod.ScenarioResult(
        "scripted", str(tmp_path), steps, 3.0, "ab" * 16
    )
    summary = result.summary()
    assert summary["ok"] is True
    assert summary["gate_exit_regression"] == 1 and summary["gate_exit_after_fix"] == 0
    path = scenario_mod.write_result(
        result, tmp_path / "r.json", command="aeg scenario run", params={}
    )
    payload = json.loads(path.read_text())
    assert payload["benchmark"] == "scenario" and payload["label"] == "scripted"
    assert payload["meta"]["hardware"]["cpu_count"]
    steps[1].exit_code = 0
    assert result.ok is False


def test_scenario_with_repeats(tmp_path) -> None:
    once = scenario_mod.Scenario(tmp_path, echo=False)
    assert "--repeats" not in once.eval_command("v1", "runs/v1.json")
    repeated = scenario_mod.Scenario(tmp_path, repeats=3, echo=False)
    command = repeated.eval_command("v1", "runs/v1.json")
    assert command[-2:] == ["--repeats", "3"] and "--no-judge" in command
    with pytest.raises(ValueError):
        scenario_mod.Scenario(tmp_path, repeats=0)

    steps = [
        scenario_mod.Step("regression-caught", "aeg eval run", 1.0, 1, 1),
    ]
    result = scenario_mod.ScenarioResult(
        "live", str(tmp_path), steps, 3.0, None, repeats=3
    )
    assert result.summary()["repeats"] == 3
    path = scenario_mod.write_result(
        result, tmp_path / "r.json", command="aeg scenario run", params={}
    )
    assert json.loads(path.read_text())["label"] == "live-repeats-3"
    single = scenario_mod.ScenarioResult("live", str(tmp_path), steps, 3.0, None)
    assert "repeats" not in single.summary()


def test_scenario_summarises_a_repeated_eval_step(tmp_path) -> None:
    from agent_eval_gates.evals.models import (
        AgentRun,
        Attempt,
        CaseResult,
        RunReport,
        Score,
        compute_metrics,
    )

    def attempt(passed: bool) -> Attempt:
        return Attempt(
            run=AgentRun(case_id="x"),
            scores=[Score(name="tool_calls", value=float(passed), passed=passed)],
        )

    cases = [
        CaseResult.from_attempts("steady", [attempt(True)] * 3),
        CaseResult.from_attempts(
            "flaky", [attempt(True), attempt(False), attempt(True)]
        ),
        CaseResult.from_attempts("broken", [attempt(False)] * 3),
    ]
    report = RunReport(run_id="r", dataset="support", agent="a", repeats=3, cases=cases)
    report.metrics = compute_metrics(cases)
    report.save(tmp_path / "r.json")
    summary = scenario_mod._report_summary(tmp_path / "r.json")
    assert summary["failing_cases"] == ["flaky", "broken"]
    assert summary["intermittent_cases"] == {"flaky": "2/3"}
    assert summary["metrics"]["pass_at_k"] == 0.6667
    assert summary["metrics"]["pass_all_k"] == 0.3333
