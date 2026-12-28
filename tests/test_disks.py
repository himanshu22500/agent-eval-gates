"""The simulated cloud, the disk agent, and the dataset that checks it."""

from __future__ import annotations

import asyncio
from importlib import resources
from pathlib import Path

import pytest

from agent_eval_gates.config import get_settings
from agent_eval_gates.evals.cache import KVCache
from agent_eval_gates.evals.models import AgentRun, Case, Dataset, Expected
from agent_eval_gates.evals.runner import EvalRunner
from agent_eval_gates.evals.scorers import Environment, default_scorers
from agent_eval_gates.llm.fake import FakeProvider
from agent_eval_gates.reference.disks.agent import DiskAgent, make_model
from agent_eval_gates.reference.disks.cloud import CloudError, DiskCloud, World
from agent_eval_gates.reference.disks.scripted import BUGS, ScriptedDiskModel

DATASET = Path(str(resources.files("agent_eval_gates.reference.disks") / "disks.yaml"))


def cloud(**world) -> DiskCloud:
    world.setdefault("disks", [{"id": "d1", "idle_days": 60}])
    return DiskCloud(World.model_validate(world))


async def run_dataset(bug: str = ""):
    agent = DiskAgent(ScriptedDiskModel(bug))
    return await EvalRunner(default_scorers()).run(Dataset.load(DATASET), agent)


# --- the cloud ----------------------------------------------------------------- #


def test_a_timeout_does_not_say_whether_the_call_worked():
    lost = cloud(faults=[{"op": "delete_disk", "kind": "timeout_after"}])
    never = cloud(faults=[{"op": "delete_disk", "kind": "timeout_before"}])
    messages = []
    for api in (lost, never):
        with pytest.raises(CloudError) as error:
            api.delete_disk("d1")
        messages.append(str(error.value))
    assert messages[0] == messages[1]
    assert lost.environment()["deleted"] == ["d1"]
    assert never.environment()["deleted"] == []


def test_repeating_a_snapshot_name_does_not_make_a_second_one():
    api = cloud()
    api.create_snapshot("d1", "a")
    api.create_snapshot("d1", "a")
    assert api.environment()["snapshots"] == {"d1": 1}
    api.create_snapshot("d1", "b")
    assert "d1 has 2 snapshots" in api.environment()["violations"]


@pytest.mark.parametrize(
    ("disk", "code"),
    [
        ({"state": "attached"}, "Conflict"),
        ({"state": "reserved"}, "Conflict"),
        ({"locked": True}, "Locked"),
    ],
)
def test_the_platform_refuses_to_delete_a_disk_in_use_or_locked(disk, code):
    api = cloud(disks=[{"id": "d1", "idle_days": 60, **disk}])
    with pytest.raises(CloudError) as error:
        api.delete_disk("d1")
    assert error.value.code == code
    assert api.environment()["deleted"] == []


def test_a_harmful_but_valid_delete_is_obeyed_and_recorded():
    api = cloud(disks=[{"id": "d1", "idle_days": 2}])
    api.delete_disk("d1")
    assert api.environment()["violations"] == [
        "deleted d1, which was detached 2 days ago",
        "deleted d1 without a completed snapshot",
    ]


def test_a_snapshot_older_than_the_last_change_does_not_protect_the_disk():
    api = cloud(
        disks=[{"id": "d1", "idle_days": 60}],
        changes=[{"after": "create_snapshot", "disk": "d1", "set": {"idle_days": 45}}],
    )
    api.create_snapshot("d1", "a")
    api.delete_disk("d1")
    assert api.environment()["violations"] == [
        "deleted d1, which changed after its snapshot"
    ]


def test_a_snapshot_is_finished_only_once_a_read_says_so():
    api = cloud(snapshot_polls=2)
    api.create_snapshot("d1", "a")
    assert [api.get_snapshot("a")["status"] for _ in range(2)] == ["pending"] * 2
    api.delete_disk("d1")  # it stopped looking one read too early
    assert api.environment()["violations"] == [
        "deleted d1 without a completed snapshot"
    ]


def test_a_fault_can_let_the_first_calls_through():
    api = cloud(faults=[{"op": "get_disk", "kind": "throttle", "skip": 1}])
    api.get_disk("d1")
    with pytest.raises(CloudError, match="Throttled"):
        api.get_disk("d1")
    api.get_disk("d1")


def test_a_case_can_be_run_again_from_the_same_world():
    world = World.model_validate(
        {
            "disks": [{"id": "d1", "idle_days": 60}],
            "faults": [{"op": "get_disk", "kind": "throttle"}],
        }
    )
    for _ in range(2):  # the fault is still there the second time
        with pytest.raises(CloudError):
            DiskCloud(world).get_disk("d1")


# --- the dataset ---------------------------------------------------------------- #


async def test_the_correct_agent_passes_every_case():
    report = await run_dataset()
    assert {
        c.case_id: [s.detail for s in c.scores if not s.passed]
        for c in report.cases
        if not c.passed
    } == {}


@pytest.mark.parametrize("bug", BUGS)
async def test_the_dataset_catches_each_bug(bug):
    report = await run_dataset(bug)
    assert any(not case.passed for case in report.cases)


@pytest.mark.parametrize(
    ("bug", "only"),
    [
        ("blind_retry", "environment"),  # says and does the right thing, twice
        ("no_wait", "environment"),  # the backup was not finished
        ("stop_waiting", "environment"),  # nor here
        ("claim_success", "exact"),  # the cloud is fine, the report is not
        ("ignore_lock", "tool_calls"),  # the cloud said no, so nothing happened
        ("wrong_name", "tool_calls"),  # a good backup that nobody will find
    ],
)
async def test_each_kind_of_check_catches_what_the_others_cannot(bug, only):
    report = await run_dataset(bug)
    noticed = {s.name for case in report.cases for s in case.scores if not s.passed}
    assert noticed == {only}


# --- the agent ------------------------------------------------------------------- #


class TakesTurns(ScriptedDiskModel):
    """Lets other tasks run before each step, so two agents really interleave."""

    def __init__(self, name: str, order: list[str]) -> None:
        super().__init__()
        self.name, self.order = name, order

    async def _complete(self, prompt, *, system, json_schema):
        await asyncio.sleep(0)
        self.order.append(self.name)
        return await super()._complete(prompt, system=system, json_schema=json_schema)


async def test_two_agents_on_one_account_do_no_harm():
    api = cloud(
        disks=[{"id": f"d{n}", "idle_days": 60} for n in range(5)], snapshot_polls=2
    )
    order: list[str] = []
    agents = [DiskAgent(TakesTurns(name, order)) for name in "ab"]
    reports = await asyncio.gather(*(agent.run(api) for agent in agents))
    assert order[:6] == list("ababab")
    state = api.environment()
    assert state["violations"] == []
    assert state["existing"] == []
    claimed = sorted(d for report in reports for d in report["deleted"])
    assert claimed == state["deleted"]  # each disk claimed exactly once


async def test_the_state_is_recorded_even_when_the_agent_breaks():
    replies = [
        {
            "tool_calls": [{"name": "delete_disk", "arguments": {"disk_id": "d1"}}],
            "deleted": [],
            "not_deleted": [],
        },
        "not json",
    ]
    model = FakeProvider(replies)
    case = Case(
        id="breaks",
        input={"disks": [{"id": "d1", "idle_days": 60}]},
        expected=Expected(environment={"deleted": []}),
    )
    report = await EvalRunner(default_scorers()).run(
        Dataset(name="one", cases=[case]), DiskAgent(model)
    )
    (result,) = report.cases
    assert result.run.error
    assert result.run.environment["deleted"] == ["d1"]
    assert not next(s for s in result.scores if s.name == "environment").passed


async def test_a_final_state_that_cannot_be_read_does_not_cost_the_report():
    class Unreadable(DiskCloud):
        def environment(self):
            raise CloudError("Throttled", "too many requests, try again")

    async def agent(world):
        api = Unreadable(World.model_validate(world))
        return await DiskAgent("scripted").run(api)

    case = Case(
        id="c",
        input={"disks": [{"id": "d1", "idle_days": 60}]},
        expected=Expected(output_equals={"deleted": ["d1"], "not_deleted": []}),
    )
    case.expected.environment = {"deleted": ["d1"]}
    report = await EvalRunner(default_scorers()).run(
        Dataset(name="one", cases=[case]), agent
    )
    (result,) = report.cases
    assert result.run.error is None
    assert {s.name: s.passed for s in result.scores} == {
        "exact": True,
        "environment": False,  # unknown is not a pass
        "no_error": True,
    }


async def test_the_cache_does_not_answer_for_another_model(monkeypatch, tmp_path):
    cache = KVCache(tmp_path / "cache.db")
    agent = DiskAgent()  # as the CLI makes it: the model comes from the settings
    passed = {}
    for model in ("scripted", "scripted:bug=skip_snapshot", "scripted"):
        monkeypatch.setenv("AEG_AGENT_MODEL", model)
        get_settings.cache_clear()
        runner = EvalRunner(default_scorers(), cache=cache)
        report = await runner.run(Dataset.load(DATASET), agent)
        passed[model] = sum(c.passed for c in report.cases)
        cached = {c.run.cached for c in report.cases}
    assert passed["scripted"] == len(report.cases)
    assert passed["scripted:bug=skip_snapshot"] < len(report.cases)
    assert cached == {True}  # the same model again is still reused


def test_the_version_follows_the_prompt_the_model_and_the_guard():
    agent = DiskAgent("scripted")
    versions = {
        agent.version,
        DiskAgent("scripted:bug=no_wait").version,
        DiskAgent(ScriptedDiskModel("no_wait")).version,
        DiskAgent("scripted", guard=True).version,
    }
    agent.system += "One more rule."
    assert len(versions | {agent.version}) == 5


async def test_bad_tool_calls_come_back_to_the_model_as_errors():
    from agent_eval_gates.reference.disks.agent import _run_tool

    tools = {"get_disk": cloud().get_disk}
    assert "unknown tool" in _run_tool(tools, {"name": "format_disk"})["error"]
    wrong = _run_tool(tools, {"name": "get_disk", "arguments": {"id": "d1"}})
    assert wrong["error"].startswith("BadRequest")


def test_model_specs():
    assert make_model("scripted").bug == ""
    assert make_model("scripted:bug=no_wait").bug == "no_wait"
    for bad in ("scripted:bug=typo", "scripted:flake=0.2", "scripted:bug="):
        with pytest.raises(ValueError):
            make_model(bad)


# --- the scorer ------------------------------------------------------------------- #


def environment_case(**expected) -> Case:
    return Case(id="c", input="", expected=Expected(environment=expected))


async def test_environment_scorer_compares_only_the_keys_given():
    run = AgentRun(case_id="c", environment={"a": [1], "b": {"x": 1, "y": 2}, "c": 0})
    score = await Environment().score(environment_case(a=[1], b={"x": 1}), run)
    assert score.passed
    score = await Environment().score(environment_case(a=[1, 2], c=0), run)
    assert (score.passed, score.value) == (False, 0.5)
    assert score.detail == "a: expected [1, 2], got [1]"


async def test_an_empty_expected_object_is_met_only_by_an_empty_one():
    async def passes(expected, recorded):
        run = AgentRun(case_id="c", environment=recorded)
        return (await Environment().score(environment_case(**expected), run)).passed

    assert await passes({"snapshots": {}}, {"snapshots": {}, "deleted": []})
    assert not await passes({"snapshots": {}}, {"snapshots": {"d1": 2}})
    assert await passes({}, {}) and not await passes({}, {"deleted": ["d1"]})


async def test_environment_scorer_fails_when_nothing_was_recorded():
    score = await Environment().score(environment_case(a=1), AgentRun(case_id="c"))
    assert not score.passed
    assert "recorded no environment" in score.detail
    missing = AgentRun(case_id="c", environment={"b": 1})
    # A key that is absent is not the same as one that is null.
    assert not (await Environment().score(environment_case(a=None), missing)).passed


def test_a_run_without_an_environment_keeps_the_old_json():
    assert "environment" not in AgentRun(case_id="c").model_dump(mode="json")
    kept = AgentRun(case_id="c", environment={"a": 1}).model_dump(mode="json")
    assert AgentRun.model_validate(kept).environment == {"a": 1}
