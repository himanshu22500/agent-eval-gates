"""The eval runner: tool calls from traces, concurrency, sync agents, errors,
timeouts, the run cache, evaluation events, loading agents, the report."""

from __future__ import annotations

import asyncio
import itertools
import re
import threading
import time

import pytest

from agent_eval_gates.evals.cache import KVCache
from agent_eval_gates.evals.models import Case, Dataset, Expected
from agent_eval_gates.evals.report import to_markdown
from agent_eval_gates.evals.runner import (
    RUN_NAMESPACE,
    EvalRunner,
    agent_version_of,
    load_agent,
    run_with_agent,
)
from agent_eval_gates.evals.scorers import NoError, ToolCalls, default_scorers
from agent_eval_gates.llm import FakeProvider
from agent_eval_gates.tracing import agent, tool
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.sdk import get_tracer


@tool()
def lookup_order(order_id: str) -> dict:
    """Look up an order."""
    return {"order_id": order_id, "status": "shipped"}


@tool()
def issue_refund(order_id: str) -> str:
    return "refunded"


def dataset(*cases: Case, name: str = "support") -> Dataset:
    return Dataset(name=name, cases=list(cases))


def lookup_case(case_id: str = "c1", order_id: str = "A1") -> Case:
    return Case(
        id=case_id,
        input={"order_id": order_id},
        expected=Expected(
            tools=[{"name": "lookup_order", "arguments": {"order_id": order_id}}],
            forbidden_tools=["issue_refund"],
            output_contains=["shipped"],
        ),
    )


async def test_tool_calls_and_llm_calls_come_from_the_trace(spans):
    model = FakeProvider(lambda system, prompt, schema: "It shipped.")

    @agent("support")
    async def support(question: dict) -> str:
        lookup_order(question["order_id"])
        reply = await model.complete("status?", purpose="agent")
        return reply.text

    judge = FakeProvider([{"reasoning": "Correct.", "score": 5}])
    c = lookup_case()
    c.expected.rubric = "Says the order shipped."
    report = await EvalRunner(default_scorers(judge)).run(
        dataset(c), support, agent_name="support", agent_version="v1"
    )
    (result,) = report.cases
    run = result.run
    assert result.passed, result.failed_scores
    assert run.output == "It shipped."
    assert [t.name for t in run.tool_calls] == ["lookup_order"]
    assert run.tool_calls[0].arguments == {"order_id": "A1"}
    assert run.tool_calls[0].result == {"order_id": "A1", "status": "shipped"}
    # The judge's call is in the case's trace but isn't the agent's work.
    assert run.llm_calls == 1 and run.input_tokens == 10 and run.output_tokens == 5
    assert re.fullmatch(r"[0-9a-f]{32}", run.trace_id)
    assert {s.name for s in result.scores} == {
        "no_error",
        "contains",
        "tool_calls",
        "judge",
    }
    in_trace = [
        s
        for s in spans.get_finished_spans()
        if f"{s.context.trace_id:032x}" == run.trace_id
    ]
    purposes = sorted(
        s.attributes.get(C.AEG_LLM_PURPOSE)
        for s in in_trace
        if s.attributes.get(C.OPERATION) == "chat"
    )
    assert purposes == ["agent", "judge"]
    assert report.agent == "support" and report.agent_version == "v1"
    assert report.metrics["pass_rate"] == 1.0
    assert report.metrics["judge.mean"] == 1.0


async def test_forbidden_tool_fails_the_case():
    @agent("refunder")
    def refunder(question: dict) -> str:
        lookup_order(question["order_id"])
        issue_refund(question["order_id"])
        return "shipped, and refunded anyway"

    report = await EvalRunner([ToolCalls()]).run(dataset(lookup_case()), refunder)
    (score,) = report.cases[0].scores
    assert not score.passed and score.detail == "forbidden called: issue_refund"


async def test_evaluation_events_on_the_root_span(spans):
    async def echo(value):
        return value

    c = Case(id="c1", input="hello", expected=Expected(output_contains=["bye"]))
    report = await EvalRunner(default_scorers()).run(dataset(c), echo, run_id="run-1")
    (root,) = [s for s in spans.get_finished_spans() if s.name == "eval case c1"]
    assert root.attributes[C.AEG_EVAL_RUN_ID] == "run-1"
    assert root.attributes[C.AEG_EVAL_CASE_ID] == "c1"
    assert root.attributes[C.AEG_EVAL_DATASET] == "support"
    assert root.attributes[C.AEG_EVAL_PASSED] is False
    assert root.attributes[C.AEG_INPUT] == '"hello"'
    events = {e.attributes[C.EVALUATION_NAME]: e for e in root.events}
    assert all(e.name == C.EVALUATION_RESULT_EVENT for e in root.events)
    assert set(events) == {"no_error", "contains"}
    contains = events["contains"].attributes
    assert contains[C.EVALUATION_SCORE_VALUE] == 0.0
    assert contains[C.EVALUATION_SCORE_LABEL] == "fail"
    assert contains[C.EVALUATION_EXPLANATION] == "missing: 'bye'"
    assert events["no_error"].attributes[C.EVALUATION_SCORE_LABEL] == "pass"
    assert f"{root.context.trace_id:032x}" == report.cases[0].run.trace_id


async def test_concurrency_overlaps_and_is_bounded():
    in_flight = 0
    peak = 0

    async def slow(value: int) -> int:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        # Later cases finish first, so results must be put back in order.
        await asyncio.sleep(0.002 * (10 - value))
        in_flight -= 1
        return value

    cases = [
        Case(id=f"c{i}", input=i, expected=Expected(output_equals=i)) for i in range(10)
    ]
    report = await EvalRunner(default_scorers(), concurrency=3).run(
        dataset(*cases), slow
    )
    assert peak == 3
    assert [c.case_id for c in report.cases] == [f"c{i}" for i in range(10)]
    assert [c.run.output for c in report.cases] == list(range(10))
    assert report.concurrency == 3 and report.metrics["pass_rate"] == 1.0

    peak = 0
    await EvalRunner([], concurrency=1).run(dataset(*cases), slow)
    assert peak == 1


async def test_sync_agents_run_on_threads_with_the_trace_context():
    threads = set()
    lock = threading.Lock()
    in_flight = 0
    peak = 0

    @agent("sync-support")
    def support(question: dict) -> str:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
            threads.add(threading.get_ident())
        time.sleep(0.01)
        lookup_order(question["order_id"])
        with lock:
            in_flight -= 1
        return "shipped"

    cases = [lookup_case(f"c{i}", f"A{i}") for i in range(6)]
    report = await EvalRunner(default_scorers(), concurrency=3).run(
        dataset(*cases), support
    )
    assert report.metrics["pass_rate"] == 1.0
    assert [c.run.tool_calls[0].arguments for c in report.cases] == [
        {"order_id": f"A{i}"} for i in range(6)
    ]
    assert threading.get_ident() not in threads
    assert 1 < peak <= 3


async def test_errors_and_timeouts_become_results():
    async def flaky(value: str) -> str:
        if value == "boom":
            raise ValueError("bad input")
        if value == "slow":
            await asyncio.sleep(5)
        return value

    cases = [Case(id=v, input=v) for v in ("ok", "boom", "slow")]
    report = await EvalRunner([NoError()], timeout_s=0.05).run(dataset(*cases), flaky)
    by_id = {c.case_id: c for c in report.cases}
    assert by_id["ok"].passed
    assert by_id["boom"].run.error == "ValueError: bad input"
    assert by_id["slow"].run.error == "TimeoutError: no result within 0.05s"
    assert not by_id["boom"].passed and not by_id["slow"].passed
    assert report.metrics["error_rate"] == pytest.approx(2 / 3)
    assert report.metrics["no_error.pass_rate"] == pytest.approx(1 / 3)


async def test_sync_agent_timeout():
    def stuck(value):
        time.sleep(0.3)
        return value

    report = await EvalRunner([NoError()], timeout_s=0.02).run(
        dataset(Case(id="c1", input=1)), stuck
    )
    assert report.cases[0].run.error.startswith("TimeoutError")


async def test_a_broken_scorer_is_one_failed_score():
    class Broken(NoError):
        name = "broken"

        async def score(self, case, run):
            raise RuntimeError("bug")

    report = await EvalRunner([Broken(), NoError()]).run(
        dataset(Case(id="c1", input=1)), lambda x: x
    )
    broken, no_error = report.cases[0].scores
    assert not broken.passed and broken.detail == "scorer error: RuntimeError: bug"
    assert no_error.passed


async def test_run_cache_needs_a_version(tmp_path):
    calls = []

    @agent("cached")
    async def support(question: dict) -> str:
        calls.append(question)
        lookup_order(question["order_id"])
        return "shipped"

    cache = KVCache(tmp_path / "cache.db")
    runner = EvalRunner(default_scorers(), cache=cache)
    data = dataset(lookup_case())

    await runner.run(data, support)  # no version: never cached
    await runner.run(data, support)
    assert len(calls) == 2 and cache.count(RUN_NAMESPACE) == 0

    first = await runner.run(data, support, agent_version="v1")
    again = await runner.run(data, support, agent_version="v1")
    assert len(calls) == 3
    run = again.cases[0].run
    assert run.cached and not first.cases[0].run.cached
    # Still scored, from the cached trajectory, with the original trace id.
    assert again.cases[0].passed and [t.name for t in run.tool_calls] == [
        "lookup_order"
    ]
    assert run.trace_id == first.cases[0].run.trace_id

    await runner.run(data, support, agent_version="v2")  # a new version re-runs
    assert len(calls) == 4


async def test_errors_are_not_cached(tmp_path):
    attempts = []

    async def flaky(value):
        attempts.append(value)
        if len(attempts) == 1:
            raise ConnectionError("reset")
        return "ok"

    runner = EvalRunner([NoError()], cache=KVCache(tmp_path / "c.db"))
    data = dataset(Case(id="c1", input=1))
    first = await runner.run(data, flaky, agent_version="v1")
    second = await runner.run(data, flaky, agent_version="v1")
    assert first.cases[0].run.error == "ConnectionError: reset"
    assert second.cases[0].passed and not second.cases[0].run.cached


async def test_version_attribute_is_the_default_version():
    class Versioned:
        version = "2026.12"

        async def __call__(self, value):
            return value

    assert agent_version_of(Versioned()) == "2026.12"
    assert agent_version_of(lambda x: x) == ""
    report = await EvalRunner([]).run(dataset(Case(id="c1", input=1)), Versioned())
    assert report.agent_version == "2026.12"
    assert report.cases[0].run.output == 1  # an async __call__ is awaited


async def test_outputs_are_made_json_safe(tmp_path):
    class Opaque:
        def __str__(self) -> str:
            return "opaque"

    report = await EvalRunner([]).run(
        dataset(Case(id="c1", input=1)), lambda x: {"value": Opaque()}
    )
    assert report.cases[0].run.output == {"value": "opaque"}
    report.save(tmp_path / "r.json")  # serialises


async def test_many_cases_at_high_concurrency():
    async def noop(value):
        return value

    cases = [Case(id=f"c{i}", input=i) for i in range(2000)]
    report = await EvalRunner([NoError()], concurrency=256).run(dataset(*cases), noop)
    assert report.metrics["n_cases"] == 2000 and report.metrics["pass_rate"] == 1.0
    assert len({c.run.trace_id for c in report.cases}) == 2000


async def test_repeats_run_every_case_n_times(spans):
    calls = {"steady": 0, "flaky": 0}

    async def agent_fn(value: str) -> str:
        calls[value] += 1
        # The flaky case fails on every second attempt.
        if value == "flaky" and calls[value] % 2 == 0:
            return "wrong"
        return value

    cases = [
        Case(id=v, input=v, expected=Expected(output_equals=v))
        for v in ("steady", "flaky")
    ]
    report = await EvalRunner(default_scorers(), concurrency=2, repeats=4).run(
        dataset(*cases), agent_fn, run_id="rep"
    )
    assert calls == {"steady": 4, "flaky": 4}
    assert report.repeats == 4
    steady, flaky = report.cases
    assert (steady.n_attempts, steady.passes, steady.passed) == (4, 4, True)
    assert (flaky.n_attempts, flaky.passes, flaky.intermittent) == (4, 2, True)
    assert flaky.run.output == "wrong"  # the first failing attempt is shown
    assert report.metrics["pass_rate"] == 0.75
    assert report.metrics["pass_at_k"] == 1.0 and report.metrics["pass_all_k"] == 0.5
    # Each attempt is its own trace, numbered on the root span.
    roots = [s for s in spans.get_finished_spans() if s.name == "eval case flaky"]
    assert sorted(r.attributes[C.AEG_EVAL_ATTEMPT] for r in roots) == [1, 2, 3, 4]
    traces = {a.run.trace_id for a in flaky.attempts}
    assert traces == {f"{r.context.trace_id:032x}" for r in roots}
    assert len(traces) == 4


async def test_attempts_do_not_join_the_caller_s_trace(spans):
    """A test runner or a job may have a span open already. Attempts that share
    its trace would read each other's tool calls."""
    attempts = itertools.count(1)

    @agent("a")
    async def run(order_id):
        for _ in range(next(attempts)):  # one call, then two, then three
            lookup_order(order_id)
            await asyncio.sleep(0.01)

    case = Case(id="c1", input="A1", expected=Expected(max_tool_calls=1))
    with get_tracer().start_as_current_span("caller"):
        runner = EvalRunner(default_scorers(), repeats=3, concurrency=3)
        report = await runner.run(dataset(case), run)
    (result,) = report.cases
    assert len({a.run.trace_id for a in result.attempts}) == 3
    assert sorted(len(a.run.tool_calls) for a in result.attempts) == [1, 2, 3]
    assert result.passes == 1


async def test_a_single_attempt_is_not_numbered(spans):
    await EvalRunner([]).run(dataset(Case(id="c1", input=1)), lambda x: x)
    (root,) = [s for s in spans.get_finished_spans() if s.name == "eval case c1"]
    assert C.AEG_EVAL_ATTEMPT not in root.attributes


def test_repeats_must_be_positive():
    with pytest.raises(ValueError, match="repeats"):
        EvalRunner([], repeats=0)


async def test_each_attempt_has_its_own_cache_entry(tmp_path):
    calls = []

    async def counted(value):
        calls.append(value)
        return value

    cache = KVCache(tmp_path / "cache.db")
    data = dataset(Case(id="c1", input=1))
    # A single run fills the single-run key...
    await EvalRunner([], cache=cache).run(data, counted, agent_version="v1")
    assert len(calls) == 1
    # ...which serves attempt 1 of a repeated run; attempts 2 and 3 run.
    first = await EvalRunner([], cache=cache, repeats=3).run(
        data, counted, agent_version="v1"
    )
    assert len(calls) == 3
    assert [a.run.cached for a in first.cases[0].attempts] == [True, False, False]
    # Repeating the run reuses every attempt, never one attempt for another.
    again = await EvalRunner([], cache=cache, repeats=3).run(
        data, counted, agent_version="v1"
    )
    assert len(calls) == 3 and cache.count(RUN_NAMESPACE) == 3
    assert all(a.run.cached for a in again.cases[0].attempts)


# --- loading agents -------------------------------------------------------------- #

AGENT_MODULE = """\
version = "module-level"

async def answer(question):
    return f"answer: {question}"

class Holder:
    agent = staticmethod(answer)
"""


def test_load_agent_from_module_and_file(tmp_path, monkeypatch):
    (tmp_path / "my_agent_mod.py").write_text(AGENT_MODULE)
    monkeypatch.syspath_prepend(str(tmp_path))
    by_module = load_agent("my_agent_mod:answer")
    assert asyncio.run(by_module("q")) == "answer: q"
    assert load_agent("my_agent_mod:Holder.agent") is by_module

    path = tmp_path / "sub" / "file_agent.py"
    path.parent.mkdir()
    path.write_text(AGENT_MODULE)
    by_file = load_agent(f"{path}:answer")
    assert asyncio.run(by_file("q")) == "answer: q"

    for bad in ("no_colon", "my_agent_mod:missing", f"{tmp_path}/nope.py:x"):
        with pytest.raises(ValueError):
            load_agent(bad)


async def test_run_with_agent_enters_async_context_managers():
    events = []

    class Session:
        version = "s1"

        async def __aenter__(self):
            events.append("enter")

            async def agent_fn(value):
                return f"via session: {value}"

            return agent_fn

        async def __aexit__(self, *exc):
            events.append("exit")

    async def use(agent_fn):
        events.append("run")
        return await agent_fn("hi")

    assert await run_with_agent(Session(), use) == "via session: hi"
    assert events == ["enter", "run", "exit"]
    assert await run_with_agent(
        lambda x: x, lambda a: asyncio.sleep(0, a("plain"))
    ) == ("plain")


# --- report ---------------------------------------------------------------------- #


async def test_markdown_report():
    async def answer(value):
        if value == "boom":
            raise ValueError("nope")
        return value

    cases = [
        Case(id="ok", input="shipped", expected=Expected(output_contains=["shipped"])),
        Case(id="bad", input="pending", expected=Expected(output_contains=["shipped"])),
        Case(id="err", input="boom"),
    ]
    report = await EvalRunner(default_scorers()).run(
        dataset(*cases), answer, agent_name="support", agent_version="v3"
    )
    text = to_markdown(report)
    assert text == to_markdown(report)  # deterministic
    assert text.startswith("# Eval report: support\n")
    assert "| Agent | `support@v3` |" in text
    assert "| Cases | 3 (1 passed, 2 failed) |" in text
    assert "| Pass rate | **33.3 %** |" in text
    assert "| `contains` | 2 | 1 | 50.0 % | 0.500 |" in text
    assert "## Failing cases (2)" in text
    bad = report.case("bad")
    assert f"trace `{bad.run.trace_id}`" in text
    assert "- **contains** (0.00): missing: 'shipped'" in text
    assert "- **no_error** (0.00): ValueError: nope" in text


async def test_markdown_report_with_repeats():
    calls = {"flaky": 0}

    async def answer(value):
        if value == "flaky":
            calls["flaky"] += 1
            return "pending" if calls["flaky"] % 3 == 0 else "shipped"
        return value

    cases = [
        Case(id="ok", input="shipped", expected=Expected(output_contains=["shipped"])),
        Case(id="flaky", input="flaky", expected=Expected(output_contains=["shipped"])),
        Case(id="bad", input="pending", expected=Expected(output_contains=["shipped"])),
    ]
    report = await EvalRunner(default_scorers(), repeats=3).run(
        dataset(*cases), answer, agent_name="support", agent_version="v3"
    )
    text = to_markdown(report)
    assert text == to_markdown(report)
    assert (
        "| Cases | 3, 3 attempts each (1 passed every attempt, 1 intermittent, "
        "1 failed every attempt) |"
    ) in text
    assert "| Pass rate | **55.6 %** of attempts |" in text  # 5 of 9
    assert "| pass@3 / pass^3 | 66.7 % / 33.3 % |" in text
    assert "| `pass_at_k` | 66.7 % |" in text
    assert "| Scorer | Attempts | Passed | Pass rate | Mean |" in text
    assert "| `contains` | 9 | 5 | 55.6 % | 0.556 |" in text
    assert "## Intermittent cases (1)" in text
    assert "| `flaky` | 2/3 |" in text and "| contains |" in text
    assert "## Failing cases (2)" in text
    assert "- passed 2 of 3 attempts, trace `" in text
    assert "- passed 0 of 3 attempts, trace `" in text
    flaky = report.case("flaky")
    # The failing attempt's trace is the one shown.
    assert f"trace `{flaky.run.trace_id}`" in text
    assert flaky.run.output == "pending"
