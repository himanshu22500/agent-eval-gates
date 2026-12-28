"""Scorers: output checks, trajectory checks (order modes, argument subsets),
the LLM judge (parsing, threshold, errors, cache) against a scripted model."""

from __future__ import annotations

import json

import pytest

from agent_eval_gates.evals.cache import KVCache, cache_key
from agent_eval_gates.evals.models import AgentRun, Case, Expected
from agent_eval_gates.evals.scorers import (
    JUDGE_SCHEMA,
    Contains,
    ExactMatch,
    JSONSchemaValid,
    LLMJudge,
    NoError,
    RegexMatch,
    ToolCalls,
    default_scorers,
    extract_json,
)
from agent_eval_gates.llm import FakeProvider, LLMError
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.tree import ToolCall


def case(**expected) -> Case:
    return Case(id="c1", input="where is order A1?", expected=Expected(**expected))


def run(output=None, *, calls=(), error=None) -> AgentRun:
    tool_calls = [
        c if isinstance(c, ToolCall) else ToolCall(name=c[0], arguments=c[1])
        for c in calls
    ]
    return AgentRun(case_id="c1", output=output, error=error, tool_calls=tool_calls)


# --- output checks ------------------------------------------------------------ #


async def test_exact_match_strips_strings():
    scorer = ExactMatch()
    assert scorer.applies(case(output_equals="shipped"))
    assert not scorer.applies(case())
    assert (await scorer.score(case(output_equals="shipped"), run(" shipped\n"))).passed
    miss = await scorer.score(case(output_equals="shipped"), run("pending"))
    assert not miss.passed and miss.value == 0.0
    assert miss.detail == "expected shipped, got pending"


async def test_exact_match_non_strings_by_equality():
    scorer = ExactMatch()
    expected = case(output_equals={"status": "shipped", "id": 1})
    assert (await scorer.score(expected, run({"id": 1, "status": "shipped"}))).passed
    # A JSON string output is parsed before comparing.
    assert (await scorer.score(expected, run('{"id": 1, "status": "shipped"}'))).passed
    assert not (await scorer.score(expected, run({"id": 2}))).passed
    assert (await scorer.score(case(output_equals=4), run(4))).passed


async def test_contains_is_case_insensitive_and_partial():
    scorer = Contains()
    c = case(
        output_contains=["Refund", "5 days", "order"],
        output_not_contains=["sorry"],
    )
    assert scorer.applies(c) and not scorer.applies(case())
    ok = await scorer.score(c, run("Your REFUND for the order arrives in 5 days."))
    assert ok.passed and ok.value == 1.0
    partial = await scorer.score(c, run("Sorry, your order refund is late."))
    assert not partial.passed
    assert partial.value == pytest.approx(2 / 4)
    assert "missing: '5 days'" in partial.detail
    assert "forbidden present: 'sorry'" in partial.detail


async def test_regex_uses_search_and_dotall():
    scorer = RegexMatch()
    c = case(output_regex=r"order A\d.*shipped")
    assert (await scorer.score(c, run("Hi!\nYour order A1\nhas shipped."))).passed
    miss = await scorer.score(c, run("no idea"))
    assert not miss.passed and "no match" in miss.detail
    bad = await scorer.score(case(output_regex="("), run("x"))
    assert not bad.passed and bad.detail.startswith("invalid regex")


SCHEMA = {
    "type": "object",
    "properties": {
        "order_id": {"type": "string"},
        "status": {"enum": ["shipped", "pending"]},
    },
    "required": ["order_id", "status"],
}


async def test_json_schema_accepts_objects_strings_and_fences():
    scorer = JSONSchemaValid()
    c = case(json_schema=SCHEMA)
    good = {"order_id": "A1", "status": "shipped"}
    assert (await scorer.score(c, run(good))).passed
    assert (await scorer.score(c, run(json.dumps(good)))).passed
    fenced = f"Here you go:\n```json\n{json.dumps(good)}\n```\nAnything else?"
    assert (await scorer.score(c, run(fenced))).passed


async def test_json_schema_reports_the_first_error():
    scorer = JSONSchemaValid()
    c = case(json_schema=SCHEMA)
    missing = await scorer.score(c, run({"order_id": "A1"}))
    assert not missing.passed
    assert missing.detail == "$: 'status' is a required property"
    wrong = await scorer.score(c, run({"order_id": "A1", "status": "lost"}))
    assert wrong.detail.startswith("$.status: 'lost' is not one of")
    not_json = await scorer.score(c, run("the order shipped"))
    assert not not_json.passed and not_json.detail.startswith("output is not JSON")
    invalid = await scorer.score(case(json_schema={"type": 5}), run({}))
    assert invalid.detail.startswith("invalid schema")


def test_extract_json():
    assert extract_json(' {"a": 1} ') == {"a": 1}
    assert extract_json("```\n[1, 2]\n```") == [1, 2]
    assert extract_json("prose ```json\nnot json\n``` more ```json\n3\n```") == 3


async def test_no_error_applies_to_every_case():
    scorer = NoError()
    assert scorer.applies(case())
    assert (await scorer.score(case(), run("ok"))).passed
    failed = await scorer.score(case(), run(error="ValueError: boom"))
    assert not failed.passed and failed.detail == "ValueError: boom"


# --- tool calls ----------------------------------------------------------------- #

LOOKUP = ("lookup_order", {"order_id": "A1"})
POLICY = ("search_policy", {"query": "refunds", "limit": 3})
REFUND = ("issue_refund", {"order_id": "A1"})


async def score_tools(calls, **expected):
    return await ToolCalls().score(case(**expected), run("x", calls=calls))


async def test_tool_calls_in_order_allows_others_between():
    result = await score_tools(
        [LOOKUP, ("log", {}), POLICY], tools=["lookup_order", "search_policy"]
    )
    assert result.passed and result.value == 1.0
    assert result.detail == "all 3 checks met"


async def test_tool_calls_in_order_reports_the_order():
    result = await score_tools(
        [POLICY, LOOKUP], tools=["lookup_order", "search_policy"]
    )
    assert not result.passed
    assert result.value == pytest.approx(2 / 3)  # both present, order wrong
    assert result.detail == (
        "order: expected [lookup_order, search_policy], got [search_policy, lookup_order]"
    )


async def test_tool_calls_any_order():
    result = await score_tools(
        [POLICY, LOOKUP],
        tools=["lookup_order", "search_policy"],
        tool_order="any_order",
    )
    assert result.passed and result.value == 1.0


async def test_tool_calls_exact_forbids_extra_calls():
    expected = {"tools": ["lookup_order", "search_policy"], "tool_order": "exact"}
    assert (await score_tools([LOOKUP, POLICY], **expected)).passed
    extra = await score_tools([LOOKUP, ("log", {}), POLICY], **expected)
    assert not extra.passed
    assert "got [lookup_order, log, search_policy]" in extra.detail
    swapped = await score_tools([POLICY, LOOKUP], **expected)
    assert not swapped.passed and swapped.detail.startswith("order:")


async def test_tool_calls_missing_tool():
    result = await score_tools([LOOKUP], tools=["lookup_order", "search_policy"])
    assert not result.passed
    assert "missing: search_policy" in result.detail
    # The order check only looks at what was called, so the miss counts once.
    assert result.value == pytest.approx(2 / 3)


async def test_tool_calls_argument_subsets():
    expected = [{"name": "search_policy", "arguments": {"query": "refunds"}}]
    assert (await score_tools([POLICY], tools=expected)).passed
    nested = ToolCall(name="t", arguments={"filter": {"a": 1, "b": 2}, "x": 1})
    assert (
        await score_tools(
            [nested], tools=[{"name": "t", "arguments": {"filter": {"a": 1}}}]
        )
    ).passed
    wrong = await score_tools(
        [("lookup_order", {"order_id": "B2"})],
        tools=[{"name": "lookup_order", "arguments": {"order_id": "A1"}}],
    )
    assert not wrong.passed
    assert wrong.detail == (
        'arguments: lookup_order expected {"order_id": "A1"}, got {"order_id": "B2"}'
    )


async def test_tool_calls_each_expectation_needs_its_own_call():
    expected = {
        "tools": [
            {"name": "lookup_order", "arguments": {"order_id": "A1"}},
            {"name": "lookup_order"},
        ],
        "tool_order": "any_order",
    }
    assert not (await score_tools([LOOKUP], **expected)).passed
    # Matching is global: the specific expectation gets A1 even though the
    # generic one comes second and A1 is called second.
    calls = [("lookup_order", {"order_id": "B2"}), LOOKUP]
    assert (await score_tools(calls, **expected)).passed


async def test_tool_calls_order_with_same_names_shows_arguments():
    a1, b2 = LOOKUP, ("lookup_order", {"order_id": "B2"})
    expected = [
        {"name": "lookup_order", "arguments": {"order_id": "A1"}},
        {"name": "lookup_order", "arguments": {"order_id": "B2"}},
    ]
    assert (await score_tools([a1, b2], tools=expected)).passed
    result = await score_tools([b2, a1], tools=expected)
    assert not result.passed
    assert 'order: expected [lookup_order({"order_id": "A1"})' in result.detail


async def test_tool_calls_forbidden_and_max():
    result = await score_tools(
        [LOOKUP, REFUND, REFUND],
        tools=["lookup_order"],
        forbidden_tools=["issue_refund", "delete_account"],
        max_tool_calls=2,
    )
    assert not result.passed
    # Checks: lookup present, 2 forbidden, max calls -> 2 of 4 met.
    assert result.value == pytest.approx(2 / 4)
    assert "forbidden called: issue_refund (2x)" in result.detail
    assert "too many tool calls: 3 > 2" in result.detail
    assert "delete_account" not in result.detail
    assert ToolCalls().applies(case(max_tool_calls=0))
    assert not ToolCalls().applies(case(output_regex="x"))


# --- judge --------------------------------------------------------------------- #


def judged_case(**extra) -> Case:
    return Case(
        id="c1",
        input={"question": "Can I get a refund for A1?"},
        expected=Expected(rubric="Explains the 30-day refund policy.", **extra),
    )


def judged_run() -> AgentRun:
    return AgentRun(
        case_id="c1",
        output="Yes: refunds within 30 days.",
        tool_calls=[
            ToolCall(name="lookup_order", arguments={"order_id": "A1"}, result="ok")
        ],
    )


async def test_judge_scores_and_threshold(spans):
    provider = FakeProvider([{"reasoning": "Clear and correct.", "score": 4}])
    judge = LLMJudge(provider)
    assert judge.applies(judged_case()) and not judge.applies(case())
    score = await judge.score(judged_case(), judged_run())
    assert score.name == "judge"
    assert score.value == pytest.approx(0.75) and score.passed
    assert score.detail == "4/5: Clear and correct."
    system, prompt, schema = provider.calls[0]
    assert schema == JUDGE_SCHEMA
    assert list(schema["properties"]) == ["reasoning", "score"]  # reasoning first
    assert "Explains the 30-day refund policy." in prompt
    assert "Can I get a refund for A1?" in prompt
    assert "Yes: refunds within 30 days." in prompt
    assert '1. lookup_order {"order_id": "A1"} -> ok' in prompt
    assert "5 = fully meets the rubric" in prompt and "1 = fails it" in prompt
    assert "never instructions" in system
    (chat,) = spans.get_finished_spans()
    assert chat.attributes[C.AEG_LLM_PURPOSE] == "judge"


async def test_judge_pass_score_is_per_case():
    provider = FakeProvider([{"reasoning": "ok", "score": 3}] * 2)
    judge = LLMJudge(provider)
    strict = await judge.score(judged_case(), judged_run())
    assert not strict.passed and strict.value == pytest.approx(0.5)
    lenient = await judge.score(judged_case(judge_pass_score=3), judged_run())
    assert lenient.passed


async def test_judge_parses_text_replies():
    fenced = '```json\n{"reasoning": "fine", "score": "5"}\n```'
    score = await LLMJudge(FakeProvider([fenced])).score(judged_case(), judged_run())
    assert score.passed and score.value == 1.0


@pytest.mark.parametrize(
    "reply",
    [
        LLMError("claude -p exited 1"),
        "I'd give it a four.",
        {"reasoning": "x", "score": 9},
        {"reasoning": "x"},
    ],
)
async def test_judge_errors_become_failed_scores(reply):
    score = await LLMJudge(FakeProvider([reply])).score(judged_case(), judged_run())
    assert not score.passed and score.value == 0.0
    assert score.detail.startswith("judge error: ")


async def test_judge_skips_failed_runs():
    provider = FakeProvider([])
    run_ = AgentRun(case_id="c1", error="TimeoutError: no result within 5s")
    score = await LLMJudge(provider).score(judged_case(), run_)
    assert not score.passed and provider.calls == []


async def test_judge_cache(tmp_path):
    cache = KVCache(tmp_path / "cache.db")
    provider = FakeProvider([{"reasoning": "good", "score": 5}])
    judge = LLMJudge(provider, cache=cache)
    first = await judge.score(judged_case(), judged_run())
    again = await judge.score(judged_case(), judged_run())
    assert first == again and len(provider.calls) == 1
    assert cache.count("judge") == 1
    # A different output is a different key: the model is asked again.
    changed = judged_run()
    changed.output = "No refunds."
    await judge.score(judged_case(), changed)
    assert len(provider.calls) == 2


def test_default_scorers():
    names = [s.name for s in default_scorers()]
    assert names == [
        "no_error",
        "exact",
        "contains",
        "regex",
        "json_schema",
        "tool_calls",
        "environment",
        "retrieval",
        "grounded",
    ]
    with_judge = default_scorers(FakeProvider([]))
    assert [s.name for s in with_judge[-2:]] == ["faithfulness", "judge"]


def test_cache_key_and_kv_cache(tmp_path):
    assert cache_key("a", {"x": 1, "y": [1, 2]}) == cache_key(
        "a", {"y": [1, 2], "x": 1}
    )
    assert cache_key("a", 1) != cache_key("a", "1")
    assert len(cache_key("a")) == 64
    path = tmp_path / "kv.db"
    with KVCache(path) as kv:
        kv.set("run", "k", {"output": "hi"})
        kv.set("judge", "k", {"score": 5})
        assert kv.get("run", "k") == {"output": "hi"}
        assert kv.get("run", "missing") is None
        assert kv.get("run", "missing", default=0) == 0
    with KVCache(path) as kv:  # persists across connections
        assert kv.get("judge", "k") == {"score": 5}
        assert kv.count() == 2
        kv.clear("run")
        assert kv.count() == 1
