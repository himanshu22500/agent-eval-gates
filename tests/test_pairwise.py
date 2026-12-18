"""Pairwise A/B: both orders asked, winners mapped back, disagreement is a tie."""

from __future__ import annotations

import pytest

from agent_eval_gates.evals.cache import KVCache
from agent_eval_gates.evals.models import (
    AgentRun,
    Attempt,
    Case,
    CaseResult,
    Dataset,
    Expected,
    RunReport,
)
from agent_eval_gates.evals.pairwise import (
    DEFAULT_RUBRIC,
    PAIRWISE_SCHEMA,
    PairwiseJudge,
    compare_reports,
    to_markdown,
)
from agent_eval_gates.llm import FakeProvider, LLMError


def prefers(text: str):
    """A judge that picks whichever response contains ``text``, wherever it is."""

    def respond(system, prompt, schema):
        first = prompt.split("## First response", 1)[1].split("## Second response")[0]
        second = prompt.split("## Second response", 1)[1]
        if text in first and text not in second:
            return {"reasoning": f"first mentions {text}", "winner": "first"}
        if text in second and text not in first:
            return {"reasoning": f"second mentions {text}", "winner": "second"}
        return {"reasoning": "equivalent", "winner": "tie"}

    return respond


def always(winner: str):
    return lambda system, prompt, schema: {"reasoning": "position", "winner": winner}


async def test_agreeing_orders_declare_a_winner(spans):
    provider = FakeProvider(prefers("30 days"))
    judge = PairwiseJudge(provider)
    verdict = await judge.compare("refund?", "Refunds within 30 days.", "Ask support.")
    assert verdict.winner == "a" and not verdict.position_bias
    assert (verdict.ab_raw, verdict.ba_raw) == ("first", "second")
    assert (verdict.ab_winner, verdict.ba_winner) == ("a", "a")
    assert verdict.reasons == ["first mentions 30 days", "second mentions 30 days"]

    # The second call really swapped the order.
    (_, p1, schema), (_, p2, _) = provider.calls
    assert schema == PAIRWISE_SCHEMA
    assert list(schema["properties"]) == ["reasoning", "winner"]
    assert p1.index("Refunds within 30 days.") < p1.index("Ask support.")
    assert p2.index("Ask support.") < p2.index("Refunds within 30 days.")
    assert DEFAULT_RUBRIC in p1
    assert {s.attributes["aeg.llm.purpose"] for s in spans.get_finished_spans()} == {
        "judge"
    }

    flipped = await judge.compare("refund?", "Ask support.", "Refunds within 30 days.")
    assert flipped.winner == "b"


@pytest.mark.parametrize("raw", ["first", "second"])
async def test_position_bias_is_a_tie(raw):
    verdict = await PairwiseJudge(FakeProvider(always(raw))).compare("q", "x", "y", "r")
    assert verdict.winner == "tie" and verdict.position_bias
    assert verdict.ab_raw == verdict.ba_raw == raw
    assert verdict.ab_winner != verdict.ba_winner


async def test_tie_in_one_order_is_a_tie():
    replies = [
        {"reasoning": "a", "winner": "first"},
        {"reasoning": "b", "winner": "tie"},
    ]
    verdict = await PairwiseJudge(FakeProvider(replies)).compare("q", "x", "y")
    assert verdict.winner == "tie" and verdict.position_bias


async def test_long_inputs_are_kept():
    provider = FakeProvider(always("tie"))
    long_answer = "word " * 8_000  # 40k chars
    await PairwiseJudge(provider).compare(
        [{"role": "user", "content": "turn 1"}], long_answer, "short"
    )
    prompt = provider.calls[0][1]
    assert long_answer.strip() in prompt and "truncated" not in prompt


async def test_bad_reply_raises():
    with pytest.raises(ValueError, match="winner must be"):
        await PairwiseJudge(FakeProvider(always("both"))).compare("q", "x", "y")


async def test_pairwise_cache(tmp_path):
    provider = FakeProvider(prefers("good"))
    judge = PairwiseJudge(provider, cache=KVCache(tmp_path / "c.db"))
    first = await judge.compare("q", "good", "bad")
    again = await judge.compare("q", "good", "bad")
    assert first == again and len(provider.calls) == 2


def report(run_id: str, outputs: dict, *, version: str) -> RunReport:
    cases = []
    for case_id, output in outputs.items():
        error = output if isinstance(output, Exception) else None
        run = AgentRun(
            case_id=case_id,
            output=None if error else output,
            error=f"RuntimeError: {error}" if error else None,
        )
        cases.append(CaseResult(case_id=case_id, run=run))
    return RunReport(
        run_id=run_id,
        dataset="support",
        agent="support",
        agent_version=version,
        cases=cases,
    )


async def test_compare_reports_counts_and_win_rate():
    data = Dataset(
        name="support",
        cases=[
            Case(id="better", input="q1"),
            Case(id="worse", input="q2"),
            Case(id="same", input="q3"),
            Case(id="biased", input="q4", expected=Expected(rubric="CASE RUBRIC")),
            Case(id="a-failed", input="q5"),
            Case(id="judge-error", input="q6"),
            Case(id="missing", input="q7"),
        ],
    )
    a = report(
        "run-a",
        {
            "better": "meh",
            "worse": "good",
            "same": "good",
            "biased": "x",
            "a-failed": Exception("crash"),
            "judge-error": "e1",
        },
        version="v1",
    )
    b = report(
        "run-b",
        {
            "better": "good",
            "worse": "meh",
            "same": "good",
            "biased": "y",
            "a-failed": "fine",
            "judge-error": "e2",
            "missing": "only in b",
        },
        version="v2",
    )
    pick_good = prefers("good")

    def responder(system, prompt, schema):
        if "CASE RUBRIC" in prompt:
            return always("first")(system, prompt, schema)
        if "e1" in prompt:
            raise LLMError("overloaded")
        return pick_good(system, prompt, schema)

    provider = FakeProvider(responder)
    result = await compare_reports(
        data, a, b, PairwiseJudge(provider), rubric="GIVEN RUBRIC", concurrency=2
    )
    by_id = {c.case_id: c for c in result.cases}
    assert by_id["better"].winner == "b"
    assert by_id["worse"].winner == "a"
    assert by_id["same"].winner == "tie"
    assert by_id["biased"].winner == "tie" and by_id["biased"].verdict.position_bias
    assert by_id["a-failed"].winner == "b" and "A failed" in by_id["a-failed"].note
    assert by_id["judge-error"].winner is None
    assert by_id["judge-error"].error == "LLMError: overloaded"
    assert (result.wins_a, result.wins_b, result.ties) == (1, 2, 2)
    assert (result.errors, result.skipped, result.position_bias) == (1, 1, 1)
    assert result.judged == 5
    assert result.win_rate_b == pytest.approx((2 + 0.5 * 2) / 5)
    assert (result.agent_a, result.agent_b) == ("support@v1", "support@v2")
    # The case rubric wins over the given one; others get the given one.
    prompts = [p for _, p, _ in provider.calls]
    assert sum("CASE RUBRIC" in p for p in prompts) == 2
    assert all("GIVEN RUBRIC" in p for p in prompts if "CASE RUBRIC" not in p)
    # The failed run lost without a model call.
    assert not any("fine" in p for p in prompts)

    text = to_markdown(result)
    assert text.startswith("# Pairwise: B vs A on support\n")
    assert "| B wins / A wins / ties | 2 / 1 / 2 |" in text
    assert "| B win rate | **60.0 %** |" in text
    assert "| `biased` | tie | orders disagreed (position bias) |" in text
    assert "| `judge-error` | error | LLMError: overloaded |" in text


async def test_nothing_judged():
    data = Dataset(name="support", cases=[Case(id="c1", input="q")])
    result = await compare_reports(
        data,
        report("a", {}, version=""),
        report("b", {}, version=""),
        PairwiseJudge(FakeProvider([])),
    )
    assert result.judged == 0 and result.win_rate_b == 0.0 and result.skipped == 1
    assert "n/a (none judged)" in to_markdown(result)


async def test_a_repeated_case_is_judged_by_its_first_attempt():
    def repeated(case_id: str, *outputs: str) -> CaseResult:
        return CaseResult.from_attempts(
            case_id,
            [
                Attempt(run=AgentRun(case_id=case_id, output=o, error=e))
                for o, e in ((o, None if o else "RuntimeError: boom") for o in outputs)
            ],
        )

    data = Dataset(name="support", cases=[Case(id="c", input="q")])
    # A's second attempt failed, so its shown run is that failure; the judge
    # still sees A's first attempt.
    a = RunReport(
        run_id="a",
        dataset="support",
        agent="s",
        repeats=2,
        cases=[repeated("c", "Refunds within 30 days.", "")],
    )
    b = RunReport(
        run_id="b",
        dataset="support",
        agent="s",
        repeats=2,
        cases=[repeated("c", "Ask support.", "Ask support.")],
    )
    assert a.cases[0].run.error is not None
    provider = FakeProvider(prefers("30 days"))
    result = await compare_reports(data, a, b, PairwiseJudge(provider))
    assert result.wins_a == 1 and result.cases[0].winner == "a"
    assert len(provider.calls) == 2
