"""The benchmark scripts' own logic: agreement math, sampling, README rendering.

All offline: no model, no network, result files written to ``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import judge_agreement as ja  # noqa: E402
from benchmarks import render_readme as rr  # noqa: E402


def _load_fetch_module():
    path = ROOT / "benchmarks" / "data" / "fetch_mtbench.py"
    spec = importlib.util.spec_from_file_location("fetch_mtbench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch = _load_fetch_module()


# --- agreement and Cohen's kappa ------------------------------------------------- #


def test_kappa_matches_the_textbook_example():
    # 50 items: both yes 20, A yes/B no 5, A no/B yes 10, both no 15.
    # p_o = 0.7, p_e = 0.5 * 0.6 + 0.5 * 0.4 = 0.5, kappa = 0.4.
    a = ["yes"] * 20 + ["yes"] * 5 + ["no"] * 10 + ["no"] * 15
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert ja.agreement(a, b) == pytest.approx(0.7)
    assert ja.cohens_kappa(a, b) == pytest.approx(0.4)


def test_kappa_three_classes_by_hand():
    human = ["a", "a", "a", "b", "b", "tie", "tie", "a", "b", "tie"]
    judge = ["a", "a", "b", "b", "b", "tie", "a", "a", "b", "b"]
    # p_o = 7/10; human a4 b3 t3, judge a4 b5 t1 -> p_e = (16 + 15 + 3) / 100.
    expected = (0.7 - 0.34) / (1 - 0.34)
    assert ja.cohens_kappa(human, judge, ja.CLASSES) == pytest.approx(expected)


def test_kappa_edges():
    assert ja.cohens_kappa(["a", "b", "a"], ["a", "b", "a"]) == pytest.approx(1.0)
    # Perfect disagreement on a balanced binary task.
    assert ja.cohens_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0)
    # Agreement no better than chance.
    assert ja.cohens_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    # Undefined: no items, or one label used by both raters for everything.
    assert ja.cohens_kappa([], []) is None
    assert ja.cohens_kappa(["a", "a"], ["a", "a"]) is None
    # A label nobody used doesn't change kappa.
    assert ja.cohens_kappa(["a", "b"], ["a", "b"], ["a", "b", "tie"]) == 1.0
    with pytest.raises(ValueError):
        ja.cohens_kappa(["a"], ["a", "b"])
    assert ja.agreement([], []) is None


def test_confusion_counts_rows_by_first_rater():
    matrix = ja.confusion(["a", "a", "tie"], ["a", "b", "b"])
    assert matrix["a"] == {"a": 1, "b": 1, "tie": 0}
    assert matrix["tie"] == {"a": 0, "b": 1, "tie": 0}
    assert matrix["b"] == {"a": 0, "b": 0, "tie": 0}


def _record(human, judge, ab, ba, votes, raw=("first", "second")):
    return {
        "human": human,
        "judge": judge,
        "ab_winner": ab,
        "ba_winner": ba,
        "ab_raw": raw[0],
        "ba_raw": raw[1],
        "position_bias": ab != ba,
        "n_votes": sum(votes.values()),
        "votes": votes,
    }


def test_summarise_reports_every_measure():
    records = [
        _record("a", "a", "a", "a", {"model_a": 2, "model_b": 0, "tie": 0}),
        _record("b", "b", "b", "b", {"model_a": 0, "model_b": 1, "tie": 0}),
        _record("tie", "tie", "tie", "b", {"model_a": 1, "model_b": 0, "tie": 2}),
        _record("a", "b", "b", "b", {"model_a": 1, "model_b": 0, "tie": 0}),
        {**_record("b", None, "b", "b", {"model_a": 0, "model_b": 1, "tie": 0})},
    ]
    s = ja.summarise(records)
    assert (s["pairs"], s["judged"], s["errors"]) == (5, 4, 1)
    assert s["three_class"]["agreement"] == 0.75
    assert s["non_tie"]["n"] == 3 and s["non_tie"]["agreement"] == pytest.approx(
        0.6667, abs=1e-4
    )
    assert s["position_bias"]["pairs_orders_disagreed"] == 1
    assert s["position_bias"]["rate"] == 0.25
    assert s["single_order"]["a_shown_first"]["agreement"] == 0.75
    assert s["single_order"]["b_shown_first"]["agreement"] == 0.5
    # Votes matching the judge: 2 + 1 + 2 + 0 of 7.
    assert s["judge_vs_individual_votes"]["agreement"] == pytest.approx(5 / 7, abs=1e-4)
    # Multi-vote pairs: the first (2 x a: 1 agreeing pair) and the third
    # (a, tie, tie: 1 of 3 pairs agree).
    assert s["human_vs_human_sample"]["vote_pairs"] == 4
    assert s["human_vs_human_sample"]["agreement"] == 0.5
    assert s["confusion_human_rows_judge_cols"]["a"] == {"a": 1, "b": 1, "tie": 0}


def test_load_pairs_spreads_a_limited_run(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text("".join(json.dumps({"id": i}) + "\n" for i in range(10)))
    assert [p["id"] for p in ja.load_pairs(path, 5)] == [0, 2, 4, 6, 8]
    assert len(ja.load_pairs(path, None)) == 10


# --- MT-Bench sampling ------------------------------------------------------------ #


def test_majority_needs_more_than_half():
    assert fetch.majority(["model_a"]) == "model_a"
    assert fetch.majority(["model_a", "model_a", "tie"]) == "model_a"
    assert fetch.majority(["model_a", "model_b"]) is None
    assert fetch.majority(["model_a", "model_a", "model_b", "tie"]) is None
    assert fetch.vote_of("tie (bothbad)") == "tie"
    with pytest.raises(ValueError):
        fetch.vote_of("model_c")


def test_allocate_keeps_the_label_mix():
    alloc = fetch.allocate({"model_a": 317, "model_b": 299, "tie": 182}, 300)
    assert sum(alloc.values()) == 300
    assert alloc == {"model_a": 119, "model_b": 112, "tie": 69}


def _row(qid, a, b, winner, judge, turn=1, answer_a="x", answer_b="y"):
    return {
        "question_id": qid,
        "model_a": a,
        "model_b": b,
        "winner": winner,
        "judge": judge,
        "turn": turn,
        "conversation_a": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": answer_a},
        ],
        "conversation_b": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": answer_b},
        ],
    }


def test_groups_fold_reversed_pairs_and_skip_turn_two():
    rows = [
        _row(1, "m1", "m2", "model_a", "expert_1"),
        _row(1, "m2", "m1", "model_b", "expert_2", answer_a="y", answer_b="x"),
        _row(1, "m1", "m2", "tie", "expert_3"),
        _row(1, "m1", "m2", "model_b", "expert_4", turn=2),
    ]
    groups = fetch.build_groups(rows)
    assert list(groups) == [(1, "m1", "m2")]
    # The reversed vote for model_b (= m1) counts for m1 (= model_a here).
    assert groups[(1, "m1", "m2")]["votes"] == ["model_a", "model_a", "tie"]
    agreement = fetch.human_agreement(list(groups.values()))
    assert agreement["vote_pairs"] == 3 and agreement["agreement"] == pytest.approx(
        1 / 3, abs=1e-4
    )


def test_draw_sample_is_deterministic_and_stratified():
    groups = {}
    for i in range(40):
        label = ["model_a", "model_b", "tie", "model_a"][i % 4]
        groups[(i, "m1", "m2")] = {
            "question_id": i,
            "model_a": "m1",
            "model_b": "m2",
            "question": "q",
            "answer_a": "x",
            "answer_b": "y",
            "votes": [label],
            "judges": ["e"],
        }
    first, stats = fetch.draw_sample(groups, 8, seed=3)
    again, _ = fetch.draw_sample(groups, 8, seed=3)
    assert first == again
    assert stats["sample_by_label"] == {"model_a": 4, "model_b": 2, "tie": 2}
    assert sorted(r["label"] for r in first).count("model_a") == 4


# --- README rendering ------------------------------------------------------------- #


def _write(directory: Path, stem: str, payload: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.json").write_text(json.dumps(payload))


def _meta(load: float = 1.0) -> dict:
    return {
        "git_commit": "abc1234",
        "hardware": {
            "cpu": "Test CPU",
            "memory_gb": 8,
            "os": "TestOS 1",
            "python": "3.12.0",
            "load_avg_1m": load,
        },
    }


def _results(directory: Path) -> None:
    mode = {
        "mode": "api-only",
        "per_span_overhead_us_median": 2.0,
        "traced_spans_per_s": 1000,
        "spans_created": 10,
        "spans_exported": None,
    }
    _write(
        directory,
        "tracing_overhead-before",
        {
            "benchmark": "tracing_overhead",
            "label": "before",
            "command": "uv run python benchmarks/tracing_overhead.py --label before "
            "--src /tmp/x/src",
            "params": {"src": "/tmp/x/src", "src_commit": "old1234"},
            "results": [{**mode, "per_span_overhead_us_median": 4.0}],
            "meta": _meta(),
        },
    )
    _write(
        directory,
        "tracing_overhead-after",
        {
            "benchmark": "tracing_overhead",
            "label": "after",
            "command": "uv run python benchmarks/tracing_overhead.py --label after",
            "params": {},
            "results": [mode],
            "meta": _meta(load=9.5),
        },
    )
    _write(
        directory,
        "scenario-scripted",
        {
            "benchmark": "scenario",
            "label": "scripted",
            "results": {"total_s": 3.25, "steps": [{"name": "eval"}]},
        },
    )


README_TEXT = """# Title

Intro stays.

<!-- BENCHMARKS:START -->
old table
<!-- BENCHMARKS:END -->

Footer stays.
"""


def test_replace_block_only_touches_text_between_markers():
    out = rr.replace_block(README_TEXT, rr.START, rr.END, "new")
    assert out.startswith("# Title\n\nIntro stays.\n\n<!-- BENCHMARKS:START -->\nnew\n")
    assert out.endswith("<!-- BENCHMARKS:END -->\n\nFooter stays.\n")
    assert "old table" not in out
    with pytest.raises(ValueError):
        rr.replace_block("no markers here", rr.START, rr.END, "x")


def test_render_writes_the_table_and_check_detects_staleness(tmp_path):
    results = tmp_path / "results"
    _results(results)
    readme = tmp_path / "README.md"
    readme.write_text(README_TEXT)
    docs = tmp_path / "benchmarks.md"
    docs.write_text(
        "# Docs\n<!-- BENCHMARKS:tracing_overhead:START -->\n"
        "<!-- BENCHMARKS:tracing_overhead:END -->\ntail\n"
    )
    argv = [
        "--results",
        str(results),
        "--readme",
        str(readme),
        "--docs-file",
        str(docs),
    ]

    assert rr.main([*argv, "--check"]) == 1
    assert readme.read_text() == README_TEXT  # --check writes nothing
    assert rr.main(argv) == 0
    text = readme.read_text()
    assert "| What | Result | Command | Hardware |" in text
    assert "4.00 → **2.00 µs/span** (-50 %)" in text
    assert "shared machine, load avg 1.0 / 9.5" in text
    assert "Regression scenario (scripted)" in text and "3.2 s" in text
    assert text.startswith("# Title\n\nIntro stays.\n")
    assert text.endswith("Footer stays.\n")
    docs_text = docs.read_text()
    assert "| Mode |" in docs_text and docs_text.endswith("tail\n")
    assert "--src <worktree of old1234>/src" in docs_text
    assert rr.main([*argv, "--check"]) == 0

    # A new result makes the README stale again.
    _write(
        results,
        "store_concurrency",
        {
            "benchmark": "store_concurrency",
            "command": "uv run python benchmarks/store_concurrency.py",
            "results": {
                "configs": [
                    {"writers": 1, "spans_per_s_median": 100, "all_landed": True},
                    {"writers": 2, "spans_per_s_median": 150, "all_landed": True},
                ]
            },
            "meta": _meta(),
        },
    )
    assert rr.main([*argv, "--check"]) == 1


def test_missing_markers_fail_cleanly(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("# no markers\n")
    argv = ["--results", str(tmp_path), "--readme", str(readme), "--readme-only"]
    assert rr.main(argv) == 2


def test_empty_results_say_so(tmp_path):
    assert rr.render_readme({}) == "_No measured results yet._"
    assert rr.docs_judge_agreement({})[-1] == "_Judge run not measured yet._"


def test_scenario_rows_tolerate_missing_keys():
    rows = rr.readme_rows({"scenario-live": {"benchmark": "scenario", "label": "live"}})
    assert rows == [["Regression scenario (live)", "see result file", "n/a", "n/a"]]


def test_scenario_failures_are_shown_not_hidden():
    scenario = {
        "benchmark": "scenario",
        "label": "live",
        "params": {"model": "claude-code:claude-opus-5-5"},
        "results": {
            "ok": False,
            "total_s": 574.13,
            "gate_exit_regression": 1,
            "gate_exit_after_fix": 0,
            "steps": [
                {"name": "gate-blocks", "exit_code": 1, "expected_exit": 1, "ok": True},
                {
                    "name": "regression-caught",
                    "exit_code": 0,
                    "expected_exit": 1,
                    "ok": False,
                },
            ],
        },
    }
    [row] = rr.readme_rows({"scenario-live": scenario})
    assert row[0] == "Regression scenario (live, claude-opus-5-5)"
    assert "**574.1 s** end to end" in row[1]
    assert "gate exit codes: regression 1, after fix 0" in row[1]
    assert "regression caught: **no** (exit 0, expected 1)" in row[1]
    assert "refund policy" in row[1]  # the recorded explanation for this run
    docs = "\n".join(rr.docs_scenario({"scenario-live": scenario}))
    assert "| regression-caught | n/a | 0 | 1 | **no** |" in docs


def test_readme_rows_state_the_scale():
    result = {
        "benchmark": "tracing_overhead",
        "label": "after",
        "params": {"runs": 100, "spans_per_run": 50, "repeats": 3},
        "results": [{"mode": "api-only", "per_span_overhead_us_median": 1.5}],
    }
    [row] = rr.readme_rows({"tracing_overhead-after": result})
    assert "100 agent runs x 50 tool calls = 5,100 spans, median of 3" in row[0]
    docs = "\n".join(rr.docs_tracing_overhead({"tracing_overhead-after": result}))
    assert "--runs 2000" in docs  # the full-size command
