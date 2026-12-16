"""The release gate: metric rules, case flips, quarantine, the PR comment, the CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agent_eval_gates.cli import app
from agent_eval_gates.evals.models import (
    AgentRun,
    CaseResult,
    RunReport,
    Score,
    compute_metrics,
)
from agent_eval_gates.gate.compare import check_metric, classify_repeats, evaluate
from agent_eval_gates.gate.config import (
    SCHEMA_VERSION,
    GateConfig,
    MetricRule,
    RepeatRules,
)
from agent_eval_gates.gate.report import to_json, to_markdown

ROOT = Path(__file__).resolve().parent.parent
DATASET = "evals/datasets/support.yaml"
runner = CliRunner()


def _trace(case_id: str, run: str) -> str:
    return hashlib.md5(f"{case_id}/{run}".encode()).hexdigest()


def _case(
    case_id: str,
    passed: bool = True,
    *,
    run: str = "current",
    latency: float = 100.0,
    error: str | None = None,
    judge: float | None = None,
    detail: str = "",
    scores: bool = True,
) -> CaseResult:
    results = []
    if scores:
        results.append(
            Score(
                name="tool_calls",
                value=1.0 if passed else 0.0,
                passed=passed,
                detail=detail,
            )
        )
    if judge is not None:
        results.append(Score(name="judge", value=judge, passed=judge >= 0.75))
    return CaseResult(
        case_id=case_id,
        run=AgentRun(
            case_id=case_id,
            trace_id=_trace(case_id, run),
            latency_ms=latency,
            error=error,
        ),
        scores=results,
    )


def _report(*cases: CaseResult, run_id: str = "current", **kwargs) -> RunReport:
    report = RunReport(
        run_id=run_id,
        dataset=kwargs.pop("dataset", DATASET),
        agent="my_agent:agent",
        agent_version=kwargs.pop("agent_version", "v2"),
        cases=list(cases),
        **kwargs,
    )
    report.metrics = compute_metrics(report.cases)
    return report


def _config(**metrics) -> GateConfig:
    return GateConfig(metrics={k: MetricRule(**v) for k, v in metrics.items()})


def _repeated(case_id: str, passes: int, attempts: int = 5, *, run: str = "current"):
    """A case run ``attempts`` times that passed ``passes`` of them."""
    tries = [
        _case(
            case_id,
            i < passes,
            run=f"{run}-{i}",
            detail="" if i < passes else "skipped lookup_order",
        ).all_attempts[0]
        for i in range(attempts)
    ]
    return CaseResult.from_attempts(case_id, tries)


def _repeated_report(counts: dict[str, int], attempts: int = 5, **kwargs):
    run = kwargs.get("run_id", "current")
    cases = [_repeated(i, n, attempts, run=run) for i, n in counts.items()]
    return _report(*cases, repeats=attempts, **kwargs)


# --- rules --------------------------------------------------------------------- #


def test_min_and_max_are_absolute():
    current = _report(_case("a"), _case("b"), _case("c"), _case("d", False))
    result = evaluate(
        current, None, _config(pass_rate={"min": 0.8}, error_rate={"max": 0.0})
    )
    by_name = {c.name: c for c in result.checks}
    assert by_name["pass_rate"].status == "fail"
    assert by_name["pass_rate"].reason == "below min 0.8"
    assert by_name["error_rate"].status == "pass"
    assert not result.passed
    assert any("pass_rate" in b for b in result.blocking)


def test_max_drop_compares_with_the_baseline():
    baseline = _report(*(_case(i) for i in "abcd"), run_id="base")
    current = _report(_case("a"), _case("b"), _case("c"), _case("d", False))
    check = evaluate(current, baseline, _config(pass_rate={"max_drop": 0.05})).checks[0]
    assert check.status == "fail"
    assert check.baseline == 1.0 and check.current == 0.75 and check.delta == -0.25
    assert check.reason == "dropped 0.25 (max 0.05)"
    # Equal values pass a zero tolerance (no float noise).
    same = evaluate(baseline, baseline, _config(pass_rate={"max_drop": 0.0}))
    assert same.checks[0].status == "pass" and same.passed


def test_max_increase_and_max_increase_pct():
    rule = MetricRule(max_increase_pct=50, max_increase=100)
    ok = check_metric("latency_p95_ms", rule, 150.0, 100.0, has_baseline=True)
    assert ok.status == "pass"  # exactly +50% is allowed
    slow = check_metric("latency_p95_ms", rule, 160.0, 100.0, has_baseline=True)
    assert slow.status == "fail" and slow.reason == "rose 60.0% (max 50%)"
    big = check_metric("latency_p95_ms", rule, 1200.0, 1000.0, has_baseline=True)
    assert big.status == "fail" and "rose 200 (max 100)" in big.reason
    # A relative change from zero is undefined: skipped, not failed.
    zero = check_metric(
        "tool_calls_mean",
        MetricRule(max_increase_pct=10),
        2.0,
        0.0,
        has_baseline=True,
    )
    assert zero.status == "skip" and "baseline is 0" in zero.reason


def test_missing_metric_fails_unless_optional():
    current = _report(_case("a"))  # no judge scores → no judge.mean
    result = evaluate(
        current,
        None,
        _config(**{"judge.mean": {"min": 0.5}, "judge.pass_rate": {"min": 0.5}}),
    )
    assert [c.status for c in result.checks] == ["fail", "fail"]
    assert result.checks[0].reason == "missing from this run"
    optional = evaluate(
        current, None, _config(**{"judge.mean": {"min": 0.5, "optional": True}})
    )
    assert optional.checks[0].status == "skip"
    assert optional.checks[0].reason == "not in this run (optional)"
    assert optional.passed
    # Present in the run but not in the baseline: the relative part skips.
    with_judge = _report(_case("a", judge=0.9))
    check = evaluate(
        with_judge, current, _config(**{"judge.mean": {"max_drop": 0.1}})
    ).checks[0]
    assert check.status == "skip" and check.reason == "not in the baseline"


def test_no_baseline_checks_only_absolute_rules():
    current = _report(_case("a"), _case("b", False, detail="skipped lookup_order"))
    config = _config(pass_rate={"min": 0.4, "max_drop": 0.0})
    result = evaluate(current, None, config)
    check = result.checks[0]
    assert check.status == "pass"
    assert check.reason == "relative rules skipped: no baseline to compare with"
    assert not result.has_baseline and result.passed
    # Case flips aren't tracked without a baseline, but failures are listed.
    assert not result.new_failures and not result.new_cases_failing
    assert [c.case_id for c in result.failing] == ["b"]
    assert result.cases[1].change == "failing"
    assert any("No baseline" in n for n in result.notes)
    # The default config has no absolute rule: a first run passes.
    assert evaluate(current, None, GateConfig.default()).passed


def test_case_flips_against_the_baseline():
    baseline = _report(
        _case("a", run="base"),
        _case("b", False, run="base"),
        _case("c", run="base"),
        _case("gone", run="base"),
        run_id="base",
    )
    current = _report(
        _case("a", False, detail="called issue_refund before lookup_order"),
        _case("b"),
        _case("c"),
        _case("new-ok"),
        _case("regression-1", False),
    )
    result = evaluate(current, baseline, GateConfig(metrics={}))
    assert [o.case_id for o in result.new_failures] == ["a"]
    assert [o.case_id for o in result.fixed] == ["b"]
    assert [o.case_id for o in result.new_cases_failing] == ["regression-1"]
    assert result.removed_cases == ["gone"]
    flip = result.new_failures[0]
    assert flip.trace_id == _trace("a", "current")
    assert flip.baseline_trace_id == _trace("a", "base")
    assert flip.failed_checks[0].scorer == "tool_calls"
    assert "before lookup_order" in flip.failed_checks[0].detail
    assert not result.passed
    assert len(result.blocking) == 2  # the regression, and the new failing case
    assert {c.change for c in result.cases} >= {"new_case", "unchanged"}

    lenient = GateConfig(metrics={}, block_on_new_failures=False)
    assert evaluate(current, baseline, lenient).passed


def test_quarantined_flips_never_block():
    baseline = _report(_case("a", run="base"), _case("flaky", run="base"), run_id="b")
    current = _report(_case("a"), _case("flaky", False))
    strict = evaluate(current, baseline, GateConfig.default())
    assert not strict.passed  # pass_rate dropped and a case broke

    config = GateConfig.default().model_copy(update={"quarantine": ["flaky", "old"]})
    result = evaluate(current, baseline, config)
    assert result.passed
    assert result.new_failures[0].quarantined
    # Left out of the gate's metrics, so pass_rate can't block either.
    assert result.metrics["pass_rate"] == 1.0 and result.metrics["n_cases"] == 1
    assert current.metrics["pass_rate"] == 0.5  # the stored run is untouched
    assert result.quarantined == ["flaky"]
    assert any("`old`" in n for n in result.notes)  # stale quarantine entry


def test_an_errored_case_never_passes():
    errored = _case("a", error="TimeoutError: tool server", scores=False)
    assert not errored.passed  # no scorer ran, but the crash counts...
    result = evaluate(_report(errored), None, GateConfig(metrics={}))
    outcome = result.cases[0]
    assert not outcome.passed  # ...and the gate agrees with the report
    assert outcome.failed_checks[0].scorer == "error"


# --- repeats: noise or regression ------------------------------------------------ #


@pytest.mark.parametrize(
    ("passes", "attempts", "base_passes", "base_attempts", "change"),
    [
        (5, 5, 5, 5, "unchanged"),
        (1, 5, 5, 5, "new_failure"),  # 4 of 5 fail: p = 6/252
        (2, 5, 5, 5, "newly_flaky"),  # 3 of 5 fail: p = 21/252, not significant
        (4, 5, 5, 5, "newly_flaky"),
        (3, 5, 3, 5, "flaky"),
        (2, 5, 3, 5, "flaky"),
        (0, 5, 2, 5, "flaky"),  # intermittent before; 0/5 is not significant
        (0, 5, 4, 5, "new_failure"),  # 4/5 to 0/5 is
        (5, 5, 3, 5, "fixed"),
        (5, 5, 0, 5, "fixed"),
        (0, 5, 0, 5, "still_failing"),
        (2, 5, 0, 5, "still_failing"),
        (0, 2, 2, 2, "new_failure"),  # a complete flip, though p = 1/6
        (1, 2, 2, 2, "newly_flaky"),
        (2, 10, 9, 10, "new_failure"),  # unequal and larger samples work alike
    ],
)
def test_classify_repeats(passes, attempts, base_passes, base_attempts, change):
    got, p_value = classify_repeats(
        passes, attempts, base_passes, base_attempts, alpha=0.05
    )
    assert got == change
    assert 0.0 < p_value <= 1.0


def test_the_significance_level_is_configurable():
    # 3 of 5 failing against a clean baseline: p = 0.083.
    assert classify_repeats(2, 5, 5, 5, alpha=0.05)[0] == "newly_flaky"
    assert classify_repeats(2, 5, 5, 5, alpha=0.10)[0] == "new_failure"
    # 4 of 5: p = 0.024, a regression at 5 % but not at 1 %.
    assert classify_repeats(1, 5, 5, 5, alpha=0.01)[0] == "newly_flaky"
    with pytest.raises(ValueError):
        RepeatRules(alpha=0)
    with pytest.raises(ValueError):
        RepeatRules(alpha=1.5)


def test_repeated_runs_tell_flaky_cases_from_regressions():
    baseline = _repeated_report(
        {"steady": 5, "broke": 5, "wobbly": 5, "flaky": 3, "fixed": 2, "dead": 0},
        run_id="base",
    )
    current = _repeated_report(
        {"steady": 5, "broke": 1, "wobbly": 4, "flaky": 2, "fixed": 5, "dead": 0}
    )
    result = evaluate(current, baseline, GateConfig(metrics={}))
    changes = {o.case_id: o.change for o in result.cases}
    assert changes == {
        "steady": "unchanged",
        "broke": "new_failure",
        "wobbly": "newly_flaky",
        "flaky": "flaky",
        "fixed": "fixed",
        "dead": "still_failing",
    }
    broke = result.new_failures[0]
    assert (broke.baseline_passes, broke.passes, broke.attempts) == (5, 1, 5)
    assert broke.p_value == pytest.approx(6 / 252)
    # The trace shown is a failing attempt's.
    assert broke.trace_id == _trace("broke", "current-1")
    assert [o.case_id for o in result.flaky] == ["wobbly", "flaky"]
    assert [o.case_id for o in result.fixed] == ["fixed"]
    assert not result.passed
    assert result.blocking == [
        "1 case fails significantly more often than in the baseline (one-sided "
        "Fisher exact test, p ≤ 0.05): `broke` (5/5 → 1/5 passed)"
    ]
    assert any(
        n.startswith(
            "2 flaky cases reported, not blocking (`repeats.flaky: warn`): "
            "`wobbly` (5/5 → 4/5 passed), `flaky` (3/5 → 2/5 passed)."
        )
        for n in result.notes
    )


def test_flaky_cases_warn_by_default_and_stay_out_of_the_metrics():
    baseline = _repeated_report({"a": 5, "f": 3}, run_id="base")
    current = _repeated_report({"a": 5, "f": 2})
    # Counted, f would drop pass_rate from 80 % to 70 % and block the default.
    assert current.metrics["pass_rate"] < baseline.metrics["pass_rate"]
    result = evaluate(current, baseline, GateConfig.default())
    assert result.passed, result.blocking
    assert [(o.case_id, o.change) for o in result.flaky] == [("f", "flaky")]
    assert result.metrics["pass_rate"] == 1.0 and result.metrics["n_cases"] == 1
    assert result.baseline_metrics["n_cases"] == 1
    assert any("left out of the gate's metrics" in n for n in result.notes)


def test_flaky_cases_can_fail_the_gate():
    baseline = _repeated_report({"a": 5, "f": 3}, run_id="base")
    current = _repeated_report({"a": 5, "f": 2})
    config = GateConfig(metrics={}, repeats=RepeatRules(flaky="fail"))
    result = evaluate(current, baseline, config)
    assert not result.passed
    assert result.blocking == [
        "1 flaky case (failed on some attempts, not significantly more often "
        "than in the baseline; `repeats.flaky: fail`): `f` (3/5 → 2/5 passed)"
    ]
    # Under fail the case counts in the metrics like any other.
    assert result.metrics["n_cases"] == 2
    # A quarantined case never blocks.
    quarantined = config.model_copy(update={"quarantine": ["f"]})
    assert evaluate(current, baseline, quarantined).passed


def test_newly_flaky_cases_stay_in_the_metrics():
    baseline = _repeated_report({"a": 5, "b": 5}, run_id="base")
    current = _repeated_report({"a": 5, "b": 4})
    result = evaluate(current, baseline, GateConfig.default())
    assert [(o.case_id, o.change) for o in result.flaky] == [("b", "newly_flaky")]
    assert not result.new_failures
    # Not a regression on its own, but the lost pass still counts: the default
    # rule allows no drop at all. A tolerance lets it through.
    assert not result.passed
    assert result.blocking[0].startswith("`pass_rate` = 0.9: dropped 0.1")
    tolerant = _config(pass_rate={"max_drop": 0.15})
    assert evaluate(current, baseline, tolerant).passed


def test_old_single_run_baselines_still_compare():
    # A baseline written before repeats existed: one attempt per case.
    old = _report(_case("a", run="base"), _case("b", run="base"), run_id="base")
    current = _repeated_report({"a": 5, "b": 4})
    result = evaluate(current, old, GateConfig(metrics={}))
    # The exact rule: b passed in the baseline and failed an attempt now.
    assert [o.case_id for o in result.new_failures] == ["b"]
    assert result.new_failures[0].p_value is None
    assert result.blocking == ["1 case that passed in the baseline now fails: `b`"]
    assert any("The baseline made one attempt per case" in n for n in result.notes)
    # And the other way round.
    back = evaluate(old, current, GateConfig(metrics={}))
    assert [o.change for o in back.cases] == ["unchanged", "fixed"]
    assert any("This run made one attempt per case" in n for n in back.notes)


def test_different_repeat_counts_are_noted():
    baseline = _repeated_report({"a": 3}, attempts=3, run_id="base")
    current = _repeated_report({"a": 5})
    result = evaluate(current, baseline, GateConfig(metrics={}))
    assert result.cases[0].change == "unchanged"
    assert any("made 3 attempts per case and this run 5" in n for n in result.notes)


# --- config ------------------------------------------------------------------- #


def test_config_loads_versioned_yaml(tmp_path):
    config = GateConfig.load(ROOT / "examples" / "gate.yaml")
    assert config.version == SCHEMA_VERSION
    assert config.metrics["pass_rate"] == MetricRule(min=0.8, max_drop=0.05)
    assert config.metrics["judge.mean"].optional
    assert config.block_on_new_failures and config.quarantine == []

    path = tmp_path / "gate.yaml"
    path.write_text("metrics:\n  pass_rate: {min: 0.9}\n")
    assert GateConfig.load(path).version == 1  # absent means 1
    path.write_text("version: 2\nmetrics: {}\n")
    with pytest.raises(ValueError, match="version 2 is not supported"):
        GateConfig.load(path)


def test_repeat_rules_in_the_config(tmp_path):
    path = tmp_path / "gate.yaml"
    path.write_text("metrics: {}\n")
    assert GateConfig.load(path).repeats == RepeatRules(alpha=0.05, flaky="warn")
    path.write_text("metrics: {}\nrepeats: {alpha: 0.1, flaky: fail}\n")
    assert GateConfig.load(path).repeats == RepeatRules(alpha=0.1, flaky="fail")
    for bad in ("{flaky: ignore}", "{alpha: 0}", "{alpha: 1}", "{min_attempts: 3}"):
        path.write_text(f"metrics: {{}}\nrepeats: {bad}\n")
        with pytest.raises(ValueError):
            GateConfig.load(path)


@pytest.mark.parametrize(
    "rule",
    [{}, {"optional": True}, {"max_drop": -0.1}, {"min": 1, "max": 0}, {"mn": 1}],
)
def test_bad_rules_are_rejected(rule):
    with pytest.raises(ValueError):
        GateConfig.model_validate({"metrics": {"pass_rate": rule}})


def test_default_config():
    config = GateConfig.default()
    assert config.metrics == {"pass_rate": MetricRule(max_drop=0.0)}
    assert config.block_on_new_failures and config.version == SCHEMA_VERSION


# --- report ------------------------------------------------------------------- #


def _regressed() -> tuple[RunReport, RunReport]:
    baseline = _report(
        _case("refund-1", run="base", latency=100),
        _case("refund-2", run="base", latency=120),
        _case("shipping-1", False, run="base"),
        run_id="base-run",
        agent_version="v1",
    )
    current = _report(
        _case("refund-1", latency=110),
        _case(
            "refund-2",
            False,
            latency=130,
            detail="expected lookup_order | issue_refund\nin order",
        ),
        _case("shipping-1"),
        run_id="pr-run",
    )
    return baseline, current


def test_markdown_report_for_a_failed_gate():
    baseline, current = _regressed()
    config = _config(
        pass_rate={"max_drop": 0.05}, latency_p95_ms={"max_increase_pct": 50}
    )
    result = evaluate(current, baseline, config)
    md = to_markdown(result, current, baseline, dataset_path=DATASET)

    assert md.splitlines()[0] == "## ❌ Eval gate failed"
    assert (
        f"**{DATASET}** · `my_agent:agent@v2` · 3 cases · pass rate 66.7% → 66.7%" in md
    )
    assert "| Metric | Baseline | Current | Δ | Rule | |" in md
    assert "| `pass_rate` | 66.7% | 66.7% | 0 | drop ≤ 0.05 | ✅ |" in md
    assert "### Newly failing cases (1)" in md
    assert "#### `refund-2`" in md
    # Details are collapsed onto one line; the fix command is exact.
    assert "- ❌ **tool_calls**: expected lookup_order | issue_refund in order" in md
    trace_id = _trace("refund-2", "current")
    assert f"aeg fix from-trace {trace_id} --dataset {DATASET}" in md
    assert "### Fixed since baseline (1)\n\n- `shipping-1`" in md
    assert "<details><summary>All cases: 3 (2 passing, 1 failing)</summary>" in md
    assert "| `refund-2` | ✅ | ❌ | newly failing |" in md
    assert "Other metrics (not gated)" in md
    assert "run `pr-run` vs baseline `base-run`" in md
    # Deterministic: the same result renders the same comment.
    assert md == to_markdown(result, current, baseline, dataset_path=DATASET)


def test_markdown_report_for_a_passing_gate_without_a_baseline():
    current = _report(_case("a"), _case("b", False), dataset="support")
    result = evaluate(current, None, GateConfig.default())
    md = to_markdown(result, current, None)
    assert md.startswith("## ✅ Eval gate passed\n")
    assert "pass rate 50.0% (no baseline)" in md
    assert "⏭️ no baseline to compare with" in md
    assert "### Failing cases (1)" in md
    # The dataset is a name, not a path: the command gets a placeholder.
    assert "--dataset <path/to/dataset.yaml>" in md


def test_json_report_is_versioned():
    baseline, current = _regressed()
    data = json.loads(to_json(evaluate(current, baseline, GateConfig.default())))
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["passed"] is False
    assert [c["case_id"] for c in data["new_failures"]] == ["refund-2"]


def _flaky_runs() -> tuple[RunReport, RunReport]:
    baseline = _repeated_report(
        {"steady": 5, "broke": 5, "wobbly": 5, "flaky": 3, "fixed": 2},
        run_id="base",
    )
    current = _repeated_report(
        {"steady": 5, "broke": 1, "wobbly": 4, "flaky": 2, "fixed": 5}
    )
    return baseline, current


def test_markdown_report_for_repeated_runs():
    baseline, current = _flaky_runs()
    result = evaluate(current, baseline, GateConfig(metrics={}))
    md = to_markdown(result, current, baseline, dataset_path=DATASET)
    assert md == to_markdown(result, current, baseline, dataset_path=DATASET)
    assert md.startswith("## ❌ Eval gate failed\n")
    # flaky is left out of the gate's metrics (warn), so 4 cases count.
    assert "· 5 cases × 5 attempts · pass rate 85.0% → 75.0%\n" in md
    assert "\npass@5 100.0% → 100.0% · pass^5 75.0% → 50.0%\n" in md
    assert "### Newly failing cases (1)" in md
    assert (
        "These fail significantly more often than in the baseline (one-sided "
        "Fisher exact test, p ≤ 0.05): regressions, not noise."
    ) in md
    assert "- Passed 1 of 5 attempts (baseline: 5 of 5), p = 0.024" in md
    # The fix command starts from a failing attempt's trace.
    broke = _trace("broke", "current-1")
    assert f"aeg fix from-trace {broke} --dataset {DATASET}" in md
    assert "### Flaky cases (2)" in md
    assert "They are reported and do not block (`repeats.flaky: warn`)." in md
    assert (
        "| `wobbly` | 5/5 | 4/5 | 0.5 | newly flaky: passed every attempt in "
        "the baseline |"
    ) in md
    assert (
        "| `flaky` | 3/5 | 2/5 | 0.5 | flaky: intermittent in the baseline too |" in md
    )
    assert "| `broke` | ✅ 5/5 | ❌ 1/5 | newly failing |" in md
    assert "| `fixed` | ❌ 2/5 | ✅ 5/5 | fixed |" in md
    assert "| `pass_all_k` | 75.0% | 50.0% | -25.0 pp |" in md

    strict = GateConfig(metrics={}, repeats=RepeatRules(flaky="fail"))
    md = to_markdown(evaluate(current, baseline, strict), current, baseline)
    assert "They block the merge (`repeats.flaky: fail`)." in md


def test_markdown_report_for_a_complete_flip_with_two_attempts():
    baseline = _repeated_report({"a": 2}, attempts=2, run_id="base")
    current = _repeated_report({"a": 0}, attempts=2)
    result = evaluate(current, baseline, GateConfig(metrics={}))
    # p = 1/6 is not significant, but a complete flip is still a regression,
    # described as one rather than as a test result.
    assert result.new_failures[0].p_value == pytest.approx(1 / 6)
    assert result.blocking == ["1 case that passed in the baseline now fails: `a`"]
    md = to_markdown(result, current, baseline)
    assert "These passed in the baseline and fail now.\n" in md
    assert "- Passed 0 of 2 attempts (baseline: 2 of 2), p = 0.17" in md


def test_json_report_for_repeated_runs():
    baseline, current = _flaky_runs()
    data = json.loads(to_json(evaluate(current, baseline, GateConfig(metrics={}))))
    assert [c["case_id"] for c in data["flaky"]] == ["wobbly", "flaky"]
    assert data["repeats"] == {"alpha": 0.05, "flaky": "warn"}
    broke = data["new_failures"][0]
    assert (broke["passes"], broke["attempts"]) == (1, 5)
    assert (broke["baseline_passes"], broke["baseline_attempts"]) == (5, 5)
    assert broke["p_value"] == pytest.approx(6 / 252)


# --- CLI ---------------------------------------------------------------------- #


def _write_runs(tmp_path: Path) -> tuple[Path, Path, Path]:
    baseline, current = _regressed()
    baseline.save(tmp_path / "baseline.json")
    current.save(tmp_path / "current.json")
    clean = _report(_case("refund-1"), _case("refund-2"), _case("shipping-1"))
    clean.save(tmp_path / "clean.json")
    return (
        tmp_path / "baseline.json",
        tmp_path / "current.json",
        tmp_path / "clean.json",
    )


def test_cli_exit_codes(tmp_path):
    baseline, current, clean = _write_runs(tmp_path)
    md, js = tmp_path / "out" / "gate.md", tmp_path / "out" / "gate.json"

    ok = runner.invoke(
        app, ["gate", "run", "--report", str(clean), "--baseline", str(baseline)]
    )
    assert ok.exit_code == 0, ok.output
    assert "Eval gate passed" in ok.output

    failed = runner.invoke(
        app,
        [
            "gate",
            "run",
            "--report",
            str(current),
            "--baseline",
            str(baseline),
            "--markdown",
            str(md),
            "--json",
            str(js),
            "--dataset",
            DATASET,
        ],
    )
    assert failed.exit_code == 1, failed.output
    assert "Eval gate failed" in failed.output
    trace_id = _trace("refund-2", "current")
    assert f"aeg fix from-trace {trace_id} --dataset {DATASET}" in failed.output
    assert md.read_text().startswith("## ❌ Eval gate failed")
    assert json.loads(js.read_text())["passed"] is False

    missing = runner.invoke(app, ["gate", "run", "--report", str(tmp_path / "nope")])
    assert missing.exit_code == 2 and "not found" in missing.output
    no_flag = runner.invoke(app, ["gate", "run"])
    assert no_flag.exit_code == 2
    bad_config = runner.invoke(
        app,
        ["gate", "run", "--report", str(clean), "--config", str(tmp_path / "x.yml")],
    )
    assert bad_config.exit_code == 2
    (tmp_path / "v9.yaml").write_text("version: 9\n")
    future = runner.invoke(
        app,
        ["gate", "run", "--report", str(clean), "--config", str(tmp_path / "v9.yaml")],
    )
    assert future.exit_code == 2 and "not supported" in future.output
    (tmp_path / "junk.json").write_text("{not json")
    junk = runner.invoke(app, ["gate", "run", "--report", str(tmp_path / "junk.json")])
    assert junk.exit_code == 2


def test_cli_config_and_missing_baseline(tmp_path):
    _, current, _ = _write_runs(tmp_path)
    config = tmp_path / "gate.yaml"
    config.write_text(yaml.safe_dump({"metrics": {"pass_rate": {"min": 0.9}}}))
    result = runner.invoke(
        app, ["gate", "run", "--report", str(current), "--config", str(config)]
    )
    assert result.exit_code == 1  # 66.7% < 90%

    md = tmp_path / "gate.md"
    first_run = runner.invoke(
        app,
        [
            "gate",
            "run",
            "--report",
            str(current),
            "--baseline",
            str(tmp_path / "evals" / "baseline.json"),
            "--markdown",
            str(md),
        ],
    )
    # No baseline yet: a warning, absolute rules only (the default has none).
    assert first_run.exit_code == 0, first_run.output
    assert "not found" in first_run.output
    assert "not found: this is a first run" in md.read_text()


def test_cli_with_repeated_runs(tmp_path):
    baseline, current = _flaky_runs()
    baseline.save(tmp_path / "baseline.json")
    current.save(tmp_path / "current.json")
    md = tmp_path / "gate.md"
    args = ["gate", "run", "--report", str(tmp_path / "current.json")]
    result = runner.invoke(
        app,
        [*args, "--baseline", str(tmp_path / "baseline.json"), "--markdown", str(md)],
        env={"COLUMNS": "200"},
    )
    assert result.exit_code == 1, result.output
    out = result.output
    assert "5 cases × 5 attempts" in out
    assert "pass@5 100.0% → 100.0% · pass^5 75.0% → 50.0%" in out
    assert "newly failing broke (5/5 → 1/5 passed, p 0.024; tool_calls)" in out
    assert "newly flaky wobbly (5/5 → 4/5 passed, p 0.5)" in out
    assert "flaky flaky (3/5 → 2/5 passed, p 0.5)" in out
    assert "### Flaky cases (2)" in md.read_text()

    # Flaky cases block when the config says so.
    config = tmp_path / "gate.yaml"
    config.write_text("metrics: {}\nrepeats: {alpha: 0.01, flaky: fail}\n")
    strict = runner.invoke(
        app,
        [*args, "--baseline", str(tmp_path / "baseline.json"), "--config", str(config)],
        env={"COLUMNS": "200"},
    )
    assert strict.exit_code == 1
    # At alpha 0.01, broke (p 0.024) is flaky too, and blocks as one.
    assert "blocking: 3 flaky cases" in strict.output

    # Against a baseline written before repeats: the exact rule, and a note.
    old = _report(*(_case(i, run="old") for i in ("steady", "broke", "wobbly")))
    old.save(tmp_path / "old.json")
    assert "repeats" not in json.loads((tmp_path / "old.json").read_text())
    mixed = runner.invoke(
        app,
        [*args, "--baseline", str(tmp_path / "old.json")],
        env={"COLUMNS": "200"},
    )
    assert mixed.exit_code == 1
    assert "The baseline made one attempt per case" in mixed.output
    assert "newly failing wobbly (tool_calls)" in mixed.output


def test_cli_baseline_promotion(tmp_path):
    _, _, clean = _write_runs(tmp_path)
    out = tmp_path / "evals" / "baseline.json"
    result = runner.invoke(
        app, ["gate", "baseline", "--report", str(clean), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert RunReport.load(out) == RunReport.load(clean)

    errored = _report(_case("a"), _case("b", False, error="boom"))
    errored.save(tmp_path / "errored.json")
    target = tmp_path / "other.json"
    refused = runner.invoke(
        app,
        [
            "gate",
            "baseline",
            "--report",
            str(tmp_path / "errored.json"),
            "--out",
            str(target),
        ],
    )
    assert refused.exit_code == 1 and "refusing" in refused.output
    assert not target.exists()
    forced = runner.invoke(
        app,
        [
            "gate",
            "baseline",
            "--report",
            str(tmp_path / "errored.json"),
            "--out",
            str(target),
            "--force",
        ],
    )
    assert forced.exit_code == 0 and target.exists()

    _report().save(tmp_path / "empty.json")
    empty = runner.invoke(
        app,
        [
            "gate",
            "baseline",
            "--report",
            str(tmp_path / "empty.json"),
            "--out",
            str(target),
        ],
    )
    assert empty.exit_code == 1 and "no cases" in empty.output
    missing = runner.invoke(
        app, ["gate", "baseline", "--report", str(tmp_path / "nope.json")]
    )
    assert missing.exit_code == 2


def test_cli_baseline_refuses_a_repeated_run_with_an_errored_attempt(tmp_path):
    tries = [
        _case("a", False).all_attempts[0],  # failed, no error: the one shown
        _case("a", False, error="TimeoutError: tool server").all_attempts[0],
        _case("a").all_attempts[0],
    ]
    report = _report(CaseResult.from_attempts("a", tries), repeats=3)
    assert report.cases[0].run.error is None
    report.save(tmp_path / "r.json")
    refused = runner.invoke(
        app,
        [
            "gate",
            "baseline",
            "--report",
            str(tmp_path / "r.json"),
            "--out",
            str(tmp_path / "b.json"),
        ],
    )
    assert refused.exit_code == 1 and "(a)" in refused.output


# --- the GitHub Action and the example workflow --------------------------------- #


def test_action_passes_inputs_through_env_only():
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    assert action["name"] == "agent-eval-gates gate"
    assert action["inputs"]["report"]["required"] is True
    assert action["inputs"]["comment"]["default"] == "true"
    assert {"passed", "markdown-path"} <= set(action["outputs"])
    steps = action["runs"]["steps"]
    assert steps[0]["uses"].startswith("astral-sh/setup-uv@d4b2f3b6")
    for step in steps:
        # `${{ inputs.* }}` inside a script would be shell injection.
        assert "${{" not in step.get("run", ""), step["name"]


def test_example_workflow_uses_the_action():
    workflow = yaml.safe_load(
        (ROOT / "examples" / "github-action" / "eval-gate.yml").read_text()
    )
    assert workflow["permissions"]["pull-requests"] == "write"
    steps = workflow["jobs"]["gate"]["steps"]
    gate = next(s for s in steps if "agent-eval-gates@" in s.get("uses", ""))
    assert gate["uses"] == "himanshu22500/agent-eval-gates@v0"
    assert gate["with"]["report"] == "runs/current.json"
