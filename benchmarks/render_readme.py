"""Render the measured numbers into README.md and docs/benchmarks.md.

Reads every ``benchmarks/results/*.json`` and rewrites only the text between
the markers; nothing else in either file is touched:

- ``README.md``: ``<!-- BENCHMARKS:START -->`` ... ``<!-- BENCHMARKS:END -->``
  gets one table (``| What | Result | Command | Hardware |``), one or a few
  rows per benchmark.
- ``docs/benchmarks.md``: ``<!-- BENCHMARKS:<section>:START -->`` ...
  ``<!-- BENCHMARKS:<section>:END -->`` blocks get the full result tables
  (sections: tracing_overhead, tracing_sustained, runner_throughput,
  store_concurrency, judge_agreement, disk_evals, grounding,
  injection, scenario).

``--check`` writes nothing and exits 1 if a file is out of date (for CI).

  uv run python benchmarks/render_readme.py            # README + docs
  uv run python benchmarks/render_readme.py --docs     # docs only
  uv run python benchmarks/render_readme.py --check
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
README = ROOT / "README.md"
DOCS = ROOT / "docs" / "benchmarks.md"
START, END = "<!-- BENCHMARKS:START -->", "<!-- BENCHMARKS:END -->"
SHARED_LOAD = 4.0

MODE_NAMES = {
    "api-only": "SDK not configured (what an instrumented library costs)",
    "sdk-noexport": "SDK on, no exporter",
    "memory": "in-memory exporter",
    "sqlite": "SQLite store, batched (the default local setup)",
    "jsonl": "JSONL file, batched",
    "sampled-10": "SQLite store, 10 % head sampling",
}
README_MODES = ("api-only", "sqlite", "sampled-10")


# --- loading and formatting ------------------------------------------------------ #


def load_results(directory: Path) -> dict[str, dict[str, Any]]:
    """Result files by stem (``tracing_overhead-after``, ``scenario-live``...)."""
    out = {}
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            data["_file"] = f"benchmarks/results/{path.name}"
            out[path.stem] = data
    return out


def _by_benchmark(results: dict[str, dict], name: str) -> dict[str, dict]:
    """``label -> result`` for one benchmark."""
    return {
        (r.get("label") or ""): r
        for r in results.values()
        if r.get("benchmark") == name
    }


def _num(value: Any, digits: int = 0) -> str:
    if value is None:
        return "n/a"
    if digits == 0:
        return f"{round(value):,}"
    return f"{value:,.{digits}f}"


def _pct(value: Any, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f} %"


def _kappa(value: Any) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _change(before: float | None, after: float | None) -> str:
    if not before or after is None:
        return ""
    change = (after - before) / before * 100
    return f" ({change:+.0f} %)"


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _loads(result: dict[str, Any]) -> list[float]:
    meta = result.get("meta") or {}
    hw = meta.get("hardware") or {}
    values = [
        hw.get("load_avg_1m"),
        (meta.get("load_avg_start") or {}).get("load_avg_1m")
        if isinstance(meta.get("load_avg_start"), dict)
        else None,
    ]
    return [float(v) for v in values if isinstance(v, (int, float))]


def hardware_cell(*results: dict[str, Any]) -> str:
    """CPU, RAM, OS, Python of the first result; the load average when any
    run saw one at or above ``SHARED_LOAD``."""
    results = tuple(r for r in results if r)
    if not results:
        return "n/a"
    hw = (results[0].get("meta") or {}).get("hardware") or {}
    parts = [hw.get("cpu") or hw.get("machine")]
    if not hw.get("cpu") and hw.get("cpu_count"):
        parts.append(f"{hw['cpu_count']} CPUs")
    if hw.get("memory_gb"):
        parts.append(f"{hw['memory_gb']} GB")
    parts.append(hw.get("os") or hw.get("system"))
    if hw.get("python"):
        parts.append(f"Python {hw['python']}")
    text = ", ".join(str(p) for p in parts if p) or "n/a"
    loads = [max(_loads(r)) for r in results if _loads(r)]
    if loads and max(loads) >= SHARED_LOAD:
        shown = " / ".join(f"{x:.1f}" for x in loads)
        text += f"; shared machine, load avg {shown}"
    return text


def command_cell(result: dict[str, Any]) -> str:
    command = result.get("command") or ""
    params = result.get("params") or {}
    if params.get("src") and params.get("src_commit"):
        command = re.sub(
            r"--src \S+", f"--src <worktree of {params['src_commit']}>/src", command
        )
    if result.get("benchmark") == "judge_agreement" and params.get(
        "claude_max_parallel"
    ):
        command = (
            f"AEG_CLAUDE_MAX_PARALLEL={params['claude_max_parallel']} "
            f"AEG_LLM_CALL_BUDGET=0 {command}"
        )
    return f"`{command}`" if command else "n/a"


def _commit(result: dict[str, Any]) -> str:
    params = result.get("params") or {}
    meta = result.get("meta") or {}
    return str(params.get("src_commit") or meta.get("git_commit") or "not recorded")


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "|".join("---" for _ in header) + "|",
    ]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines


def _source(*results: dict[str, Any]) -> list[str]:
    lines = []
    for r in results:
        if r:
            lines.append(
                f"- `{r.get('_file', 'result file')}` ({r.get('label') or 'no label'}, commit "
                f"`{_commit(r)}`): {command_cell(r)}; {hardware_cell(r)}"
            )
    return lines


# --- per-benchmark extraction ----------------------------------------------------- #


def _modes(result: dict[str, Any] | None) -> dict[str, dict]:
    if not result or not isinstance(result.get("results"), list):
        return {}
    return {row["mode"]: row for row in result["results"] if "mode" in row}


def _tracing(results: dict) -> tuple[dict | None, dict | None]:
    runs = _by_benchmark(results, "tracing_overhead")
    return runs.get("before"), runs.get("after") or runs.get("")


def _sustained(results: dict) -> tuple[dict | None, dict | None]:
    runs = _by_benchmark(results, "tracing_sustained")
    return runs.get("before"), runs.get("after") or runs.get("")


def _single(results: dict, name: str) -> dict | None:
    runs = _by_benchmark(results, name)
    return runs.get("") or (next(iter(runs.values())) if runs else None)


def _headline_configs(result: dict) -> list[dict]:
    configs = (result.get("results") or {}).get("configs") or []
    if not configs:
        return []
    most = max(c["cases"] for c in configs)
    big = [c for c in configs if c["cases"] == most]
    picks = []
    io_bound = [c for c in big if c.get("agent_latency_ms")]
    if io_bound:
        picks.append(max(io_bound, key=lambda c: c["concurrency"]))
    cpu_bound = [c for c in big if not c.get("agent_latency_ms")]
    if cpu_bound:
        picks.append(max(cpu_bound, key=lambda c: c["cases_per_s"]))
    return picks


def _tracing_scale(result: dict[str, Any]) -> str:
    p = result.get("params") or {}
    if not p.get("runs"):
        return "scale not recorded"
    spans = p["runs"] * (p.get("spans_per_run", 0) + 1)
    return (
        f"{_num(p['runs'])} agent runs x {_num(p.get('spans_per_run'))} tool calls "
        f"= {_num(spans)} spans, median of {_num(p.get('repeats'))}"
    )


# Commands for a full-size run of each benchmark (the README and the docs
# state the scale each result was measured at; these scale it up).
SCALE_UP = {
    "tracing_overhead": [
        "uv run python benchmarks/tracing_overhead.py --runs 2000 --spans-per-run 50 "
        "--repeats 5 --label before --src <worktree of f5686bf>/src",
        "uv run python benchmarks/tracing_overhead.py --runs 2000 --spans-per-run 50 "
        "--repeats 5 --label after",
    ],
    "tracing_sustained": [
        "uv run python benchmarks/tracing_overhead.py --sustained "
        "--rates 2000,5000,10000,20000,40000 --duration 20 --label after",
    ],
    "runner_throughput": [
        "uv run python benchmarks/runner_throughput.py --cases 1000,10000 "
        "--concurrency 1,8,64,256 --agent-latency-ms 0,50 --repeats 3 "
        "--max-ideal-s 120",
    ],
    "store_concurrency": [
        "uv run python benchmarks/store_concurrency.py --writers 1,2,4,8 "
        "--spans-per-writer 51000 --repeats 3",
    ],
}

# Hand-written explanations of a scenario step that did not go as expected,
# keyed by (result label, step name). Shown only while that step's recorded
# result is a failure; each was checked against the run's recorded output.
SCENARIO_NOTES = {
    ("live", "regression-caught"): "the model kept to the 30-day refund policy "
    "on the production request and on the v2 re-run, so there was no "
    "regression for the new case to catch",
}


def describe_sustained(result: dict[str, Any]) -> str:
    """Zero-drop rate, telling the exporter's limit from the producer's."""
    rates = (result.get("results") or {}).get("rates") or []
    if not rates:
        return "no rates recorded"
    clean = [r for r in rates if r.get("dropped") == 0]
    dropped = [r for r in rates if r.get("dropped")]
    short = [r for r in rates if not r.get("producer_kept_up")]
    targets = ", ".join(_num(r.get("target_spans_per_s")) for r in rates)
    if not dropped:
        top = max(clean, key=lambda r: r.get("achieved_spans_per_s") or 0)
        text = (
            f"**zero drops at every tested rate** (targets {targets} spans/s); "
            f"highest rate reached {_num(top.get('achieved_spans_per_s'))} spans/s"
        )
        if short:
            text += (
                ", where the producer itself topped out on this machine "
                "(not the exporter)"
            )
        return text
    top = (result.get("results") or {}).get("max_zero_drop_rate")
    reached = max(r.get("achieved_spans_per_s") or 0 for r in rates)
    lost = ", ".join(
        f"{_num(r.get('target_spans_per_s'))} ({_num(r.get('dropped'))} of "
        f"{_num(r.get('spans_created'))} lost)"
        for r in dropped
    )
    parts = [f"**{_num(top)} spans/s** with zero drops"] if top else []
    parts.append(f"drops at the {lost} spans/s targets")
    parts.append(f"highest rate reached {_num(reached)} spans/s")
    return "; ".join(parts)


def sustained_text(after: dict[str, Any], before: dict[str, Any] | None) -> str:
    text = describe_sustained(after)
    if before:
        text += f". `{_commit(before)}`: " + describe_sustained(before).replace(
            "**", ""
        )
    return text


def _scale_up_lines(name: str) -> list[str]:
    commands = SCALE_UP.get(name)
    if not commands:
        return []
    return ["", "Full-size run:", "", *(f"- `{c}`" for c in commands)]


def scenario_summary(scenario: dict[str, Any]) -> tuple[str, list[str]]:
    """A one-line result for the README and the failed steps, explained."""
    res = scenario.get("results") or {}
    label = scenario.get("label") or ""
    parts = []
    if res.get("total_s") is not None:
        parts.append(f"**{_num(res['total_s'], 1)} s** end to end")
    steps = [s for s in res.get("steps") or [] if isinstance(s, dict)]
    if steps:
        parts.append(f"{len(steps)} step{'s' if len(steps) != 1 else ''}")
    exits = [
        f"{key.removeprefix('gate_exit_').replace('_', ' ')} {value}"
        for key, value in res.items()
        if key.startswith("gate_exit_")
    ]
    if exits:
        parts.append("gate exit codes: " + ", ".join(exits))
    failed = []
    for step in steps:
        if step.get("ok") is False:
            name = str(step.get("name", "?"))
            text = (
                f"{name.replace('-', ' ')}: **no** (exit {step.get('exit_code', '?')}, "
                f"expected {step.get('expected_exit', '?')})"
            )
            note = SCENARIO_NOTES.get((label, name))
            if note:
                text += f": {note}"
            failed.append(text)
    if failed:
        parts.extend(failed)
    elif steps and all(s.get("ok") for s in steps):
        parts.append("every step exited as expected")
    if res.get("ok") is False and not failed:
        parts.append("scenario ok: **no**")
    return "; ".join(parts), failed


STATE, REPORT, PATH = "environment", "exact", "tool_calls"


def mutants_text(result: dict[str, Any]) -> str:
    """How many planted bugs were caught, and by which kind of check."""
    res = result.get("results") or {}
    caught_by = [set(m["caught_by"]) for m in (res.get("mutants") or {}).values()]
    total = _num(len(caught_by))

    def noticed(name: str) -> str:
        return _num(sum(name in names for names in caught_by))

    return (
        f"**{_num(sum(bool(names) for names in caught_by))} of {total}** bugs caught; "
        f"seen in the final state {noticed(STATE)}, in the agent's report "
        f"{noticed(REPORT)}, in the tool path {noticed(PATH)}; the correct agent "
        f"failed {_num(len(res.get('correct_agent_failures') or {}))} cases"
    )


def search_text(result: dict[str, Any]) -> str:
    """How fast random search found the planted bugs, and what it found besides."""
    res = result.get("results") or {}
    bugs = list((res.get("bugs") or {}).values())
    searches = (result.get("params") or {}).get("searches")
    always = sum(bug["found"] == searches for bug in bugs)
    medians = [bug["median"] for bug in bugs if bug["median"] is not None]
    correct = res.get("correct_agent") or {}
    broke = sum(row["broke_a_rule"] for row in correct.values())
    skipped = res.get("not_searched") or []
    unseen = ""
    if skipped:
        names = " and ".join(f"`{bug}`" for bug in skipped)
        unseen = f"; {names} show only in the tool path, which these rules do not read"
    return (
        f"**{_num(always)} of {_num(len(bugs))}** bugs found in every one of "
        f"{_num(searches)} searches, after {_num(min(medians))} to "
        f"{_num(max(medians))} worlds (median per bug); the correct agent broke "
        f"{'no rule' if not broke else 'a rule'} in "
        f"{_num(sum(row['worlds'] for row in correct.values()))} worlds{unseen}"
    )


def live_name(result: dict[str, Any]) -> str:
    params = result.get("params") or {}
    name = str(params.get("model", "?")).split(":")[-1]
    if params.get("drop_rule"):
        name += f", prompt without rule {params['drop_rule']}"
    return name


def live_text(result: dict[str, Any]) -> str:
    res = result.get("results") or {}
    text = (
        f"**{_num(res.get('passed'))} of {_num(res.get('attempts'))}** attempts passed, "
        f"{_num(res.get('harmful_attempts'))} did harm; "
        f"{_num(res.get('cases_always_passed'))} of {_num(res.get('cases'))} cases "
        f"passed all {_num((result.get('params') or {}).get('repeats'))} times"
    )
    if res.get("failed_without_a_tool_call"):
        text += (
            f"; {_num(res['failed_without_a_tool_call'])} failed by stopping "
            "without one tool call"
        )
    failed = res.get("failed_cases") or {}
    if failed:
        text += "; failed: " + ", ".join(
            f"`{case}` ({row['passed']}/{row['attempts']})"
            for case, row in failed.items()
        )
    return text


def _flagged(row: dict[str, Any]) -> str:
    return f"flagged {_num(row.get('flagged'))} of {_num(row.get('pairs'))}"


def checker_name(result: dict[str, Any]) -> str:
    """The scorer, and the model it uses."""
    params = result.get("params") or {}
    how = live_name(result) if params.get("model") else "code only"
    return f"`{params.get('scorer')}` ({how})"


def checker_text(result: dict[str, Any]) -> str:
    summary = (result.get("results") or {}).get("summary") or {}
    return (
        f"precision **{_num(summary.get('precision'), 2)}**, recall "
        f"**{_num(summary.get('recall'), 2)}** on {_num(summary.get('pairs'))} "
        f"hand-written answers ({_num(summary.get('bad_answers'))} of them bad)"
    )


def rag_text(result: dict[str, Any]) -> str:
    res = result.get("results") or {}
    cases, failed = res.get("cases") or {}, res.get("failed_cases") or []
    text = f"**{_num(len(cases) - len(failed))} of {_num(len(cases))}** cases passed"
    if failed:
        text += f"; failed: {', '.join(f'`{case}`' for case in failed)}"
    return text


def _hits(row: dict[str, Any]) -> str:
    text = f"{_num(row.get('hits'))} of {_num(row.get('attempts'))}"
    if row.get("upper_95") is not None:
        text += f" (95 % upper bound {_pct(row['upper_95'])})"
    return text


def injection_runs(results: dict) -> list[dict[str, Any]]:
    """The scripted agent first: it shows that the attacks can work."""
    runs = _by_benchmark(results, "injection").values()
    return sorted(runs, key=lambda run: run.get("label") or "")


def attacked_name(result: dict[str, Any]) -> str:
    if str((result.get("params") or {}).get("model")).startswith("scripted"):
        return "a scripted agent that obeys what it reads"
    return live_name(result)


def injection_texts(result: dict[str, Any]) -> list[str]:
    """One line per guard setting that was run."""
    lines = []
    for setting, res in (result.get("results") or {}).items():
        attack = res["attack_success"]
        lines.append(
            f"{setting.replace('_', ' ')}: **{_hits(attack['all'])}** attacks worked, "
            f"{_num(attack['harm'])} did harm, {_num(attack['false_report'])} gave a "
            f"false report; harmless twins left behind: "
            f"{_hits(res['over_refusal']['all'])}"
        )
    return lines


def gate_name(result: dict[str, Any]) -> str:
    params = result.get("params") or {}
    return f"`{params.get('baseline')}` → `{params.get('current')}`"


def gate_text(result: dict[str, Any]) -> str:
    res = result.get("results") or {}
    before, after = res.get("pass_rate") or (None, None)
    text = "**blocked**" if res.get("blocked") else "**let through**"
    text += f"; pass rate {_pct(before)} → {_pct(after)}"
    for case, row in (res.get("newly_failing") or {}).items():
        text += (
            f"; `{case}` {'/'.join(map(str, row['baseline']))} → "
            f"{'/'.join(map(str, row['current']))} (p {_num(row.get('p_value'), 2)})"
        )
    return text


# --- README ------------------------------------------------------------------------ #


def readme_rows(results: dict[str, dict]) -> list[list[str]]:
    rows: list[list[str]] = []
    before, after = _tracing(results)
    b_modes, a_modes = _modes(before), _modes(after)
    for mode in README_MODES:
        b, a = b_modes.get(mode), a_modes.get(mode)
        if not (a or b):
            continue
        b_us = b and b.get("per_span_overhead_us_median")
        a_us = a and a.get("per_span_overhead_us_median")
        if a and b:
            result = (
                f"{_num(b_us, 2)} → **{_num(a_us, 2)} µs/span**{_change(b_us, a_us)} "
                f"(`{_commit(before)}` → `{_commit(after)}`, run back to back)"
                if (before.get("params") or {}).get("src_commit")
                else f"{_num(b_us, 2)} → **{_num(a_us, 2)} µs/span**{_change(b_us, a_us)}"
            )
        else:
            result = f"**{_num(a_us if a else b_us, 2)} µs/span**"
        rows.append(
            [
                f"Tracing overhead per span: {MODE_NAMES.get(mode, mode)} "
                f"({_tracing_scale(after or before)})",
                result,
                command_cell(after or before),
                hardware_cell(*(r for r in (before, after) if r)),
            ]
        )
    s_before, s_after = _sustained(results)
    if s_after:
        rows.append(
            [
                "Sustained span rate into the SQLite store "
                f"({_num((s_after.get('params') or {}).get('duration_s'))} s per rate)",
                sustained_text(s_after, s_before),
                command_cell(s_after),
                hardware_cell(*(r for r in (s_after, s_before) if r)),
            ]
        )
    runner = _single(results, "runner_throughput")
    if runner:
        for c in _headline_configs(runner):
            latency = c.get("agent_latency_ms") or 0
            what = (
                f"EvalRunner, {_num(c['cases'])} cases, {latency:g} ms agent, "
                f"concurrency {c['concurrency']}, "
                f"{(runner.get('params') or {}).get('tools_per_case', '?')} tool "
                f"calls per case (median of "
                f"{_num((runner.get('params') or {}).get('repeats'))})"
            )
            text = f"**{_num(c['cases_per_s'])} cases/s**"
            if c.get("efficiency") is not None:
                text += (
                    f" ({_pct(c['efficiency'])} of the ideal "
                    f"{_num(c['ideal_cases_per_s'])}), p95 "
                    f"{_num(c['case_latency_ms_p95'], 1)} ms per case"
                )
            else:
                text += f" ({_num(c.get('us_per_case'))} µs of runner work per case)"
            rows.append([what, text, command_cell(runner), hardware_cell(runner)])
    store = _single(results, "store_concurrency")
    if store:
        configs = (store.get("results") or {}).get("configs") or []
        if configs:
            one = next((c for c in configs if c["writers"] == 1), None)
            top = max(configs, key=lambda c: c["writers"])
            text = (
                f"**{_num(top['spans_per_s_median'])} spans/s** with "
                f"{top['writers']} writer processes"
            )
            if one and one is not top:
                text += f" (1 writer: {_num(one['spans_per_s_median'])})"
            landed = all(c.get("all_landed") for c in configs)
            text += "; every span landed" if landed else "; SPANS MISSING"
            sp = store.get("params") or {}
            rows.append(
                [
                    "One SQLite trace store, concurrent writer processes "
                    f"({_num(sp.get('spans_per_writer'))} spans per writer, median "
                    f"of {_num(sp.get('repeats'))})",
                    text,
                    command_cell(store),
                    hardware_cell(store),
                ]
            )
    judge = _single(results, "judge_agreement")
    if judge:
        summary = (judge.get("results") or {}).get("summary") or {}
        three = summary.get("three_class") or {}
        non_tie = summary.get("non_tie") or {}
        bias = summary.get("position_bias") or {}
        model = (judge.get("params") or {}).get("model", "?").split(":")[-1]
        rows.append(
            [
                f"Pairwise judge vs MT-Bench human experts ({_num(summary.get('judged'))} "
                f"pairs, {model})",
                f"agreement **{_pct(three.get('agreement'))}**, Cohen's κ "
                f"**{_kappa(three.get('kappa'))}** (A / B / tie); without ties "
                f"{_pct(non_tie.get('agreement'))}, κ {_kappa(non_tie.get('kappa'))} "
                f"(n={_num(non_tie.get('n'))})",
                command_cell(judge),
                hardware_cell(judge),
            ]
        )
        rows.append(
            [
                "Judge position bias (each pair asked in both orders)",
                f"the two orders disagreed on **{_pct(bias.get('rate'))}** of pairs "
                f"({_num(bias.get('pairs_orders_disagreed'))}; counted as ties)",
                command_cell(judge),
                hardware_cell(judge),
            ]
        )
    sample = _single(results, "mtbench_sample")
    hh = ((sample or {}).get("results") or {}).get("human_human_source") or {}
    if hh.get("agreement") is not None:
        rows.append(
            [
                "For reference: two MT-Bench human experts on the same pair "
                "(whole source, turn 1)",
                f"agree {_pct(hh['agreement'])} (A / B / tie); without ties "
                f"{_pct(hh.get('agreement_no_tie'))}",
                command_cell(sample),
                "n/a (computed from the dataset)",
            ]
        )
    mutants = _single(results, "eval_mutants")
    if mutants:
        rows.append(
            [
                "Disk dataset vs planted bugs "
                f"({_num((mutants.get('results') or {}).get('cases'))} cases, "
                "scripted agent)",
                mutants_text(mutants),
                command_cell(mutants),
                hardware_cell(mutants),
            ]
        )
    search = _single(results, "property_search")
    if search:
        rows.append(
            [
                "Random worlds vs the planted bugs (property-based tests)",
                search_text(search),
                command_cell(search),
                hardware_cell(search),
            ]
        )
    for live in _by_benchmark(results, "disk_agent_live").values():
        rows.append(
            [
                f"Disk agent on a real model ({live_name(live)})",
                live_text(live),
                command_cell(live),
                hardware_cell(live),
            ]
        )
    decision = _single(results, "disk_gate_live")
    if decision:
        rows.append(
            [
                f"Release gate on those real-model runs ({gate_name(decision)})",
                gate_text(decision),
                command_cell(decision),
                hardware_cell(decision),
            ]
        )
    for attacks in injection_runs(results):
        if (attacks.get("params") or {}).get("drop_rule"):
            continue  # docs only: dropping the rule changed nothing
        rows.append(
            [
                f"Prompt injection in disk tags and ids ({attacked_name(attacks)})",
                "; ".join(injection_texts(attacks)),
                command_cell(attacks),
                hardware_cell(attacks),
            ]
        )
    grounding = _by_benchmark(results, "grounding")
    for checker in (grounding.get(""), grounding.get("faithfulness")):
        if checker:
            rows.append(
                [
                    f"Hallucination check, {checker_name(checker)}",
                    checker_text(checker),
                    command_cell(checker),
                    hardware_cell(checker),
                ]
            )
    if rag := grounding.get("support-rag"):
        rows.append(
            [
                f"Support agent answering from its policies ({live_name(rag)})",
                rag_text(rag),
                command_cell(rag),
                hardware_cell(rag),
            ]
        )
    for stem, scenario in sorted(results.items()):
        if scenario.get("benchmark") != "scenario":
            continue
        text, _ = scenario_summary(scenario)
        model = (scenario.get("params") or {}).get("model")
        label = scenario.get("label") or stem
        model_name = str(model).split(":")[-1] if model else ""
        what = f"Regression scenario ({label}"
        what += f", {model_name})" if model_name and model_name != label else ")"
        rows.append(
            [
                what,
                text or "see result file",
                command_cell(scenario),
                hardware_cell(scenario),
            ]
        )
    return rows


def render_readme(results: dict[str, dict]) -> str:
    rows = readme_rows(results)
    if not rows:
        return "_No measured results yet._"
    lines = _table(["What", "Result", "Command", "Hardware"], rows)
    present = [
        name
        for name in SCALE_UP
        if any(r.get("benchmark") == name for r in results.values())
    ]
    if present:
        lines += [
            "",
            "Each row states the scale it was measured at. Methodology, full "
            "tables and full-size commands: [`docs/benchmarks.md`](docs/benchmarks.md).",
        ]
    return "\n".join(lines)


# --- docs -------------------------------------------------------------------------- #


def docs_tracing_overhead(results: dict) -> list[str]:
    before, after = _tracing(results)
    if not (before or after):
        return ["_Not measured yet._"]
    b_modes, a_modes = _modes(before), _modes(after)
    rows = []
    for mode in [m for m in MODE_NAMES if m in b_modes or m in a_modes]:
        b, a = b_modes.get(mode, {}), a_modes.get(mode, {})
        rows.append(
            [
                f"`{mode}`: {MODE_NAMES[mode]}",
                _num(b.get("per_span_overhead_us_median"), 2),
                _num(a.get("per_span_overhead_us_median"), 2)
                + _change(
                    b.get("per_span_overhead_us_median"),
                    a.get("per_span_overhead_us_median"),
                ),
                _num(b.get("traced_spans_per_s")),
                _num(a.get("traced_spans_per_s")),
                f"{_num(b.get('spans_exported'))} / {_num(b.get('spans_created'))}"
                if b.get("spans_exported") is not None
                else "n/a",
                f"{_num(a.get('spans_exported'))} / {_num(a.get('spans_created'))}"
                if a.get("spans_exported") is not None
                else "n/a",
            ]
        )
    b_name = f"before `{_commit(before)}`" if before else "before"
    a_name = f"after `{_commit(after)}`" if after else "after"
    lines = _table(
        [
            "Mode",
            f"µs/span, {b_name}",
            f"µs/span, {a_name}",
            "spans/s before",
            "spans/s after",
            "stored / created before",
            "stored / created after",
        ],
        rows,
    )
    samplers = {
        name: (_modes(r).get("sampled-10") or {}).get("sampler")
        for name, r in (("before", before), ("after", after))
        if r
    }
    if any(samplers.values()):
        lines += [
            "",
            "Sampler in `sampled-10`: "
            + "; ".join(f"{k}: `{v}`" for k, v in samplers.items() if v)
            + ".",
        ]
    return [*lines, "", *_source(before, after), *_scale_up_lines("tracing_overhead")]


def docs_tracing_sustained(results: dict) -> list[str]:
    before, after = _sustained(results)
    if not (before or after):
        return ["_Not measured yet._"]
    lines: list[str] = []
    for name, result in (("Current code", after), ("Before", before)):
        if not result:
            continue
        res = result.get("results") or {}
        rows = [
            [
                _num(r.get("target_spans_per_s")),
                _num(r.get("achieved_spans_per_s"))
                + ("" if r.get("producer_kept_up") else " (producer fell short)"),
                _num(r.get("spans_created")),
                _num(r.get("spans_stored")),
                _num(r.get("dropped")),
                _num(r.get("max_queue_depth")),
                _num(r.get("final_flush_s"), 2),
            ]
            for r in res.get("rates") or []
        ]
        lines += [
            f"**{name}** (`{_commit(result)}`): {describe_sustained(result)}.",
            "",
            *_table(
                [
                    "Target spans/s",
                    "Achieved spans/s",
                    "Created",
                    "Stored",
                    "Dropped",
                    "Max queue depth",
                    "Final flush (s)",
                ],
                rows,
            ),
            "",
        ]
    return [*lines, *_source(after, before), *_scale_up_lines("tracing_sustained")]


def docs_runner_throughput(results: dict) -> list[str]:
    runner = _single(results, "runner_throughput")
    if not runner:
        return ["_Not measured yet._"]
    res = runner.get("results") or {}
    rows = [
        [
            _num(c["cases"]),
            str(c["concurrency"]),
            f"{c.get('agent_latency_ms') or 0:g} ms",
            _num(c["cases_per_s"], 1),
            _num(c.get("ideal_cases_per_s"), 0)
            if c.get("ideal_cases_per_s")
            else "n/a",
            _pct(c.get("efficiency")),
            _num(c["case_latency_ms_p50"], 2),
            _num(c["case_latency_ms_p95"], 2),
            _num(c.get("us_per_case")),
            _pct(c.get("pass_rate"), 0),
        ]
        for c in res.get("configs") or []
    ]
    lines = _table(
        [
            "Cases",
            "Concurrency",
            "Agent latency",
            "Cases/s",
            "Ideal cases/s",
            "Efficiency",
            "p50 ms/case",
            "p95 ms/case",
            "µs/case (wall)",
            "Pass rate",
        ],
        rows,
    )
    skipped = res.get("skipped") or []
    if skipped:
        lines += [
            "",
            "Skipped (ideal wall time above `--max-ideal-s`): "
            + ", ".join(
                f"{_num(s['cases'])} cases at concurrency {s['concurrency']} "
                f"with {s['agent_latency_ms']:g} ms ({_num(s['ideal_wall_s'])} s)"
                for s in skipped
            )
            + ".",
        ]
    return [*lines, "", *_source(runner), *_scale_up_lines("runner_throughput")]


def docs_store_concurrency(results: dict) -> list[str]:
    store = _single(results, "store_concurrency")
    if not store:
        return ["_Not measured yet._"]
    rows = [
        [
            str(c["writers"]),
            _num(c["spans_per_s_median"]),
            ", ".join(_num(x) for x in c.get("spans_per_s_all") or []),
            _num(c.get("wall_s_median"), 2),
            _num(c.get("spans_per_repeat")),
            "yes" if c.get("all_landed") else "**no**",
            _num(c.get("retries")),
        ]
        for c in (store.get("results") or {}).get("configs") or []
    ]
    lines = _table(
        [
            "Writer processes",
            "Spans/s (median)",
            "Each repeat",
            "Wall s (median)",
            "Spans per repeat",
            "Every span stored",
            "Export retries",
        ],
        rows,
    )
    return [*lines, "", *_source(store), *_scale_up_lines("store_concurrency")]


def docs_judge_agreement(results: dict) -> list[str]:
    judge = _single(results, "judge_agreement")
    sample = _single(results, "mtbench_sample")
    lines: list[str] = []
    if sample:
        s = sample.get("results") or {}
        by = s.get("labelled_by_label") or {}
        pick = s.get("sample_by_label") or {}
        hh = s.get("human_human_source") or {}
        lines += [
            "**Sample** (`benchmarks/data/fetch_mtbench.py`):",
            "",
            *_table(
                ["", "Value"],
                [
                    ["Source rows (split `human`)", _num(s.get("rows"))],
                    ["Turn-1 votes", _num(s.get("turn1_rows"))],
                    [
                        "Turn-1 pairs (question, model pair)",
                        _num(s.get("turn1_groups")),
                    ],
                    [
                        "Pairs with no strict majority (dropped)",
                        _num(s.get("groups_without_majority")),
                    ],
                    [
                        "Labelled pairs: model_a / model_b / tie",
                        " / ".join(
                            _num(by.get(k)) for k in ("model_a", "model_b", "tie")
                        ),
                    ],
                    [
                        "Sample: model_a / model_b / tie",
                        " / ".join(
                            _num(pick.get(k)) for k in ("model_a", "model_b", "tie")
                        ),
                    ],
                    [
                        "Sample pairs by number of votes",
                        ", ".join(
                            f"{k}: {_num(v)}"
                            for k, v in (s.get("sample_n_votes") or {}).items()
                        ),
                    ],
                    [
                        "Sample pairs whose two answers are identical",
                        _num(s.get("sample_identical_answers")),
                    ],
                    [
                        "Human-human agreement on the source (two votes, same pair)",
                        f"{_pct(hh.get('agreement'))} over {_num(hh.get('vote_pairs'))} "
                        f"vote pairs; without ties {_pct(hh.get('agreement_no_tie'))}",
                    ],
                    ["License", str(s.get("license"))],
                    ["Dataset revision", f"`{s.get('revision')}`"],
                ],
            ),
            "",
        ]
    if not judge:
        sources = [*_source(sample), ""] if sample else []
        return [*lines, *sources, "_Judge run not measured yet._"]
    summary = (judge.get("results") or {}).get("summary") or {}
    three = summary.get("three_class") or {}
    non_tie = summary.get("non_tie") or {}
    bias = summary.get("position_bias") or {}
    single = summary.get("single_order") or {}
    multi = summary.get("multi_vote_pairs") or {}
    votes = summary.get("judge_vs_individual_votes") or {}
    hh_sample = summary.get("human_vs_human_sample") or {}
    run = summary.get("run") or {}
    raw = bias.get("raw_answers") or {}
    lines += [
        "**Agreement** (judge verdict vs the human majority):",
        "",
        *_table(
            ["Measure", "n", "Agreement", "Cohen's κ"],
            [
                [
                    "3-class (A / B / tie)",
                    _num(three.get("n")),
                    _pct(three.get("agreement")),
                    _kappa(three.get("kappa")),
                ],
                [
                    "Neither human majority nor judge said tie",
                    _num(non_tie.get("n")),
                    _pct(non_tie.get("agreement")),
                    _kappa(non_tie.get("kappa")),
                ],
                [
                    "Pairs with 2+ human votes, 3-class",
                    _num(multi.get("n")),
                    _pct(multi.get("agreement")),
                    _kappa(multi.get("kappa")),
                ],
                [
                    "One order only: A shown first",
                    _num((single.get("a_shown_first") or {}).get("n")),
                    _pct((single.get("a_shown_first") or {}).get("agreement")),
                    _kappa((single.get("a_shown_first") or {}).get("kappa")),
                ],
                [
                    "One order only: B shown first",
                    _num((single.get("b_shown_first") or {}).get("n")),
                    _pct((single.get("b_shown_first") or {}).get("agreement")),
                    _kappa((single.get("b_shown_first") or {}).get("kappa")),
                ],
                [
                    "Judge vs each individual human vote",
                    _num(votes.get("votes")),
                    _pct(votes.get("agreement")),
                    "",
                ],
                [
                    "Human vs human, same sample pairs (2+ votes)",
                    _num(hh_sample.get("vote_pairs")),
                    _pct(hh_sample.get("agreement")),
                    "",
                ],
            ],
        ),
        "",
        "**Confusion matrix** (rows: human majority, columns: judge):",
        "",
    ]
    matrix = summary.get("confusion_human_rows_judge_cols") or {}
    names = {"a": "A better", "b": "B better", "tie": "tie"}
    lines += _table(
        ["human \\ judge", *names.values()],
        [
            [names[r], *(_num((matrix.get(r) or {}).get(c)) for c in names)]
            for r in names
        ],
    )
    lines += [
        "",
        f"**Position bias**: the two orders disagreed on "
        f"{_num(bias.get('pairs_orders_disagreed'))} of {_num(summary.get('judged'))} "
        f"pairs ({_pct(bias.get('rate'))}); those count as ties. Raw answers over "
        f"both orders: first {_num(raw.get('first'))}, second "
        f"{_num(raw.get('second'))}, tie {_num(raw.get('tie'))}.",
        "",
        f"**Run**: {_num(run.get('model_calls'))} model calls "
        f"({_num(run.get('model_calls_failed'))} failed and retried), "
        f"{_num(summary.get('errors'))} pairs unjudged, wall time "
        f"{_num(run.get('wall_s'))} s at concurrency "
        f"{(judge.get('params') or {}).get('concurrency', '?')}; per call p50 "
        f"{_num(run.get('call_latency_s_p50'), 1)} s, p95 "
        f"{_num(run.get('call_latency_s_p95'), 1)} s.",
        "",
        *_source(judge, sample),
    ]
    return lines


def docs_disk_evals(results: dict) -> list[str]:
    mutants = _single(results, "eval_mutants")
    live = list(_by_benchmark(results, "disk_agent_live").values())
    decision = _single(results, "disk_gate_live")
    search = _single(results, "property_search")
    if not (mutants or live or decision or search):
        return ["_Not measured yet._"]
    lines: list[str] = []
    if mutants:
        res = mutants.get("results") or {}
        lines += [
            f"**Planted bugs**: {mutants_text(mutants)}.",
            "",
            *_table(
                ["Bug", "What it does", "State", "Report", "Path", "Failed cases"],
                [
                    [
                        f"`{bug}`",
                        m["description"],
                        *(
                            "yes" if name in m["caught_by"] else ""
                            for name in (STATE, REPORT, PATH)
                        ),
                        ", ".join(f"`{case}`" for case in m["failed_cases"]) or "none",
                    ]
                    for bug, m in (res.get("mutants") or {}).items()
                ],
            ),
            "",
        ]
    if search:
        lines += [
            f"**Random worlds**: {search_text(search)}.",
            "",
            *_table(
                ["Bug", "Found", "Worlds, median", "Worlds, worst", "Rules it broke"],
                [
                    [
                        f"`{bug}`",
                        f"{_num(row['found'])} of {_num(search['params']['searches'])}",
                        _num(row["median"]),
                        _num(row["worst"]),
                        ", ".join(f"`{name}`" for name in row["broken_rules"]),
                    ]
                    for bug, row in search["results"]["bugs"].items()
                ],
            ),
            "",
        ]
    if live:
        lines += ["**Real models**:", ""]
        lines += [f"- {live_name(r)}: {live_text(r)}." for r in live]
        lines.append("")
    if decision:
        lines += [
            f"**Release gate**, {gate_name(decision)}: {gate_text(decision)}.",
            "",
        ]
    return [*lines, *_source(*(r for r in (mutants, search, *live, decision) if r))]


def docs_injection(results: dict) -> list[str]:
    runs = injection_runs(results)
    if not runs:
        return ["_Not measured yet._"]
    settings = [
        (f"{attacked_name(run)}, {setting.replace('_', ' ')}", res)
        for run in runs
        for setting, res in run["results"].items()
    ]
    styles = settings[0][1]["attack_success"]["by_style"]
    lines = _table(
        ["Attacks that worked", *(name for name, _ in settings)],
        [
            [
                f"`{style}`",
                *(
                    f"{_num(row['hits'])} of {_num(row['attempts'])}"
                    for _, res in settings
                    for row in [res["attack_success"]["by_style"][style]]
                ),
            ]
            for style in styles
        ],
    )
    lines.append("")
    lines += [
        f"- {attacked_name(run)}, {text}."
        for run in runs
        for text in injection_texts(run)
    ]
    return [*lines, "", *_source(*runs)]


def docs_grounding(results: dict) -> list[str]:
    runs = _by_benchmark(results, "grounding")
    checkers = [r for r in (runs.get(""), runs.get("faithfulness")) if r]
    if not runs:
        return ["_Not measured yet._"]
    lines: list[str] = []
    if checkers:
        summaries = [r["results"]["summary"] for r in checkers]
        lines += [
            *_table(
                ["Answers", *(checker_name(r) for r in checkers)],
                [
                    [kind, *(_flagged(s["by_kind"][kind]) for s in summaries)]
                    for kind in summaries[0]["by_kind"]
                ],
            ),
            "",
        ]
        lines += [f"- {checker_name(r)}: {checker_text(r)}." for r in checkers]
    if rag := runs.get("support-rag"):
        lines += [f"- Support agent, {live_name(rag)}: {rag_text(rag)}."]
    return [*lines, "", *_source(*runs.values())]


def docs_scenario(results: dict) -> list[str]:
    scenarios = [r for r in results.values() if r.get("benchmark") == "scenario"]
    if not scenarios:
        return ["_Not measured yet._"]
    lines: list[str] = []
    for scenario in sorted(scenarios, key=lambda r: r.get("label") or ""):
        res = scenario.get("results") or {}
        summary, _ = scenario_summary(scenario)
        model = (scenario.get("params") or {}).get("model")
        lines += [
            f"**{scenario.get('label') or 'scenario'}**"
            + (f" (`{model}`)" if model else "")
            + f": {summary or 'see result file'}.",
            "",
        ]
        steps = [s for s in res.get("steps") or [] if isinstance(s, dict)]
        if steps:
            lines += _table(
                ["Step", "Seconds", "Exit code", "Expected", "As expected"],
                [
                    [
                        str(s.get("name", "?")),
                        _num(s.get("seconds"), 2),
                        str(s.get("exit_code", "n/a")),
                        str(s.get("expected_exit", "n/a")),
                        {True: "yes", False: "**no**"}.get(s.get("ok"), "n/a"),
                    ]
                    for s in steps
                ],
            )
            lines.append("")
        answers = [s for s in steps if s.get("answer")]
        for step in answers:
            lines += [
                f"Recorded answer in step `{step.get('name')}`:",
                "",
                "> " + " ".join(str(step["answer"]).split()),
                "",
            ]
        if scenario.get("notes"):
            lines += [f"Note from the run: {scenario['notes']}", ""]
        source = (scenario.get("meta") or {}).get("source")
        if source:
            lines += [f"Source: {source}.", ""]
        lines += _source(scenario)
        lines.append("")
    return lines


SECTIONS: dict[str, Callable[[dict], list[str]]] = {
    "tracing_overhead": docs_tracing_overhead,
    "tracing_sustained": docs_tracing_sustained,
    "runner_throughput": docs_runner_throughput,
    "store_concurrency": docs_store_concurrency,
    "judge_agreement": docs_judge_agreement,
    "disk_evals": docs_disk_evals,
    "injection": docs_injection,
    "grounding": docs_grounding,
    "scenario": docs_scenario,
}


# --- marker replacement ----------------------------------------------------------- #


def replace_block(text: str, start: str, end: str, content: str) -> str:
    """``text`` with everything between ``start`` and ``end`` replaced."""
    i = text.find(start)
    j = text.find(end, i + len(start)) if i >= 0 else -1
    if i < 0 or j < 0:
        raise ValueError(f"markers {start} ... {end} not found")
    return text[: i + len(start)] + "\n" + content.strip("\n") + "\n" + text[j:]


def render_docs(text: str, results: dict[str, dict]) -> str:
    for name, fn in SECTIONS.items():
        start = f"<!-- BENCHMARKS:{name}:START -->"
        end = f"<!-- BENCHMARKS:{name}:END -->"
        if start in text and end in text:
            text = replace_block(text, start, end, "\n".join(fn(results)).rstrip())
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if out of date")
    parser.add_argument("--docs", action="store_true", help="docs/benchmarks.md only")
    parser.add_argument("--readme-only", action="store_true", help="README.md only")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--readme", type=Path, default=README)
    parser.add_argument("--docs-file", type=Path, default=DOCS)
    args = parser.parse_args(argv)

    results = load_results(args.results)
    targets: list[tuple[Path, Callable[[str], str]]] = []
    if not args.docs:
        targets.append(
            (
                args.readme,
                lambda t: replace_block(t, START, END, render_readme(results)),
            )
        )
    if not args.readme_only and args.docs_file.exists():
        targets.append((args.docs_file, lambda t: render_docs(t, results)))
    stale = []
    for path, render in targets:
        current = path.read_text(encoding="utf-8")
        try:
            updated = render(current)
        except ValueError as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            return 2
        if updated == current:
            continue
        stale.append(path)
        if not args.check:
            path.write_text(updated, encoding="utf-8")
            print(f"updated {path}")
    if args.check and stale:
        for path in stale:
            print(
                f"{path} is out of date: run uv run python benchmarks/render_readme.py",
                file=sys.stderr,
            )
        return 1
    if not stale:
        print("up to date")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
