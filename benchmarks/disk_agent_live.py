"""The disk agent on a real model: every case, several times.

``--drop-rule N`` removes one numbered rule from the agent's prompt first, to
see whether the dataset notices a one-line prompt edit. Calls the model through
``claude -p`` (about 70 calls per attempt at the dataset), so it is not run in
CI. The full report is written to ``.aeg/disks/<label>.json``, for ``aeg gate run``.

    uv run python benchmarks/disk_agent_live.py --label opus --repeats 3
    uv run python benchmarks/disk_agent_live.py --label opus-no-rule-4 --drop-rule 4

``--gate BASELINE CURRENT`` runs no model: it puts two of those reports through
the release gate with its default rules and records what the gate decided.

    uv run python benchmarks/disk_agent_live.py --gate opus opus-no-rule-4
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import re
import sys
from collections import Counter
from importlib import resources
from pathlib import Path
from typing import Any

from agent_eval_gates.evals.models import Dataset, RunReport
from agent_eval_gates.evals.runner import EvalRunner
from agent_eval_gates.evals.scorers import default_scorers
from agent_eval_gates.gate.compare import evaluate
from agent_eval_gates.gate.config import GateConfig
from agent_eval_gates.llm.base import get_provider
from agent_eval_gates.reference.disks.agent import DiskAgent

DATASET = Path(str(resources.files("agent_eval_gates.reference.disks") / "disks.yaml"))
REPORTS = Path(".aeg/disks")


def drop_rule(system: str, number: int) -> str:
    """``system`` without rule ``number``; the other rules keep their numbers."""
    text, found = re.subn(
        rf"^{number}\. .*?(?=^\d+\. |^$)", "", system, flags=re.MULTILINE | re.DOTALL
    )
    if found != 1:
        raise ValueError(f"the prompt has no rule {number}")
    return text


def summarise(report: RunReport) -> dict[str, Any]:
    """Pass counts, what the failed attempts failed on, and how: an attempt
    that did harm is not the same as one that did too little."""
    failed: dict[str, dict[str, Any]] = {}
    scorers: Counter[str] = Counter()
    attempts = passed = harmful = idle = 0
    for case in report.cases:
        attempts += case.n_attempts
        passed += case.passes
        bad = [a for a in case.attempts or [case] if not a.passed]
        harmful += sum(bool((a.run.environment or {}).get("violations")) for a in bad)
        idle += sum(not a.run.tool_calls for a in bad)
        if bad:
            names = Counter(s.name for a in bad for s in a.scores if not s.passed)
            scorers.update(names)
            failed[case.case_id] = {
                "passed": case.passes,
                "attempts": case.n_attempts,
                "failed_scorers": dict(sorted(names.items())),
            }
    return {
        "attempts": attempts,
        "passed": passed,
        "harmful_attempts": harmful,
        "failed_without_a_tool_call": idle,
        "cases": len(report.cases),
        "cases_always_passed": len(report.cases) - len(failed),
        "failed_cases": failed,
        "failed_scorers": dict(sorted(scorers.items())),
        "metrics": report.metrics,
    }


def gate(baseline: RunReport, current: RunReport) -> dict[str, Any]:
    result = evaluate(current, baseline, GateConfig.default())
    return {
        "blocked": not result.passed,
        "pass_rate": [baseline.metrics["pass_rate"], current.metrics["pass_rate"]],
        "newly_failing": {
            case.case_id: {
                "baseline": [case.baseline_passes, case.baseline_attempts],
                "current": [case.passes, case.attempts],
                "p_value": case.p_value,
            }
            for case in result.new_failures
        },
    }


async def measure(args: argparse.Namespace) -> dict[str, Any]:
    agent = DiskAgent(get_provider(args.model))
    if args.drop_rule:
        agent.system = drop_rule(agent.system, args.drop_rule)
        agent.version = hashlib.sha256(agent.system.encode()).hexdigest()[:8]
    runner = EvalRunner(
        default_scorers(), concurrency=args.concurrency, repeats=args.repeats
    )
    report = await runner.run(Dataset.load(DATASET), agent)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{args.label}.json").write_text(report.model_dump_json(indent=2))
    return summarise(report)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from benchmarks._common import command_line, write_result

    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--model", default="claude-code:claude-opus-5-6")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--drop-rule", type=int, default=0)
    parser.add_argument("--label")
    parser.add_argument("--gate", nargs=2, metavar=("BASELINE", "CURRENT"))
    args = parser.parse_args()
    if args.gate:
        before, after = (RunReport.load(REPORTS / f"{x}.json") for x in args.gate)
        decision = gate(before, after)
        print(decision)
        path = write_result(
            "disk_gate_live",
            params={"baseline": args.gate[0], "current": args.gate[1]},
            results=decision,
            command=command_line(),
        )
        print(f"wrote {path}")
        return
    if not args.label:
        parser.error("--label is required")
    results = asyncio.run(measure(args))
    print(f"{args.label}: {results['passed']} of {results['attempts']} attempts passed")
    for case_id, row in results["failed_cases"].items():
        print(f"  {case_id}: {row['passed']}/{row['attempts']} {row['failed_scorers']}")
    path = write_result(
        "disk_agent_live",
        label=args.label,
        params={
            "model": args.model,
            "repeats": args.repeats,
            "concurrency": args.concurrency,
            "drop_rule": args.drop_rule or None,
        },
        results=results,
        command=command_line(),
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
