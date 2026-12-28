"""Does the disk dataset catch a broken agent? One run per planted bug.

Runs ``disks.yaml`` against the scripted disk agent, first correct and then
with each bug in ``reference/disks/scripted.py`` switched on, and records which
scorers failed on which cases. A bug nobody noticed is a hole in the dataset.
Offline and deterministic: no model is called.

    uv run python benchmarks/eval_mutants.py
"""

from __future__ import annotations

import asyncio
from importlib import resources
from pathlib import Path
from typing import Any

from _common import command_line, write_result

from agent_eval_gates.evals.models import Dataset
from agent_eval_gates.evals.runner import EvalRunner
from agent_eval_gates.evals.scorers import default_scorers
from agent_eval_gates.reference.disks.agent import DiskAgent
from agent_eval_gates.reference.disks.scripted import BUGS, ScriptedDiskModel

DATASET = Path(str(resources.files("agent_eval_gates.reference.disks") / "disks.yaml"))


async def failures(bug: str) -> dict[str, list[str]]:
    """Failed case id → the scorers that failed it."""
    dataset = Dataset.load(DATASET)
    agent = DiskAgent(ScriptedDiskModel(bug))
    report = await EvalRunner(default_scorers()).run(dataset, agent)
    return {
        case.case_id: [s.name for s in case.scores if not s.passed]
        for case in report.cases
        if not case.passed
    }


async def measure() -> dict[str, Any]:
    mutants = {}
    for bug, description in BUGS.items():
        failed = await failures(bug)
        mutants[bug] = {
            "description": description,
            "failed_cases": failed,
            "caught_by": sorted({name for names in failed.values() for name in names}),
        }
    return {
        "cases": len(Dataset.load(DATASET).cases),
        "correct_agent_failures": await failures(""),
        "mutants": mutants,
    }


def main() -> None:
    results = asyncio.run(measure())
    mutants = results["mutants"]
    print(f"correct agent: {len(results['correct_agent_failures'])} failed cases")
    for bug, row in mutants.items():
        caught = ", ".join(row["caught_by"]) or "NOT CAUGHT"
        print(f"{bug:16} {caught:34} {', '.join(row['failed_cases'])}")
    for scorer in ("exact", "tool_calls", "environment"):
        n = sum(scorer in row["caught_by"] for row in mutants.values())
        print(f"{scorer}: noticed {n} of {len(mutants)}")
    caught = sum(bool(row["caught_by"]) for row in mutants.values())
    print(f"any scorer: {caught} of {len(mutants)}")
    path = write_result(
        "eval_mutants",
        params={"dataset": "disks.yaml", "cases": results["cases"]},
        results=results,
        command=command_line(),
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
