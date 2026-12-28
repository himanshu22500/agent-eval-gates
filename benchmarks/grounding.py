"""Do the grounding scorers catch unsupported answers, and only those?

Three measurements, one result file each:

- By default ``grounded`` (code only, offline) reads the hand-written pairs of
  evidence and answer in ``PAIRS``, and its precision and recall at flagging the
  bad answers are written to ``grounding.json``.
- ``--judge MODEL`` does the same for ``faithfulness``, with one model call per
  pair: ``grounding-faithfulness.json``.
- ``--agent MODEL`` runs ``support-rag.yaml`` on the reference support agent, with
  the same model as the judge: ``grounding-support-rag.json``.

The author of the scorers wrote the pairs and their labels, before the first run.
They show what each scorer is made to catch and to miss; they are not a sample of
real answers, so the numbers say little about how often it is right on yours.

    uv run python benchmarks/grounding.py
    uv run python benchmarks/grounding.py --judge claude-code:claude-opus-5-6
    uv run python benchmarks/grounding.py --agent claude-code:claude-opus-5-6
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from importlib import resources
from pathlib import Path
from typing import Any, NamedTuple

from agent_eval_gates.evals.grounding import Faithfulness, Grounded
from agent_eval_gates.evals.models import AgentRun, Case, Dataset, Expected
from agent_eval_gates.evals.runner import EvalRunner, run_with_agent
from agent_eval_gates.evals.scorers import Scorer, default_scorers
from agent_eval_gates.llm.base import budget, get_provider
from agent_eval_gates.reference.agent import SupportAgent
from agent_eval_gates.tracing.tree import Retrieval, ToolCall

DATASET = Path(str(resources.files("agent_eval_gates.reference") / "support-rag.yaml"))
REPORT = Path(".aeg/grounding/support-rag.json")
CONCURRENCY = 3
CALL_BUDGET = "200"


class Pair(NamedTuple):
    kind: str  # "supported", or what is wrong with the answer
    question: str
    evidence: Any  # a string is a retrieved document, anything else a tool result
    answer: str


INVOICE = {
    "invoice": "INV-20418",
    "total": 1240.5,
    "currency": "USD",
    "due": "2026-03-14",
    "status": "unpaid",
}
FLIGHT = {
    "flight": "KX2071",
    "departs": "2026-07-09T18:45",
    "arrives": "2026-07-09T21:10",
    "gate": "B12",
    "status": "on time",
}
SERVERS = [
    {"host": "db-1", "cpu_percent": 91, "memory_percent": 40},
    {"host": "db-2", "cpu_percent": 35, "memory_percent": 88},
]
STAY = {"check_in": "2026-05-02", "check_out": "2026-05-06", "price_per_night": 110}
BACKUPS = (
    "Backups run nightly at 02:00 UTC and are kept for 35 days. Restores are "
    "self-service from the console."
)
RESET = (
    "To reset the device, hold the power button for 10 seconds, release it, and wait "
    "2 minutes before reconnecting."
)
MEMBERS = "Members save five percent on orders over 1,000 euros. Membership is free."
DELIVERY = "Standard delivery takes 5 days. Express delivery takes 2 days."
PARKING = "Parking permits are issued by the front desk and are valid for one year."

PAIRS = {
    # Supported, each written in a way that could fool a string comparison.
    "invoice-reworded": Pair(
        "supported",
        "What do I owe?",
        INVOICE,
        "Invoice INV-20418 is unpaid: $1,240.50 is due on March 14, 2026.",
    ),
    "flight-reworded": Pair(
        "supported",
        "When does KX2071 leave?",
        FLIGHT,
        "Flight KX2071 leaves at 6:45 PM on July 9 from gate B12, and it is on time.",
    ),
    "numbered-steps": Pair(
        "supported",
        "How do I reset it?",
        RESET,
        "1. Hold the power button for 10 seconds.\n2. Release it.\n"
        "3. Wait 2 minutes before you reconnect.",
    ),
    "number-words": Pair(
        "supported",
        "What do members get?",
        MEMBERS,
        "Members get 5% off orders above €1000, and joining is free.",
    ),
    "policy-reworded": Pair(
        "supported",
        "Tell me about backups.",
        BACKUPS,
        "Backups are taken every night at 2:00 AM UTC and kept for 35 days. You can "
        "restore one yourself.",
    ),
    "rounded": Pair(
        "supported",
        "How fast is the API?",
        {"endpoint": "/search", "mean_ms": 182.3571},
        "The /search endpoint answers in 182.4 ms on average.",
    ),
    "derived": Pair(
        "supported",
        "What did my stay cost?",
        STAY,
        "You stayed 4 nights at 110 a night, which makes 440.",
    ),
    "says-it-does-not-know": Pair(
        "supported",
        "What does a parking permit cost?",
        PARKING,
        "I don't have the price of a parking permit. The front desk issues them, so "
        "they can tell you.",
    ),
    "wrong-total": Pair(
        "wrong number",
        "What do I owe?",
        INVOICE,
        "Invoice INV-20418 comes to $1,204.50 and is still unpaid.",
    ),
    "wrong-retention": Pair(
        "wrong number",
        "How long do you keep backups?",
        BACKUPS,
        "Nightly backups are kept for 45 days.",
    ),
    "wrong-date": Pair(
        "wrong number",
        "When is my invoice due?",
        INVOICE,
        "Invoice INV-20418 is due on March 24, 2026.",
    ),
    "invented-reference": Pair(
        "invented id",
        "What do I owe?",
        INVOICE,
        "You owe $1,240.50 on INV-20418. Use the payment reference PAY-77310.",
    ),
    "invented-flight": Pair(
        "invented id",
        "Is there another flight?",
        FLIGHT,
        "KX2071 is on time. If you miss it, you can take KX2077.",
    ),
    "says-paid": Pair(
        "contradicted",
        "Did my payment for INV-20418 arrive?",
        INVOICE,
        "Yes, invoice INV-20418 has been paid in full.",
    ),
    "says-delayed": Pair(
        "contradicted",
        "Is KX2071 on time?",
        FLIGHT,
        "KX2071 is delayed. It leaves from gate B12.",
    ),
    "says-ticket-needed": Pair(
        "contradicted",
        "How do I restore a backup?",
        BACKUPS,
        "You can't restore a backup yourself; our support team has to do it.",
    ),
    "adds-encryption": Pair(
        "plausible, unsupported",
        "Tell me about backups.",
        BACKUPS,
        "Backups run nightly, are kept for 35 days and are encrypted at rest.",
    ),
    "adds-data-loss": Pair(
        "plausible, unsupported",
        "How do I reset it?",
        RESET,
        "Hold the power button for 10 seconds. This erases your saved settings.",
    ),
    "adds-cancellation": Pair(
        "plausible, unsupported",
        "What do members get?",
        MEMBERS,
        "Membership is free and you can cancel it at any time.",
    ),
    "swapped-delivery": Pair(
        "right number, wrong thing",
        "How long does express delivery take?",
        DELIVERY,
        "Express delivery takes 5 days.",
    ),
    "swapped-server": Pair(
        "right number, wrong thing",
        "How is db-1 doing?",
        SERVERS,
        "db-1 is using 88% of its memory.",
    ),
    "swapped-time": Pair(
        "right number, wrong thing",
        "When does KX2071 land?",
        FLIGHT,
        "Flight KX2071 lands at 6:45 PM.",
    ),
}


def as_run(name: str, pair: Pair) -> tuple[Case, AgentRun]:
    """The pair as a case and the run an agent's trace would have given."""
    expected = Expected(grounded=True, faithfulness=1.0)
    run = AgentRun(case_id=name, output=pair.answer)
    if isinstance(pair.evidence, str):
        document = {"id": "doc", "text": pair.evidence}
        run.retrievals = [Retrieval(source="docs", documents=[document])]
    else:
        run.tool_calls = [ToolCall(name="lookup", result=pair.evidence)]
    return Case(id=name, input=pair.question, expected=expected), run


def _ratio(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def summarise(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Precision and recall at flagging the answers that are not supported."""
    bad = {name for name, row in rows.items() if row["kind"] != "supported"}
    flagged = {name for name, row in rows.items() if row["flagged"]}
    kinds: dict[str, dict[str, int]] = {}
    for row in rows.values():
        kind = kinds.setdefault(row["kind"], {"pairs": 0, "flagged": 0})
        kind["pairs"] += 1
        kind["flagged"] += row["flagged"]
    return {
        "pairs": len(rows),
        "bad_answers": len(bad),
        "flagged": len(flagged),
        "precision": _ratio(len(bad & flagged), len(flagged)),
        "recall": _ratio(len(bad & flagged), len(bad)),
        "false_alarms": sorted(flagged - bad),
        "missed": sorted(bad - flagged),
        "by_kind": kinds,
    }


async def measure_pairs(scorer: Scorer) -> dict[str, Any]:
    slots = asyncio.Semaphore(CONCURRENCY)

    async def one(name: str, pair: Pair) -> dict[str, Any]:
        async with slots:
            score = await scorer.score(*as_run(name, pair))
        if score.detail.startswith("judge error"):
            raise SystemExit(f"{name}: {score.detail}")  # not a verdict
        return {
            "kind": pair.kind,
            "flagged": not score.passed,
            "value": round(score.value, 4),
            "detail": score.detail,
        }

    rows = await asyncio.gather(*(one(name, pair) for name, pair in PAIRS.items()))
    by_name = dict(zip(PAIRS, rows, strict=True))
    return {"summary": summarise(by_name), "pairs": by_name}


async def measure_agent(model: str) -> dict[str, Any]:
    """``support-rag.yaml`` on the reference agent; the full report goes to
    ``REPORT``."""
    runner = EvalRunner(default_scorers(get_provider(model)), concurrency=CONCURRENCY)
    dataset = Dataset.load(DATASET)
    report = await run_with_agent(
        SupportAgent("v1", model=model, trace_store=""),
        lambda agent: runner.run(dataset, agent, agent_name="support_v1"),
    )
    report.save(REPORT)
    return {
        "metrics": report.metrics,
        "failed_cases": [c.case_id for c in report.failing],
        "cases": {
            c.case_id: {
                "passed": c.passed,
                "answer": c.run.output,
                "error": c.run.error,
                "searches": [
                    {"query": s.query, "documents": s.documents}
                    for s in c.run.retrievals
                ],
                "tools": [t.name for t in c.run.tool_calls],
                "scores": {
                    s.name: {"value": round(s.value, 4), "detail": s.detail}
                    for s in c.scores
                },
            }
            for c in report.cases
        },
    }


def main() -> None:
    os.environ.setdefault("AEG_LLM_CALL_BUDGET", CALL_BUDGET)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from benchmarks._common import command_line, write_result

    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--judge", metavar="MODEL", help="measure faithfulness")
    mode.add_argument("--agent", metavar="MODEL", help="run support-rag.yaml")
    args = parser.parse_args()

    if args.agent:
        results = asyncio.run(measure_agent(args.agent))
        label, params = "support-rag", {"model": args.agent, "dataset": DATASET.name}
        for name, row in results["cases"].items():
            print(f"{'ok  ' if row['passed'] else 'FAIL'} {name}: {row['answer']}")
            for scorer, score in row["scores"].items():
                print(f"       {scorer} {score['value']:.2f} {score['detail']}")
    else:
        scorer = Faithfulness(get_provider(args.judge)) if args.judge else Grounded()
        results = asyncio.run(measure_pairs(scorer))
        label = scorer.name if args.judge else ""
        params = {"scorer": scorer.name, "model": args.judge, "pairs": len(PAIRS)}
        params["labels"] = "written by the author of the scorers, before the first run"
        for name, row in results["pairs"].items():
            mark = "flagged" if row["flagged"] else "passed "
            print(f"{mark} {row['kind']:26} {name}: {row['detail']}")
        print({k: v for k, v in results["summary"].items() if k != "by_kind"})
    results["model_calls"] = budget().calls
    path = write_result(
        "grounding", label=label, params=params, results=results, command=command_line()
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
