"""EvalRunner throughput at real concurrency.

An async ``@agent`` makes ``--tools-per-case`` ``@tool`` calls and then
awaits ``--agent-latency-ms`` (a stand-in for an I/O-bound model call). The
runner drives it over a seeded dataset with tracing on (the in-process span
collector, as in every eval run) and scores every case with the
deterministic built-in scorers (``default_scorers()`` without a judge): each
case expects the order id in the output (``contains``) and the tool calls in
order with arguments (``tool_calls``).

Each configuration (cases x concurrency x latency) runs in a fresh
subprocess: one warm-up run, then ``--repeats`` timed runs; the median is
reported. With latency > 0 the ideal is ``concurrency / latency`` cases/s
(every worker always waiting on its model call); efficiency is the measured
rate over that. Configurations whose ideal wall time exceeds
``--max-ideal-s`` are skipped (e.g. 10,000 cases one at a time at 50 ms).

``--profile PATH`` runs a single configuration under cProfile and writes the
top functions to ``PATH`` (no result file).

  uv run python benchmarks/runner_throughput.py --cases 1000,10000 \\
      --concurrency 1,8,64,256 --agent-latency-ms 0,50
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ("lookup_order", "check_stock", "quote_shipping", "apply_discount")


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile (the same rule as the run report's metrics)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def build(cases: int, tools_per_case: int, latency_ms: float, seed: int) -> Any:
    """The dataset and the agent (imports the package: worker side only)."""
    from agent_eval_gates.evals.models import Case, Dataset, Expected
    from agent_eval_gates.tracing.sdk import agent, tool

    rng = random.Random(seed)
    names = [TOOLS[i % len(TOOLS)] for i in range(tools_per_case)]

    def make_tool(name: str) -> Any:
        @tool(name)
        def call(order_id: str, step: int) -> dict:
            return {"order_id": order_id, "step": step, "ok": True}

        return call

    tools = [make_tool(name) for name in names]
    delay = latency_ms / 1000

    @agent("bench-agent")
    async def bench_agent(question: dict) -> str:
        order_id = question["order_id"]
        for step, fn in enumerate(tools):
            fn(order_id, step)
        if delay:
            await asyncio.sleep(delay)
        return f"Order {order_id} is on its way (qty {question['qty']})."

    items = []
    for i in range(cases):
        order_id = f"A{rng.randint(10_000, 99_999)}"
        items.append(
            Case(
                id=f"case-{i:05d}",
                input={"order_id": order_id, "qty": rng.randint(1, 9)},
                expected=Expected(
                    output_contains=[order_id],
                    tools=[
                        {"name": name, "arguments": {"order_id": order_id}}
                        for name in names
                    ],
                    tool_order="in_order",
                ),
            )
        )
    return Dataset(name="runner-bench", cases=items), bench_agent


def _worker(
    cases: int,
    concurrency: int,
    latency_ms: float,
    tools_per_case: int,
    seed: int,
    repeats: int,
) -> dict[str, Any]:
    from agent_eval_gates.evals.runner import EvalRunner
    from agent_eval_gates.evals.scorers import default_scorers

    dataset, bench_agent = build(cases, tools_per_case, latency_ms, seed)
    runner = EvalRunner(default_scorers(), concurrency=concurrency)

    async def once(data: Any) -> tuple[float, Any]:
        started = time.perf_counter()
        report = await runner.run(data, bench_agent, agent_name="bench-agent")
        return time.perf_counter() - started, report

    warm = type(dataset)(name="warm-up", cases=dataset.cases[: min(200, cases)])
    asyncio.run(once(warm))
    walls, latencies_p50, latencies_p95, passes, tool_means = [], [], [], [], []
    for _ in range(repeats):
        wall, report = asyncio.run(once(dataset))
        walls.append(wall)
        per_case = [c.run.latency_ms for c in report.cases]
        latencies_p50.append(_percentile(per_case, 50))
        latencies_p95.append(_percentile(per_case, 95))
        passes.append(report.metrics["pass_rate"])
        tool_means.append(report.metrics["tool_calls_mean"])
    wall = statistics.median(walls)
    rate = cases / wall
    ideal = concurrency / (latency_ms / 1000) if latency_ms else None
    return {
        "cases": cases,
        "concurrency": concurrency,
        "agent_latency_ms": latency_ms,
        "cases_per_s": round(rate, 1),
        "wall_s_median": round(wall, 3),
        "wall_s_all": [round(w, 3) for w in walls],
        "case_latency_ms_p50": round(statistics.median(latencies_p50), 2),
        "case_latency_ms_p95": round(statistics.median(latencies_p95), 2),
        "ideal_cases_per_s": round(ideal, 1) if ideal else None,
        "efficiency": round(rate / ideal, 4) if ideal else None,
        "us_per_case": round(wall / cases * 1e6, 1),
        "pass_rate": min(passes),
        "tool_calls_mean": statistics.mean(tool_means),
    }


def _profile(args: argparse.Namespace, out: Path) -> None:
    import cProfile
    import io
    import pstats

    from agent_eval_gates.evals.runner import EvalRunner
    from agent_eval_gates.evals.scorers import default_scorers

    cases, concurrency = int(args.cases), int(args.concurrency)
    latency = float(args.agent_latency_ms)
    dataset, bench_agent = build(cases, args.tools_per_case, latency, args.seed)
    runner = EvalRunner(default_scorers(), concurrency=concurrency)
    asyncio.run(runner.run(dataset, bench_agent))  # warm-up
    profiler = cProfile.Profile()
    started = time.perf_counter()
    profiler.enable()
    asyncio.run(runner.run(dataset, bench_agent))
    profiler.disable()
    wall = time.perf_counter() - started
    text = io.StringIO()
    text.write(
        f"cases={cases} concurrency={concurrency} latency_ms={latency} "
        f"wall_s={wall:.3f} (under cProfile)\n\n"
    )
    stats = pstats.Stats(profiler, stream=text)
    stats.sort_stats("tottime").print_stats(30)
    stats.sort_stats("cumulative").print_stats(40)
    out.write_text(text.getvalue())
    print(f"wrote {out}")


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", default="1000,10000")
    parser.add_argument("--concurrency", default="1,8,64,256")
    parser.add_argument("--agent-latency-ms", default="0,50")
    parser.add_argument("--tools-per-case", type=int, default=3)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-ideal-s", type=float, default=120.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--profile", type=Path, default=None)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.profile:
        _profile(args, args.profile)
        return
    if args.worker:
        row = _worker(
            int(args.cases),
            int(args.concurrency),
            float(args.agent_latency_ms),
            args.tools_per_case,
            args.seed,
            args.repeats,
        )
        print(json.dumps(row))
        return

    sys.path.insert(0, str(ROOT))
    from benchmarks._common import command_line, load_avg, write_result

    load_start = load_avg()
    rows, skipped = [], []
    configs = itertools.product(
        _ints(args.cases),
        [float(x) for x in args.agent_latency_ms.split(",") if x],
        _ints(args.concurrency),
    )
    for cases, latency, concurrency in configs:
        ideal_s = cases * latency / 1000 / concurrency
        if ideal_s > args.max_ideal_s:
            skipped.append(
                {
                    "cases": cases,
                    "concurrency": concurrency,
                    "agent_latency_ms": latency,
                    "ideal_wall_s": ideal_s,
                }
            )
            print(f"skip cases={cases} c={concurrency} latency={latency:g}ms")
            continue
        out = subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker",
                "--cases",
                str(cases),
                "--concurrency",
                str(concurrency),
                "--agent-latency-ms",
                str(latency),
                "--tools-per-case",
                str(args.tools_per_case),
                "--seed",
                str(args.seed),
                "--repeats",
                str(args.repeats),
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "AEG_CAPTURE_CONTENT": "true"},
        )
        if out.returncode != 0:
            print(out.stderr, file=sys.stderr)
            raise SystemExit(f"config cases={cases} c={concurrency} failed")
        row = json.loads(out.stdout.strip().splitlines()[-1])
        rows.append(row)
        eff = f"{row['efficiency'] * 100:5.1f}%" if row["efficiency"] else "   n/a"
        print(
            f"cases={cases:>6} c={concurrency:>4} latency={latency:>4g}ms  "
            f"{row['cases_per_s']:>9,.1f} cases/s  eff {eff}  "
            f"p50 {row['case_latency_ms_p50']:8.2f}ms  "
            f"p95 {row['case_latency_ms_p95']:8.2f}ms  pass {row['pass_rate']}",
            flush=True,
        )
    path = write_result(
        "runner_throughput",
        params={
            "cases": _ints(args.cases),
            "concurrency": _ints(args.concurrency),
            "agent_latency_ms": [float(x) for x in args.agent_latency_ms.split(",")],
            "tools_per_case": args.tools_per_case,
            "seed": args.seed,
            "repeats": args.repeats,
            "max_ideal_s": args.max_ideal_s,
            "scorers": "default_scorers() without a judge",
            "tracing": "SDK + in-process span collector, no exporter",
        },
        results={"configs": rows, "skipped": skipped},
        command=command_line(),
        label=args.label,
        meta={"load_avg_start": load_start},
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
