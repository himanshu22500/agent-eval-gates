"""Tracing overhead per span at high span volume.

Each mode runs in its own subprocess (OpenTelemetry has one global provider
per process, so modes must not share one). A workload of agent runs, each
with ``--spans-per-run`` tool calls, runs once undecorated and once traced;
overhead per span = (traced - plain) / spans created. Repeated ``--repeats``
times; the median is reported. Payloads are seeded so runs are reproducible.

Modes:
  api-only     the package imported, no SDK configured (what a library user
               pays when the host app hasn't turned tracing on)
  sdk-noexport SDK configured, spans created and discarded
  memory       SDK + in-memory exporter (synchronous)
  sqlite       SDK + batched SQLite store exporter (the default local setup)
  jsonl        SDK + batched JSONL exporter
  sampled-10   SDK + SQLite, head-sampled at 10%

  uv run python benchmarks/tracing_overhead.py --runs 2000 --spans-per-run 50
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MODES = ["api-only", "sdk-noexport", "memory", "sqlite", "jsonl", "sampled-10"]


def _worker(mode: str, runs: int, spans_per_run: int, repeats: int, seed: int) -> dict:
    import gc

    from agent_eval_gates.tracing import sdk

    tmp = Path(tempfile.mkdtemp(prefix="aeg-bench-"))
    store = tmp / "traces.db"
    exported_counter = None
    if mode != "api-only":
        kwargs: dict = {}
        if mode in ("sqlite", "sampled-10"):
            kwargs["store"] = store
        elif mode == "jsonl":
            kwargs["jsonl"] = tmp / "traces.jsonl"
        elif mode == "memory":
            from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
                InMemorySpanExporter,
            )

            exported_counter = InMemorySpanExporter()
            kwargs["exporters"] = [exported_counter]
            kwargs["batch"] = False
        if mode == "sampled-10":
            if "sample_ratio" in sdk.setup_tracing.__code__.co_varnames:
                kwargs["sample_ratio"] = 0.1
        sdk.setup_tracing("bench", **kwargs)

    rng = random.Random(seed)
    payloads = [
        {"order_id": f"A{rng.randint(1000, 9999)}", "qty": rng.randint(1, 5)}
        for _ in range(spans_per_run)
    ]

    def lookup(item: dict) -> dict:
        return {"order_id": item["order_id"], "total": item["qty"] * 3}

    def run_plain(question: str) -> int:
        total = 0
        for item in payloads:
            total += lookup(item)["total"]
        return total

    traced_lookup = sdk.tool("lookup")(lookup)

    @sdk.agent("bench-agent")
    def run_traced(question: str) -> int:
        total = 0
        for item in payloads:
            total += traced_lookup(item)["total"]
        return total

    spans = runs * (spans_per_run + 1)
    per_span_us: list[float] = []
    plain_s: list[float] = []
    traced_s: list[float] = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter_ns()
        for _ in range(runs):
            run_plain("q")
        t1 = time.perf_counter_ns()
        for _ in range(runs):
            run_traced("q")
        t2 = time.perf_counter_ns()
        plain, traced = t1 - t0, t2 - t1
        plain_s.append(plain / 1e9)
        traced_s.append(traced / 1e9)
        per_span_us.append((traced - plain) / spans / 1000)
    t_flush = time.perf_counter()
    sdk.flush_tracing(120_000)
    flush_s = time.perf_counter() - t_flush
    exported = None
    if mode in ("sqlite", "sampled-10"):
        import sqlite3

        exported = (
            sqlite3.connect(store).execute("SELECT COUNT(*) FROM spans").fetchone()[0]
        )
    elif mode == "jsonl":
        exported = sum(1 for _ in (tmp / "traces.jsonl").open())
    elif exported_counter is not None:
        exported = len(exported_counter.get_finished_spans())
    created = spans * repeats
    return {
        "mode": mode,
        "spans_per_repeat": spans,
        "per_span_overhead_us_median": round(statistics.median(per_span_us), 3),
        "per_span_overhead_us_min": round(min(per_span_us), 3),
        "per_span_overhead_us_max": round(max(per_span_us), 3),
        "traced_spans_per_s": round(spans / statistics.median(traced_s)),
        "plain_s_median": round(statistics.median(plain_s), 4),
        "traced_s_median": round(statistics.median(traced_s), 4),
        "final_flush_s": round(flush_s, 3),
        "spans_created": created,
        "spans_exported": exported,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=2000)
    parser.add_argument("--spans-per-run", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--label", default="")
    parser.add_argument("--worker", default="")
    args = parser.parse_args()

    if args.worker:
        print(
            json.dumps(
                _worker(
                    args.worker, args.runs, args.spans_per_run, args.repeats, args.seed
                )
            )
        )
        return

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from benchmarks._common import command_line, write_result

    results = []
    for mode in args.modes.split(","):
        out = subprocess.run(
            [
                sys.executable,
                __file__,
                "--worker",
                mode,
                "--runs",
                str(args.runs),
                "--spans-per-run",
                str(args.spans_per_run),
                "--repeats",
                str(args.repeats),
                "--seed",
                str(args.seed),
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "AEG_CAPTURE_CONTENT": "true"},
        )
        if out.returncode != 0:
            print(out.stderr, file=sys.stderr)
            raise SystemExit(f"mode {mode} failed")
        row = json.loads(out.stdout.strip().splitlines()[-1])
        results.append(row)
        print(
            f"{mode:13s} {row['per_span_overhead_us_median']:8.2f} µs/span  "
            f"{row['traced_spans_per_s']:>9,} spans/s  exported {row['spans_exported']}/{row['spans_created']}"
        )
    params = {
        "runs": args.runs,
        "spans_per_run": args.spans_per_run,
        "repeats": args.repeats,
        "seed": args.seed,
        "capture_content": True,
    }
    path = write_result(
        "tracing_overhead",
        params=params,
        results=results,
        command=command_line(),
        label=args.label,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
