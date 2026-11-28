"""Tracing overhead per span at high span volume, and the sustained span rate.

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
  sampled-10   SDK + SQLite, head-sampled at 10% (a revision without
               ``sample_ratio`` gets OpenTelemetry's stock
               ``ParentBased(TraceIdRatioBased(0.1))`` sampler instead)

``--sustained`` instead produces spans at fixed target rates (``--rates``,
paced with sleeps) for ``--duration`` seconds each into the SQLite store,
flushes, and counts what was dropped (``export_stats()`` where the revision
has it, and always by counting stored rows), reporting the highest rate
with zero drops.

``--src PATH`` runs the workers against another source tree (``PATH`` is
put first on ``PYTHONPATH`` and the imported package is checked to come from
it), so an old revision can be measured back to back with the current one:

  git worktree add /tmp/aeg-old f5686bf
  uv run python benchmarks/tracing_overhead.py --label before --src /tmp/aeg-old/src
  uv run python benchmarks/tracing_overhead.py --label after
  uv run python benchmarks/tracing_overhead.py --sustained --label after
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MODES = ["api-only", "sdk-noexport", "memory", "sqlite", "jsonl", "sampled-10"]
RATES = [2_000, 5_000, 10_000, 20_000, 40_000]
ROOT = Path(__file__).resolve().parent.parent


def _accepts(fn: Any, name: str) -> bool:
    """Whether ``fn`` takes a parameter called ``name`` (False if unknowable)."""
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _setup(sdk: Any, mode: str, tmp: Path) -> dict[str, Any]:
    """Configure tracing for ``mode``; what the worker needs to count exports."""
    info: dict[str, Any] = {"store": tmp / "traces.db", "memory": None}
    if mode == "api-only":
        return info
    kwargs: dict[str, Any] = {}
    if mode in ("sqlite", "sampled-10", "sustained"):
        kwargs["store"] = info["store"]
    elif mode == "jsonl":
        kwargs["jsonl"] = tmp / "traces.jsonl"
    elif mode == "memory":
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )

        info["memory"] = InMemorySpanExporter()
        kwargs["exporters"] = [info["memory"]]
        kwargs["batch"] = False
    if mode == "sampled-10":
        if _accepts(sdk.setup_tracing, "sample_ratio"):
            kwargs["sample_ratio"] = 0.1
            info["sampler"] = "AegSampler(0.1)"
        else:
            # Same sampling decision with the stock OTel sampler, installed
            # before setup_tracing so ensure_tracing keeps this provider.
            from opentelemetry import trace
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.sampling import (
                ParentBased,
                TraceIdRatioBased,
            )

            trace.set_tracer_provider(
                TracerProvider(
                    resource=Resource.create({"service.name": "bench"}),
                    sampler=ParentBased(TraceIdRatioBased(0.1)),
                )
            )
            info["sampler"] = "ParentBased(TraceIdRatioBased(0.1))"
    sdk.setup_tracing("bench", **kwargs)
    return info


def _workload(sdk: Any, spans_per_run: int, seed: int) -> tuple[Any, Any]:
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

    return run_plain, run_traced


def _stored(info: dict[str, Any], mode: str, tmp: Path) -> int | None:
    if mode in ("sqlite", "sampled-10", "sustained"):
        import sqlite3

        conn = sqlite3.connect(info["store"])
        try:
            return conn.execute("SELECT COUNT(*) FROM spans").fetchone()[0]
        finally:
            conn.close()
    if mode == "jsonl":
        path = tmp / "traces.jsonl"
        return sum(1 for _ in path.open()) if path.exists() else 0
    if info["memory"] is not None:
        return len(info["memory"].get_finished_spans())
    return None


def _export_stats(sdk: Any) -> dict[str, int] | None:
    fn = getattr(sdk, "export_stats", None)
    return fn() if callable(fn) else None


def _queue_depth(sdk: Any) -> int | None:
    """Spans waiting in the batching processors' queues (None if unknown)."""
    depth, known = 0, False
    for processor in getattr(sdk.ROUTER, "processors", ()):
        queue = getattr(processor, "_queue", None)
        if queue is None:  # OpenTelemetry's BatchSpanProcessor
            queue = getattr(
                getattr(processor, "_batch_processor", None), "_queue", None
            )
        if queue is not None:
            depth += len(queue)
            known = True
    return depth if known else None


def _package_info() -> dict[str, Any]:
    import agent_eval_gates

    return {"package_file": agent_eval_gates.__file__}


def _worker(mode: str, runs: int, spans_per_run: int, repeats: int, seed: int) -> dict:
    import gc

    from agent_eval_gates.tracing import sdk

    tmp = Path(tempfile.mkdtemp(prefix="aeg-bench-"))
    info = _setup(sdk, mode, tmp)
    run_plain, run_traced = _workload(sdk, spans_per_run, seed)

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
        "spans_exported": _stored(info, mode, tmp),
        "export_stats": _export_stats(sdk),
        "sampler": info.get("sampler"),
        **_package_info(),
    }


def _sustained_worker(
    rate: int, duration: float, spans_per_run: int, seed: int, tick_ms: float
) -> dict:
    from agent_eval_gates.tracing import sdk

    tmp = Path(tempfile.mkdtemp(prefix="aeg-bench-"))
    info = _setup(sdk, "sustained", tmp)
    _, run_traced = _workload(sdk, spans_per_run, seed)
    per_run = spans_per_run + 1
    tick = tick_ms / 1000

    emitted = 0
    max_depth = 0
    depth_known = _queue_depth(sdk) is not None
    start = time.perf_counter()
    end = start + duration
    while True:
        now = time.perf_counter()
        if now >= end:
            break
        if depth_known:
            max_depth = max(max_depth, _queue_depth(sdk) or 0)
        # One agent run whenever the schedule is ahead of what was emitted
        # (the clock is re-read after every run, so a producer that can't
        # keep up stops on time); otherwise wait for the next tick.
        if emitted + per_run <= (now - start) * rate:
            run_traced("q")
            emitted += per_run
        else:
            time.sleep(tick)
    produce_s = time.perf_counter() - start
    depth_at_end = _queue_depth(sdk)
    t_flush = time.perf_counter()
    sdk.flush_tracing(300_000)
    flush_s = time.perf_counter() - t_flush
    stored = _stored(info, "sustained", tmp) or 0
    stats = _export_stats(sdk)
    achieved = emitted / produce_s
    return {
        "target_spans_per_s": rate,
        "achieved_spans_per_s": round(achieved),
        "producer_kept_up": achieved >= 0.95 * rate,
        "duration_s": round(produce_s, 2),
        "spans_created": emitted,
        "spans_stored": stored,
        "dropped": emitted - stored,
        "export_stats": stats,
        "max_queue_depth": max_depth if depth_known else None,
        "queue_depth_at_end": depth_at_end,
        "final_flush_s": round(flush_s, 3),
        **_package_info(),
    }


def _run_worker(argv: list[str], src: Path | None) -> dict:
    env = {**os.environ, "AEG_CAPTURE_CONTENT": "true"}
    if src is not None:
        env["PYTHONPATH"] = os.pathsep.join(
            [str(src), *filter(None, [os.environ.get("PYTHONPATH")])]
        )
    out = subprocess.run(
        [sys.executable, __file__, *argv], capture_output=True, text=True, env=env
    )
    if out.returncode != 0:
        print(out.stderr, file=sys.stderr)
        raise SystemExit(f"worker {argv} failed")
    row = json.loads(out.stdout.strip().splitlines()[-1])
    package = Path(row.pop("package_file")).resolve()
    expected = (src or ROOT / "src").resolve()
    if expected not in package.parents:
        raise SystemExit(f"worker imported {package}, expected a file under {expected}")
    return row


def _src_commit(src: Path | None) -> str | None:
    if src is None:
        return None
    out = subprocess.run(
        ["git", "-C", str(src), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    return out.stdout.strip() or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=2000)
    parser.add_argument("--spans-per-run", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--label", default="")
    parser.add_argument("--src", type=Path, default=None, help="source tree to import")
    parser.add_argument("--sustained", action="store_true")
    parser.add_argument("--rates", default=",".join(str(r) for r in RATES))
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--tick-ms", type=float, default=5.0)
    parser.add_argument("--worker", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker == "sustained":
        result = _sustained_worker(
            int(args.rates), args.duration, args.spans_per_run, args.seed, args.tick_ms
        )
        print(json.dumps(result))
        return
    if args.worker:
        result = _worker(
            args.worker, args.runs, args.spans_per_run, args.repeats, args.seed
        )
        print(json.dumps(result))
        return

    sys.path.insert(0, str(ROOT))
    from benchmarks._common import command_line, load_avg, write_result

    src = args.src.resolve() if args.src else None
    load_start = load_avg()
    common = ["--spans-per-run", str(args.spans_per_run), "--seed", str(args.seed)]
    if args.sustained:
        rows = []
        for rate in (int(r) for r in args.rates.split(",")):
            row = _run_worker(
                [
                    "--worker",
                    "sustained",
                    "--rates",
                    str(rate),
                    "--duration",
                    str(args.duration),
                    "--tick-ms",
                    str(args.tick_ms),
                    *common,
                ],
                src,
            )
            rows.append(row)
            print(
                f"target {rate:>7,}/s  achieved {row['achieved_spans_per_s']:>7,}/s  "
                f"stored {row['spans_stored']:>9,}/{row['spans_created']:<9,} "
                f"dropped {row['dropped']:>8,}  max queue {row['max_queue_depth']}  "
                f"flush {row['final_flush_s']}s",
                flush=True,
            )
        clean = [
            r["target_spans_per_s"]
            for r in rows
            if r["dropped"] == 0 and r["producer_kept_up"]
        ]
        results: Any = {
            "rates": rows,
            "max_zero_drop_rate": max(clean) if clean else None,
        }
        params = {
            "rates": [int(r) for r in args.rates.split(",")],
            "duration_s": args.duration,
            "spans_per_run": args.spans_per_run,
            "tick_ms": args.tick_ms,
            "seed": args.seed,
            "exporter": "sqlite (batched)",
            "capture_content": True,
            "src": str(src) if src else None,
            "src_commit": _src_commit(src),
        }
        name = "tracing_sustained"
    else:
        rows = []
        for mode in args.modes.split(","):
            row = _run_worker(
                [
                    "--worker",
                    mode,
                    "--runs",
                    str(args.runs),
                    "--repeats",
                    str(args.repeats),
                    *common,
                ],
                src,
            )
            rows.append(row)
            print(
                f"{mode:13s} {row['per_span_overhead_us_median']:8.2f} µs/span  "
                f"{row['traced_spans_per_s']:>9,} spans/s  "
                f"exported {row['spans_exported']}/{row['spans_created']}",
                flush=True,
            )
        results = rows
        params = {
            "runs": args.runs,
            "spans_per_run": args.spans_per_run,
            "repeats": args.repeats,
            "seed": args.seed,
            "capture_content": True,
            "src": str(src) if src else None,
            "src_commit": _src_commit(src),
        }
        name = "tracing_overhead"
    path = write_result(
        name,
        params=params,
        results=results,
        command=command_line(),
        label=args.label,
        notes=f"measured against {params['src_commit']}" if src else "",
        meta={"load_avg_start": load_start},
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
