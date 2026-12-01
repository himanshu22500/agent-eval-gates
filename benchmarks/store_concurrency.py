"""Several processes writing spans into one SQLite trace store at once.

For each writer count in ``--writers``, that many processes each configure
tracing through the real pipeline (``setup_tracing(store=...)``: the batching,
retrying exporter into a WAL-mode SQLite file), wait at a barrier, then run
seeded agent runs (one agent span + ``--spans-per-run`` tool spans each, with
content captured) until each has created ``--spans-per-writer`` spans, and
flush. Aggregate spans/s = all spans / time from the barrier until the last
writer's flush returned, i.e. until every span is in the file. Then the rows
are counted: every span must have landed, with no drops in ``export_stats``.

Each writer's queue is sized to hold all its spans, so this measures the
store under contention, not queue overflow (``tracing_overhead.py
--sustained`` covers drops). A fresh file per repeat; the median is reported.

  uv run python benchmarks/store_concurrency.py --writers 1,2,4,8 \\
      --spans-per-writer 51000 --repeats 3
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


def _writer(
    index: int,
    store: str,
    spans: int,
    spans_per_run: int,
    seed: int,
    barrier: Any,
    results: Any,
) -> None:
    import random

    from agent_eval_gates.tracing import sdk

    sdk.setup_tracing(
        f"writer-{index}",
        store=store,
        capture_content=True,
        queue_size=max(spans + 1, 50_000),
    )
    rng = random.Random(seed * 1000 + index)
    payloads = [
        {"order_id": f"A{rng.randint(1000, 9999)}", "qty": rng.randint(1, 5)}
        for _ in range(spans_per_run)
    ]

    @sdk.tool("lookup")
    def lookup(item: dict) -> dict:
        return {"order_id": item["order_id"], "total": item["qty"] * 3}

    @sdk.agent("bench-agent")
    def run(question: str) -> int:
        return sum(lookup(item)["total"] for item in payloads)

    runs = spans // (spans_per_run + 1)
    barrier.wait()
    started = time.perf_counter()
    for _ in range(runs):
        run("q")
    produced = time.perf_counter()
    sdk.flush_tracing(600_000)
    flushed = time.perf_counter()
    results.put(
        {
            "writer": index,
            "spans": runs * (spans_per_run + 1),
            "produce_s": round(produced - started, 3),
            "flush_s": round(flushed - produced, 3),
            "export_stats": sdk.export_stats(),
        }
    )


def run_once(
    writers: int, spans: int, spans_per_run: int, seed: int, tmp: Path
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    store = tmp / f"traces-{writers}w.db"
    barrier = ctx.Barrier(writers + 1)
    results = ctx.Queue()
    procs = [
        ctx.Process(
            target=_writer,
            args=(i, str(store), spans, spans_per_run, seed, barrier, results),
        )
        for i in range(writers)
    ]
    for proc in procs:
        proc.start()
    barrier.wait(timeout=300)
    started = time.perf_counter()
    rows = [results.get(timeout=1800) for _ in procs]
    wall = time.perf_counter() - started
    for proc in procs:
        proc.join(timeout=60)
        if proc.exitcode != 0:
            raise SystemExit(f"writer exited with {proc.exitcode}")
    conn = sqlite3.connect(store)
    try:
        stored = conn.execute("SELECT COUNT(*) FROM spans").fetchone()[0]
        distinct = conn.execute("SELECT COUNT(DISTINCT span_id) FROM spans").fetchone()[
            0
        ]
        services = conn.execute("SELECT COUNT(DISTINCT service) FROM spans").fetchone()[
            0
        ]
    finally:
        conn.close()
    for suffix in ("", "-wal", "-shm"):
        Path(str(store) + suffix).unlink(missing_ok=True)
    created = sum(r["spans"] for r in rows)
    dropped = sum(
        r["export_stats"]["dropped_queue_full"]
        + r["export_stats"]["dropped_export_failed"]
        for r in rows
    )
    return {
        "wall_s": round(wall, 3),
        "spans_created": created,
        "spans_stored": stored,
        "distinct_span_ids": distinct,
        "services": services,
        "dropped": dropped,
        "retries": sum(r["export_stats"]["retries"] for r in rows),
        "all_landed": stored == created and distinct == created and dropped == 0,
        "spans_per_s": round(created / wall),
        "writers": sorted(rows, key=lambda r: r["writer"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--writers", default="1,2,4,8")
    parser.add_argument("--spans-per-writer", type=int, default=51_000)
    parser.add_argument("--spans-per-run", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    from benchmarks._common import command_line, load_avg, write_result

    load_start = load_avg()
    tmp = Path(tempfile.mkdtemp(prefix="aeg-store-bench-"))
    configs = []
    for writers in (int(w) for w in args.writers.split(",")):
        attempts = [
            run_once(writers, args.spans_per_writer, args.spans_per_run, args.seed, tmp)
            for _ in range(args.repeats)
        ]
        rates = [a["spans_per_s"] for a in attempts]
        row = {
            "writers": writers,
            "spans_per_s_median": round(statistics.median(rates)),
            "spans_per_s_all": rates,
            "wall_s_median": round(statistics.median(a["wall_s"] for a in attempts), 3),
            "spans_per_repeat": attempts[0]["spans_created"],
            "all_landed": all(a["all_landed"] for a in attempts),
            "retries": sum(a["retries"] for a in attempts),
            "repeats": attempts,
        }
        configs.append(row)
        print(
            f"writers={writers}  {row['spans_per_s_median']:>9,} spans/s "
            f"(all {rates})  all landed: {row['all_landed']}  "
            f"retries {row['retries']}",
            flush=True,
        )
    path = write_result(
        "store_concurrency",
        params={
            "writers": [int(w) for w in args.writers.split(",")],
            "spans_per_writer": args.spans_per_writer,
            "spans_per_run": args.spans_per_run,
            "repeats": args.repeats,
            "seed": args.seed,
            "capture_content": True,
            "pipeline": "setup_tracing(store=...): ResilientBatchSpanProcessor "
            "-> SQLiteSpanExporter (WAL)",
        },
        results={"configs": configs},
        command=command_line(),
        label=args.label,
        meta={"load_avg_start": load_start},
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
