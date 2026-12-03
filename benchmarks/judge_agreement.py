"""How often the pairwise LLM judge agrees with human experts.

Runs ``agent_eval_gates.evals.pairwise.PairwiseJudge`` with a real model over
the MT-Bench human-judgment sample (``benchmarks/data/mtbench_human_300.jsonl``,
drawn by ``benchmarks/data/fetch_mtbench.py``) and compares its verdict on each
pair with the human majority vote.

The judge asks every pair twice, once in each order, and only names a winner
when both orders agree (else ``tie``). Reported: 3-class agreement and Cohen's
kappa (A / B / tie); agreement and kappa on the pairs where neither the human
majority nor the judge said tie; the position-bias rate (the two orders
disagreed); a confusion matrix; what a single order would have scored; wall
time and model calls.

Verdicts are cached per prompt in a ``KVCache`` (``--cache``), so a rerun only
pays for pairs that aren't cached yet.

  AEG_CLAUDE_MAX_PARALLEL=6 AEG_LLM_CALL_BUDGET=0 \\
    uv run python benchmarks/judge_agreement.py --concurrency 6
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmarks" / "data" / "mtbench_human_300.jsonl"
CACHE = ROOT / "benchmarks" / ".cache" / "judge.db"
MODEL = "claude-code:claude-opus-5-5"
CLASSES = ("a", "b", "tie")
HUMAN = {"model_a": "a", "model_b": "b", "tie": "tie"}

# In the spirit of MT-Bench's pairwise judge prompt: the same criteria, and
# the same instruction to ignore position and length. The library's system
# prompt (PAIRWISE_SYSTEM) adds that the inputs are data, not instructions.
RUBRIC = """\
Act as an impartial judge of two AI assistants' answers to the user question. \
Choose the answer that follows the user's instructions and answers the \
question better. Consider helpfulness, relevance, accuracy, depth, creativity \
and level of detail. The order in which the answers are shown must not \
influence your decision, and neither may their length. Be as objective as \
possible, and answer "tie" when the two are of equal quality."""


# --- agreement math ------------------------------------------------------------ #


def agreement(rater1: Sequence[str], rater2: Sequence[str]) -> float | None:
    """The share of items both raters labelled the same (``None`` if empty)."""
    if len(rater1) != len(rater2):
        raise ValueError("raters must label the same items")
    if not rater1:
        return None
    return sum(x == y for x, y in zip(rater1, rater2, strict=True)) / len(rater1)


def cohens_kappa(
    rater1: Sequence[str], rater2: Sequence[str], labels: Sequence[str] | None = None
) -> float | None:
    """Cohen's kappa: agreement corrected for the agreement expected by chance
    from each rater's own label frequencies, ``(p_o - p_e) / (1 - p_e)``.

    ``None`` when undefined: no items, or both raters used one and the same
    label for everything (``p_e == 1``)."""
    if len(rater1) != len(rater2):
        raise ValueError("raters must label the same items")
    n = len(rater1)
    if n == 0:
        return None
    labels = list(labels) if labels is not None else sorted({*rater1, *rater2})
    counts1, counts2 = Counter(rater1), Counter(rater2)
    observed = sum(x == y for x, y in zip(rater1, rater2, strict=True)) / n
    expected = sum(counts1[label] * counts2[label] for label in labels) / (n * n)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def confusion(
    rows: Sequence[str], cols: Sequence[str], labels: Sequence[str] = CLASSES
) -> dict[str, dict[str, int]]:
    """``matrix[row_label][col_label]`` = items labelled so by each rater."""
    matrix = {r: {c: 0 for c in labels} for r in labels}
    for r, c in zip(rows, cols, strict=True):
        matrix[r][c] += 1
    return matrix


def _r(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(value, digits)


def _scores(human: Sequence[str], judge: Sequence[str]) -> dict[str, Any]:
    return {
        "n": len(human),
        "agreement": _r(agreement(human, judge)),
        "kappa": _r(cohens_kappa(human, judge, CLASSES)),
    }


def summarise(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Every reported metric, from per-pair records with ``human``, ``judge``
    (``None`` if judging failed), ``ab_winner``, ``ba_winner``, ``ab_raw``,
    ``ba_raw``, ``position_bias``, ``n_votes`` and ``votes``."""
    judged = [r for r in records if r.get("judge") is not None]
    human = [r["human"] for r in judged]
    judge = [r["judge"] for r in judged]
    non_tie = [r for r in judged if r["human"] != "tie" and r["judge"] != "tie"]
    multi = [r for r in judged if r["n_votes"] >= 2]
    raw = Counter(r[k] for r in judged for k in ("ab_raw", "ba_raw"))
    # Judge vs individual human votes, pooled: comparable to the agreement
    # between two human votes on the same pair.
    vote_total = sum(sum(r["votes"].values()) for r in judged)
    vote_match = sum(
        r["votes"][{"a": "model_a", "b": "model_b", "tie": "tie"}[r["judge"]]]
        for r in judged
    )
    hh_pairs = hh_agree = 0
    for r in multi:
        votes = [label for label, k in r["votes"].items() for _ in range(k)]
        for i in range(len(votes)):
            for j in range(i + 1, len(votes)):
                hh_pairs += 1
                hh_agree += votes[i] == votes[j]
    multi_vote_total = sum(sum(r["votes"].values()) for r in multi)
    multi_vote_match = sum(
        r["votes"][{"a": "model_a", "b": "model_b", "tie": "tie"}[r["judge"]]]
        for r in multi
    )
    return {
        "pairs": len(records),
        "judged": len(judged),
        "errors": len(records) - len(judged),
        "three_class": _scores(human, judge),
        "non_tie": {
            **_scores([r["human"] for r in non_tie], [r["judge"] for r in non_tie]),
            "note": "pairs where neither the human majority nor the judge said tie",
        },
        "position_bias": {
            "pairs_orders_disagreed": sum(bool(r["position_bias"]) for r in judged),
            "rate": _r(
                sum(bool(r["position_bias"]) for r in judged) / len(judged)
                if judged
                else None
            ),
            "raw_answers": {k: raw.get(k, 0) for k in ("first", "second", "tie")},
        },
        "single_order": {
            "a_shown_first": _scores(human, [r["ab_winner"] for r in judged]),
            "b_shown_first": _scores(human, [r["ba_winner"] for r in judged]),
        },
        "multi_vote_pairs": _scores(
            [r["human"] for r in multi], [r["judge"] for r in multi]
        ),
        "judge_vs_individual_votes": {
            "votes": vote_total,
            "agreement": _r(vote_match / vote_total if vote_total else None),
            "multi_vote_pairs_votes": multi_vote_total,
            "multi_vote_pairs_agreement": _r(
                multi_vote_match / multi_vote_total if multi_vote_total else None
            ),
        },
        "human_vs_human_sample": {
            "vote_pairs": hh_pairs,
            "agreement": _r(hh_agree / hh_pairs if hh_pairs else None),
            "note": "two votes on the same multi-vote sample pair; inflated by "
            "sampling only pairs with a strict majority",
        },
        "label_counts": {
            "human": {c: human.count(c) for c in CLASSES},
            "judge": {c: judge.count(c) for c in CLASSES},
        },
        "confusion_human_rows_judge_cols": confusion(human, judge),
    }


# --- the run ------------------------------------------------------------------- #


def load_pairs(path: Path, limit: int | None) -> list[dict[str, Any]]:
    pairs = [json.loads(line) for line in path.read_text().splitlines() if line]
    if limit and limit < len(pairs):
        # Evenly spaced, so a short run still covers every question category.
        step = len(pairs) / limit
        pairs = [pairs[int(i * step)] for i in range(limit)]
    return pairs


class TimedProvider:
    """Delegates to a provider and records each real call's latency/tokens."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.latencies_ms: list[float] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.failures = 0

    @property
    def model_string(self) -> str:
        return self.inner.model_string

    async def complete(self, prompt: str, **kwargs: Any) -> Any:
        try:
            response = await self.inner.complete(prompt, **kwargs)
        except Exception:
            self.failures += 1
            raise
        self.latencies_ms.append(response.latency_ms)
        self.input_tokens += response.input_tokens or 0
        self.output_tokens += response.output_tokens or 0
        return response


async def judge_pairs(
    pairs: list[dict[str, Any]],
    judge: Any,
    *,
    concurrency: int,
    retries: int,
    log_every: int = 10,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(concurrency)
    started = time.perf_counter()
    done = 0

    async def one(pair: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        record: dict[str, Any] = {
            "id": pair["id"],
            "question_id": pair["question_id"],
            "n_votes": pair["n_votes"],
            "votes": pair["votes"],
            "human": HUMAN[pair["label"]],
            "judge": None,
        }
        async with semaphore:
            error = None
            for attempt in range(retries + 1):
                try:
                    verdict = await judge.compare(
                        pair["question"], pair["answer_a"], pair["answer_b"], RUBRIC
                    )
                except Exception as exc:  # noqa: BLE001 - recorded, run goes on
                    error = f"{type(exc).__name__}: {str(exc)[:200]}"
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                record.update(
                    judge=verdict.winner,
                    ab_raw=verdict.ab_raw,
                    ba_raw=verdict.ba_raw,
                    ab_winner=verdict.ab_winner,
                    ba_winner=verdict.ba_winner,
                    position_bias=verdict.position_bias,
                )
                error = None
                break
            if error:
                record["error"] = error
        done += 1
        if done % log_every == 0 or done == len(pairs):
            print(
                f"[{time.perf_counter() - started:7.1f}s] {done}/{len(pairs)} pairs",
                flush=True,
            )
        return record

    return list(await asyncio.gather(*(one(p) for p in pairs)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--limit", type=int, default=0, help="judge N pairs only")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--label", default="")
    parser.add_argument(
        "--no-write", action="store_true", help="print, don't write a result file"
    )
    args = parser.parse_args()

    # Read at import / first use by the library, so set before importing it.
    os.environ.setdefault("AEG_CLAUDE_MAX_PARALLEL", str(args.concurrency))
    os.environ.setdefault("AEG_LLM_CALL_BUDGET", "0")

    sys.path.insert(0, str(ROOT))
    from agent_eval_gates.evals.cache import KVCache
    from agent_eval_gates.evals.pairwise import PairwiseJudge
    from agent_eval_gates.llm import base as llm_base
    from agent_eval_gates.llm.base import get_provider
    from benchmarks._common import command_line, write_result

    if "fable" in args.model.lower():
        raise SystemExit("Fable models are not used")
    pairs = load_pairs(args.data, args.limit or None)
    provider = TimedProvider(get_provider(args.model))
    cache = KVCache(args.cache)
    cached_before = cache.count("pairwise")
    judge = PairwiseJudge(provider, cache)  # type: ignore[arg-type]
    print(
        f"judging {len(pairs)} pairs with {args.model}, concurrency {args.concurrency}"
    )
    started = time.perf_counter()
    records = asyncio.run(
        judge_pairs(pairs, judge, concurrency=args.concurrency, retries=args.retries)
    )
    wall_s = time.perf_counter() - started
    summary = summarise(records)
    lat = provider.latencies_ms
    summary["run"] = {
        "wall_s": round(wall_s, 1),
        "model_calls": llm_base.budget().calls,
        "model_calls_failed": provider.failures,
        "cache_entries_before": cached_before,
        "cache_entries_after": cache.count("pairwise"),
        "call_latency_s_p50": round(statistics.median(lat) / 1000, 2) if lat else None,
        "call_latency_s_p95": round(
            sorted(lat)[max(0, int(len(lat) * 0.95) - 1)] / 1000, 2
        )
        if lat
        else None,
        "input_tokens": provider.input_tokens,
        "output_tokens": provider.output_tokens,
    }
    cache.close()
    print(json.dumps({k: v for k, v in summary.items()}, indent=2))
    for record in records:
        if record.get("error"):
            print(f"error {record['id']}: {record['error']}", file=sys.stderr)
    if args.no_write:
        for r in records:
            print(
                f"{r['id'][:60]:60s} human={r['human']:4s} judge={str(r['judge']):4s} "
                f"ab={r.get('ab_raw')} ba={r.get('ba_raw')}"
            )
        return
    params = {
        "data": args.data.resolve().relative_to(ROOT).as_posix(),
        "model": args.model,
        "concurrency": args.concurrency,
        "claude_max_parallel": int(os.environ["AEG_CLAUDE_MAX_PARALLEL"]),
        "limit": args.limit or None,
        "retries": args.retries,
        "rubric": RUBRIC,
    }
    path = write_result(
        "judge_agreement",
        params=params,
        results={"summary": summary, "pairs": records},
        command=command_line(),
        label=args.label,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
