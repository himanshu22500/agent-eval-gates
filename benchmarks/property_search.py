"""How many random worlds does it take to find each planted bug?

``eval_mutants.py`` asks whether the hand-written cases notice each bug in
``reference/disks/scripted.py``. This asks the same of the random worlds and
rules in ``tests/test_disks_properties.py``, which nobody wrote for a certain
bug: every search starts from its own seed and stops at the first world where
the broken agent breaks a rule. It also searches for a world that breaks the
correct agent, alone and sharing a cloud, and expects to find none. The bugs that
leave no trace in the state or the report are not searched for; the result lists them.

Offline, no model is called. The same code, seeds and Hypothesis version give
the same counts.

    uv run python benchmarks/property_search.py
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from os import cpu_count
from pathlib import Path
from random import Random
from typing import Any

import hypothesis
from _common import command_line, write_result
from hypothesis import Phase, find, settings
from hypothesis import strategies as st
from hypothesis.errors import NoSuchExample

from agent_eval_gates.reference.disks.scripted import BUGS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from test_disks_properties import (  # noqa: E402
    ONLY_IN_THE_PATH,
    PROFILE,
    SHARED,
    VISIBLE_BUGS,
    broken_rules,
    worlds,
)

CORRECT_SEEDS = 5


def search(
    strategy: st.SearchStrategy[Any],
    rules: Callable[[Any], dict[str, str]],
    *,
    seed: int,
    limit: int,
    shrink: bool = False,
) -> tuple[int, Any]:
    """The number of examples tried, and the failing one (``None``: no such)."""
    tried = 0

    def fails(example: Any) -> bool:
        nonlocal tried
        tried += 1
        return bool(rules(example))

    phases = [Phase.generate, Phase.shrink] if shrink else [Phase.generate]
    profile = settings(PROFILE, max_examples=limit, phases=phases)
    try:
        found = find(strategy, fails, settings=profile, random=Random(seed))
    except NoSuchExample:
        found = None
    return tried, found


def find_bug(bug: str, searches: int, limit: int) -> dict[str, Any]:
    def rules(world: Any) -> dict[str, str]:
        return broken_rules(world, bug)

    needed: list[int] = []
    broken: set[str] = set()
    for seed in range(searches):
        tried, world = search(worlds(), rules, seed=seed, limit=limit)
        if world is not None:
            needed.append(tried)
            broken |= rules(world).keys()
    _, smallest = search(worlds(), rules, seed=0, limit=limit, shrink=True)
    return {
        "description": BUGS[bug],
        "found": len(needed),
        "examples": needed,
        "median": statistics.median(needed) if needed else None,
        "worst": max(needed, default=None),
        "broken_rules": sorted(broken),
        "smallest_world": smallest and smallest.model_dump(exclude_defaults=True),
        "smallest_world_breaks": smallest and rules(smallest),
    }


def search_correct_agent(shared: bool, seed: int, limit: int) -> tuple[int, bool]:
    """The worlds tried, and whether one of them broke a rule."""
    if shared:
        tried, failing = search(
            st.fixed_dictionaries(SHARED),
            lambda run: broken_rules(**run),
            seed=seed,
            limit=limit,
        )
    else:
        tried, failing = search(worlds(), broken_rules, seed=seed, limit=limit)
    return tried, failing is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--searches", type=int, default=20, help="per bug")
    parser.add_argument("--limit", type=int, default=5000, help="examples per search")
    parser.add_argument(
        "--correct",
        type=int,
        default=10_000,
        help=f"worlds for the correct agent, from each of {CORRECT_SEEDS} seeds",
    )
    parser.add_argument("--workers", type=int, default=max(1, (cpu_count() or 2) // 2))
    args = parser.parse_args()

    # Every search has its own seed, so running them side by side changes nothing.
    with ProcessPoolExecutor(args.workers) as pool:
        runs = {
            how: [
                pool.submit(search_correct_agent, shared, seed, args.correct)
                for seed in range(CORRECT_SEEDS)
            ]
            for how, shared in (("alone", False), ("sharing_a_cloud", True))
        }
        found = {
            bug: pool.submit(find_bug, bug, args.searches, args.limit)
            for bug in VISIBLE_BUGS
        }
        bugs = {bug: future.result() for bug, future in found.items()}
        correct = {
            how: {
                "worlds": sum(future.result()[0] for future in futures),
                "broke_a_rule": any(future.result()[1] for future in futures),
            }
            for how, futures in runs.items()
        }

    print(f"{'bug':16} found  median  worst  broken rules")
    for bug, row in bugs.items():
        print(
            f"{bug:16} {row['found']:2}/{args.searches} {row['median']!s:>7} "
            f"{row['worst']!s:>6}  {', '.join(row['broken_rules'])}"
        )
    for how, row in correct.items():
        outcome = "BROKE A RULE" if row["broke_a_rule"] else "no rule broken"
        print(f"correct agent, {how}: {row['worlds']} worlds, {outcome}")
    path = write_result(
        "property_search",
        params={
            "searches": args.searches,
            "seeds": f"0 to {args.searches - 1}",
            "limit": args.limit,
            "correct": args.correct,
            "correct_seeds": f"0 to {CORRECT_SEEDS - 1}",
            "hypothesis": hypothesis.__version__,
        },
        results={
            "correct_agent": correct,
            "bugs": bugs,
            "not_searched": list(ONLY_IN_THE_PATH),
        },
        command=command_line(),
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
