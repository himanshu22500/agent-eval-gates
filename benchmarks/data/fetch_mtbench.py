"""Draw the human-labelled sample the judge-agreement benchmark runs on.

Source: the expert pairwise votes in ``lmsys/mt_bench_human_judgments``
(split ``human``) on Hugging Face, read through the datasets-server rows API.
The dataset's license is read from its card first and recorded; the script
stops unless it is one that allows redistribution (CC-BY-4.0 at the time of
writing, which requires attribution: see ``benchmarks/data/README.md``).

How the sample is drawn (all deterministic for a given dataset revision):

1. Keep turn-1 judgments only (the first user message and first answers).
2. Group votes by ``(question_id, model_a, model_b)``. A group whose two
   models appear in the other order elsewhere is folded into one group, with
   those votes flipped (``model_a`` <-> ``model_b``).
3. A vote is ``model_a``, ``model_b`` or ``tie`` (any ``tie*`` value).
   The label is the strict-majority vote (more than half of the group's
   votes); groups with no strict majority are dropped.
4. Sample ``--n`` groups with ``random.Random(--seed)``, stratified by label
   so the model_a / model_b / tie mix matches the labelled groups
   (largest-remainder allocation; groups sorted by key before sampling).

Writes ``benchmarks/data/mtbench_human_300.jsonl`` (one pair per line) and
``benchmarks/results/mtbench_sample.json`` (source statistics, including the
human-human agreement on the source, for context next to the judge's).

  uv run python benchmarks/data/fetch_mtbench.py --n 300 --seed 20261206
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

DATASET = "lmsys/mt_bench_human_judgments"
SPLIT = "human"
CARD_URL = f"https://huggingface.co/api/datasets/{DATASET}"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
PAGE = 100
LABELS = ("model_a", "model_b", "tie")
# Licenses that allow redistributing a sample, with attribution where required.
ALLOWED_LICENSES = {"cc-by-4.0", "cc-by-3.0", "cc0-1.0", "mit", "apache-2.0"}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CACHE = ROOT / "benchmarks" / ".cache" / "mtbench"


def _get(client: httpx.Client, url: str, params: dict | None = None) -> Any:
    for attempt in range(6):
        try:
            response = client.get(url, params=params)
            if response.status_code == 200:
                return response.json()
            if response.status_code not in (429, 500, 502, 503, 504):
                response.raise_for_status()
        except httpx.TransportError:
            if attempt == 5:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(f"giving up on {url} {params}")


def fetch_card(client: httpx.Client) -> dict[str, Any]:
    card = _get(client, CARD_URL)
    license_ = (card.get("cardData") or {}).get("license")
    if not license_:
        tags = [t for t in card.get("tags", []) if t.startswith("license:")]
        license_ = tags[0].split(":", 1)[1] if tags else None
    return {"license": license_, "sha": card.get("sha"), "url": CARD_URL}


def fetch_rows(client: httpx.Client, *, refresh: bool) -> list[dict[str, Any]]:
    """Every row of the split, cached under ``benchmarks/.cache/mtbench``."""
    cached = CACHE / f"{SPLIT}.json"
    if cached.exists() and not refresh:
        return json.loads(cached.read_text())
    rows: list[dict[str, Any]] = []
    offset, total = 0, None
    while total is None or offset < total:
        page = _get(
            client,
            ROWS_URL,
            {
                "dataset": DATASET,
                "config": "default",
                "split": SPLIT,
                "offset": offset,
                "length": PAGE,
            },
        )
        total = int(page["num_rows_total"])
        batch = [r["row"] for r in page["rows"]]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
    if len(rows) != total:
        raise RuntimeError(f"fetched {len(rows)} rows, the split has {total}")
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(json.dumps(rows))
    return rows


def vote_of(winner: str) -> str:
    winner = winner.strip().lower()
    if winner.startswith("tie"):
        return "tie"
    if winner in ("model_a", "model_b"):
        return winner
    raise ValueError(f"unknown winner value {winner!r}")


_FLIP = {"model_a": "model_b", "model_b": "model_a", "tie": "tie"}


def _first_turn(conversation: list[dict[str, str]]) -> tuple[str, str]:
    user = next(m["content"] for m in conversation if m["role"] == "user")
    answer = next(m["content"] for m in conversation if m["role"] == "assistant")
    return user, answer


def build_groups(rows: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    """Turn-1 votes grouped by (question_id, model_a, model_b), models in the
    order first seen; a reversed duplicate's votes are flipped into it."""
    groups: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        if int(row["turn"]) != 1:
            continue
        qid, a, b = int(row["question_id"]), row["model_a"], row["model_b"]
        vote = vote_of(row["winner"])
        key, flipped = (qid, a, b), False
        if key not in groups and (qid, b, a) in groups:
            key, flipped = (qid, b, a), True
        question, answer_a = _first_turn(row["conversation_a"])
        _, answer_b = _first_turn(row["conversation_b"])
        if flipped:
            answer_a, answer_b = answer_b, answer_a
        if key in groups:
            group = groups[key]
            if (group["answer_a"], group["answer_b"]) != (answer_a, answer_b):
                group["answer_mismatches"] += 1
        else:
            groups[key] = {
                "question_id": qid,
                "model_a": a,
                "model_b": b,
                "question": question,
                "answer_a": answer_a,
                "answer_b": answer_b,
                "votes": [],
                "judges": [],
                "answer_mismatches": 0,
            }
        groups[key]["votes"].append(_FLIP[vote] if flipped else vote)
        groups[key]["judges"].append(row["judge"])
    return groups


def majority(votes: list[str]) -> str | None:
    """The vote held by more than half of ``votes``, else ``None``."""
    if not votes:
        return None
    label, count = Counter(votes).most_common(1)[0]
    return label if count * 2 > len(votes) else None


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """Split ``n`` across labels in proportion to ``counts`` (largest remainder)."""
    total = sum(counts.values())
    quotas = {k: n * v / total for k, v in counts.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    order = sorted(counts, key=lambda k: (-(quotas[k] - alloc[k]), LABELS.index(k)))
    for k in order[: n - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def human_agreement(groups: list[dict[str, Any]]) -> dict[str, Any]:
    """Agreement between two different human votes on the same pair, pooled
    over every vote pair within every group with two or more votes: with ties
    (3-class), and without (only vote pairs where neither vote is a tie)."""
    agree = pairs = agree_nt = pairs_nt = 0
    for group in groups:
        votes = group["votes"]
        for i in range(len(votes)):
            for j in range(i + 1, len(votes)):
                pairs += 1
                agree += votes[i] == votes[j]
                if "tie" not in (votes[i], votes[j]):
                    pairs_nt += 1
                    agree_nt += votes[i] == votes[j]
    return {
        "vote_pairs": pairs,
        "agreement": round(agree / pairs, 4) if pairs else None,
        "vote_pairs_no_tie": pairs_nt,
        "agreement_no_tie": round(agree_nt / pairs_nt, 4) if pairs_nt else None,
    }


def draw_sample(
    groups: dict[tuple, dict[str, Any]], n: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    labelled: dict[str, list[tuple]] = defaultdict(list)
    for key, group in groups.items():
        label = majority(group["votes"])
        if label is not None:
            labelled[label].append(key)
    counts = {label: len(labelled[label]) for label in LABELS}
    if n > sum(counts.values()):
        raise SystemExit(f"only {sum(counts.values())} labelled groups, asked {n}")
    alloc = allocate(counts, n)
    rng = random.Random(seed)
    chosen: list[tuple[tuple, str]] = []
    for label in LABELS:
        keys = sorted(labelled[label])
        chosen += [(key, label) for key in rng.sample(keys, alloc[label])]
    records = []
    for key, label in sorted(chosen):
        group = groups[key]
        votes = Counter(group["votes"])
        records.append(
            {
                "id": f"q{group['question_id']}:{group['model_a']}:{group['model_b']}",
                "question_id": group["question_id"],
                "model_a": group["model_a"],
                "model_b": group["model_b"],
                "question": group["question"],
                "answer_a": group["answer_a"],
                "answer_b": group["answer_b"],
                "label": label,
                "n_votes": len(group["votes"]),
                "votes": {k: votes.get(k, 0) for k in LABELS},
            }
        )
    stats = {
        "labelled_groups": sum(counts.values()),
        "labelled_by_label": counts,
        "sample_by_label": alloc,
    }
    return records, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument(
        "--out", type=Path, default=HERE / "mtbench_human_300.jsonl", help="JSONL"
    )
    parser.add_argument("--refresh", action="store_true", help="re-download rows")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    from benchmarks._common import command_line, write_result

    with httpx.Client(timeout=60, headers={"User-Agent": "aeg-benchmarks"}) as client:
        card = fetch_card(client)
        print(f"{DATASET}: license {card['license']}, revision {card['sha']}")
        if (card["license"] or "").lower() not in ALLOWED_LICENSES:
            raise SystemExit(
                f"license {card['license']!r} is not in {sorted(ALLOWED_LICENSES)}; "
                "not redistributing a sample"
            )
        rows = fetch_rows(client, refresh=args.refresh)

    turn1 = [r for r in rows if int(r["turn"]) == 1]
    raw_winners = Counter(r["winner"] for r in turn1)
    groups = build_groups(rows)
    reversed_folded = sum(
        1
        for r in turn1
        if (int(r["question_id"]), r["model_a"], r["model_b"]) not in groups
    )
    mismatches = sum(g["answer_mismatches"] for g in groups.values())
    repeat_judges = sum(
        len(g["judges"]) - len(set(g["judges"])) for g in groups.values()
    )
    records, stats = draw_sample(groups, args.n, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    multi = [g for g in groups.values() if len(g["votes"]) >= 2]
    sample_votes = Counter(r["n_votes"] for r in records)
    results = {
        "dataset": DATASET,
        "split": SPLIT,
        "license": card["license"],
        "revision": card["sha"],
        "rows": len(rows),
        "turn1_rows": len(turn1),
        "turn1_winner_values": dict(sorted(raw_winners.items())),
        "turn1_groups": len(groups),
        "reversed_votes_folded": reversed_folded,
        "answer_mismatches": mismatches,
        "repeat_votes_same_judge": repeat_judges,
        "groups_without_majority": len(groups) - stats["labelled_groups"],
        **stats,
        "sample_size": len(records),
        "sample_n_votes": {str(k): v for k, v in sorted(sample_votes.items())},
        # Different models sometimes gave the very same answer; the judge
        # sees two identical responses (and one prompt for both orders).
        "sample_identical_answers": sum(
            r["answer_a"] == r["answer_b"] for r in records
        ),
        "human_human_source": {
            "groups": len(multi),
            **human_agreement(multi),
        },
        "output": args.out.resolve().relative_to(ROOT).as_posix(),
    }
    path = write_result(
        "mtbench_sample",
        params={"n": args.n, "seed": args.seed, "turn": 1},
        results=results,
        command=command_line(),
    )
    print(json.dumps(results, indent=2))
    print(f"wrote {args.out} and {path}")


if __name__ == "__main__":
    main()
