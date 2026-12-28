"""Human review: pick judged cases for a person to label, then measure the
LLM judge against those labels.

The person gets a CSV without the judge's verdict in it. Which cases are in
the file depends on that verdict, though: every judge failure, every pass that
only just made it, and a random sample of the clear passes, without which the
judge's false passes could never be found. So agreement counted on the file is
not agreement on the run. ``ReviewKey`` records why each case was picked, and
``score_review`` lets every label count for the cases it stands for.
"""

from __future__ import annotations

import csv
import io
import random
import re
from collections import Counter
from collections.abc import Collection
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from agent_eval_gates.evals.models import (
    AgentRun,
    Case,
    CaseResult,
    Dataset,
    RunReport,
)
from agent_eval_gates.evals.report import agent_label
from agent_eval_gates.evals.scorers import LLMJudge, render_tool_calls, render_value
from agent_eval_gates.evals.stats import (
    cohens_kappa,
    effective_sample_size,
    wilson_interval,
)

COLUMNS = ("case_id", "input", "output", "tool_calls", "rubric", "label", "note")
LABELS = ("pass", "fail", "unsure")

MIN_PER_LABEL = 10
"""Fewest ``pass`` and fewest ``fail`` labels that support a conclusion. Kappa
hangs on the rarer of the two: with a handful, one label can turn the result."""

Label = Literal["pass", "fail"]
Reason = Literal["judge_fail", "borderline_pass", "clear_pass"]

REASONS: dict[Reason, str] = {
    "judge_fail": "judge failures",
    "borderline_pass": "passes at the pass line",
    "clear_pass": "clear passes",
}


# --- the judge's verdicts ------------------------------------------------------ #

# LLMJudge's detail for a real verdict. "judge error: ..." and "not judged: ..."
# are failed scores too, but not opinions a person can agree with.
_VERDICT = re.compile(r"([1-5])/5:")


class Judged(NamedTuple):
    run: AgentRun
    score: int  # 1-5
    label: Label
    detail: str


def judged(result: CaseResult) -> Judged | None:
    """The attempt a person reviews, with the judge's verdict on it.

    It is the first attempt the judge gave a verdict on. A repeated case's own
    ``run`` is its first *failing* attempt; reviewing that would make the judge
    look stricter, and the agent worse, than on a typical attempt.
    """
    for attempt in result.all_attempts:
        for score in attempt.scores:
            verdict = _VERDICT.match(score.detail)
            if score.name == LLMJudge.name and verdict:
                label: Label = "pass" if score.passed else "fail"
                return Judged(attempt.run, int(verdict[1]), label, score.detail)
    return None


# --- export -------------------------------------------------------------------- #


class ReviewKey(BaseModel):
    """Why each case is in the review file. It gives the judge's verdicts away,
    so it is a file of its own that the reviewer does not get."""

    run_id: str
    seed: int
    # Judged cases in the whole run, and the ones picked, by reason.
    population: dict[Reason, int]
    picked: dict[str, Reason]

    @classmethod
    def load(cls, path: str | Path) -> ReviewKey:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")


def key_path(labels: Path) -> Path:
    """Where the key of a review file lives: ``review.csv``, ``review.key.json``."""
    return labels.with_suffix(".key.json")


def _reason(verdict: Judged, case: Case) -> Reason:
    line = case.expected.judge_pass_score
    if verdict.label != ("pass" if verdict.score >= line else "fail"):
        raise ValueError(
            f"case {case.id!r} scored {verdict.score}/5 and the run calls that a "
            f"{verdict.label}, but the dataset's pass line is {line}: the dataset "
            "changed since the run"
        )
    if verdict.label == "fail":
        return "judge_fail"
    return "borderline_pass" if verdict.score == line else "clear_pass"


def _row(case: Case, run: AgentRun) -> dict[str, str]:
    """What the judge was shown, cut to the same lengths."""
    output = render_value(run.output_text if run.output is not None else "(no output)")
    if run.error:
        output += f"\n\nThe run ended with an error: {run.error}"
    return {
        "case_id": case.id,
        "input": render_value(case.input),
        "output": output,
        "tool_calls": render_tool_calls(run.tool_calls),
        "rubric": (case.expected.rubric or "").strip(),
    }


def build_review(
    report: RunReport, dataset: Dataset, *, sample: int, seed: int
) -> tuple[list[dict[str, str]], ReviewKey]:
    """The rows for a person to label, in the run's order, and their key.

    ``dataset`` is the one the run used: a report holds neither inputs, rubrics
    nor pass lines. ``sample`` is how many clear passes to draw.
    """
    cases = {c.id: c for c in dataset.cases}
    reasons: dict[str, Reason] = {}
    rows: dict[str, dict[str, str]] = {}
    for result in report.cases:
        verdict = judged(result)
        if verdict is None:
            continue
        case = cases.get(result.case_id)
        if case is None or not case.expected.rubric:
            raise ValueError(
                f"the judge scored case {result.case_id!r}, but the dataset has no "
                "rubric for it: pass the dataset the run used"
            )
        reasons[case.id] = _reason(verdict, case)
        rows[case.id] = _row(case, verdict.run)
    if not reasons:
        raise ValueError("the report has no case with a judge verdict")
    clear = [case_id for case_id, reason in reasons.items() if reason == "clear_pass"]
    drawn = set(random.Random(seed).sample(clear, min(sample, len(clear))))
    picked = {
        case_id: reason
        for case_id, reason in reasons.items()
        if reason != "clear_pass" or case_id in drawn
    }
    sizes = Counter(reasons.values())
    key = ReviewKey(
        run_id=report.run_id,
        seed=seed,
        population={reason: sizes[reason] for reason in REASONS if sizes[reason]},
        picked=picked,
    )
    return [rows[case_id] for case_id in picked], key


# --- the CSV ------------------------------------------------------------------- #

# The last four are the full-width forms, which some spreadsheets also accept.
_FORMULA_START = ("=", "+", "-", "@", "＝", "＋", "－", "＠")


def _cell(text: str) -> str:
    """``text`` as a cell a spreadsheet won't run: a model wrote most of these,
    and ``=HYPERLINK(...)`` in one would be a live formula. The leading quote
    is the usual way to mark a cell as text."""
    return "'" + text if text.lstrip().startswith(_FORMULA_START) else text


def write_review(path: Path, rows: list[dict[str, str]]) -> None:
    # The byte order mark is what makes Excel read the file as UTF-8.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([_cell(row.get(column, "")) for column in COLUMNS])


class HumanLabel(NamedTuple):
    label: str  # one of LABELS
    note: str


def read_labels(path: Path, case_ids: Collection[str]) -> dict[str, HumanLabel]:
    """The filled-in labels by case id; rows without one are left out.

    Reads what spreadsheets make of the file: any quoting, line ending or
    column order, a byte order mark, ``;`` or tabs for commas, stray spaces
    and capitals. Anything it can't place is an error, never a skipped label.
    """
    # Only ids and labels matter, so an odd encoding of the rest is no reason
    # to refuse the file.
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    separator = max(",;\t", key=text.partition("\n")[0].count)
    try:
        header, *rows = csv.reader(io.StringIO(text), delimiter=separator)
    except (csv.Error, ValueError) as exc:
        raise ValueError(f"not a CSV file: {exc}") from exc
    names = [name.strip().lower() for name in header]
    if missing := {"case_id", "label"} - set(names):
        raise ValueError(f"no column named {' or '.join(sorted(missing))}")

    # Some spreadsheets drop the quote _cell put in front of an id.
    known = {_cell(i).strip(): i for i in case_ids} | {i.strip(): i for i in case_ids}
    labels: dict[str, HumanLabel] = {}
    problems = []
    for number, cells in enumerate(rows, start=2):
        row = {k: v.strip() for k, v in zip(names, cells, strict=False)}
        label = row.get("label", "").lower()
        if not label:
            continue
        cell = row.get("case_id", "")
        case_id = known.get(cell)
        if label not in LABELS:
            problems.append(f"row {number}: {label!r} is not pass, fail or unsure")
        elif case_id is None:
            problems.append(f"row {number}: {cell!r} is not an exported case")
        elif case_id in labels:
            problems.append(f"row {number}: {case_id!r} is labelled twice")
        else:
            labels[case_id] = HumanLabel(label, row.get("note", ""))
    if problems:
        more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
        raise ValueError("; ".join(problems[:5]) + more)
    return labels


# --- score --------------------------------------------------------------------- #


class Coverage(BaseModel):
    """Cases with one ``Reason``: in the run, in the file, labelled pass/fail."""

    run: int
    exported: int
    labelled: int


class FalsePasses(BaseModel):
    """Of the cases the judge passed, the share the person would fail."""

    judge_passes: int  # in the whole run
    rate: float
    low: float  # 95 % confidence interval
    high: float


class Disagreement(BaseModel):
    case_id: str
    human: Label
    judge: Label
    judge_detail: str
    note: str = ""
    trace_id: str | None = None


class ReviewScore(BaseModel):
    """The judge against a person. ``agreement``, ``kappa`` and
    ``false_passes`` are estimates for the whole run; ``confusion`` (person,
    then judge) counts the labels in the file."""

    run_id: str
    dataset: str
    agent: str
    labelled: int  # pass or fail
    unsure: int
    unlabelled: int
    coverage: dict[Reason, Coverage]
    confusion: dict[Label, dict[Label, int]]
    agreement: float | None = None
    kappa: float | None = None
    false_passes: FalsePasses | None = None
    min_kappa: float
    outcome: Literal["pass", "fail", "inconclusive"]
    # Why nothing can be concluded; empty unless ``inconclusive``.
    inconclusive: list[str] = Field(default_factory=list)
    # The judge's false passes first.
    disagreements: list[Disagreement] = Field(default_factory=list)


class _Pair(NamedTuple):
    human: Label
    judge: Label
    weight: float  # how many cases of the run this label stands for


def _agreement(pairs: list[_Pair]) -> float:
    same = sum(p.weight for p in pairs if p.human == p.judge)
    return round(same / sum(p.weight for p in pairs), 6)


def _kappa(pairs: list[_Pair]) -> float | None:
    kappa = cohens_kappa(
        [p.human for p in pairs],
        [p.judge for p in pairs],
        weights=[p.weight for p in pairs],
    )
    return None if kappa is None else round(kappa, 6)


def _false_passes(pairs: list[_Pair], judge_passes: int) -> FalsePasses | None:
    passed = [p for p in pairs if p.judge == "pass"]
    if not passed:
        return None
    weights = [p.weight for p in passed]
    rate = sum(p.weight for p in passed if p.human == "fail") / sum(weights)
    low, high = wilson_interval(rate, effective_sample_size(weights))
    return FalsePasses(
        judge_passes=judge_passes,
        rate=round(rate, 6),
        low=round(low, 6),
        high=round(high, 6),
    )


def score_review(
    report: RunReport,
    key: ReviewKey,
    labels: dict[str, HumanLabel],
    *,
    min_kappa: float,
) -> ReviewScore:
    """Compare the judge with the person's ``pass`` and ``fail`` labels.

    A label stands for ``cases in the run / cases labelled`` among the cases
    picked for the same reason. That treats ``unsure`` and empty rows as if
    they would have turned out like the labelled ones.
    """
    if report.run_id != key.run_id:
        raise ValueError(
            f"the review was exported from run {key.run_id}, but the report is run "
            f"{report.run_id}"
        )
    verdicts = {c.case_id: v for c in report.cases if (v := judged(c))}
    decided: dict[str, Label] = {
        case_id: "pass" if human.label == "pass" else "fail"
        for case_id, human in labels.items()
        if human.label != "unsure"
    }
    exported = Counter(key.picked.values())
    labelled = Counter(key.picked[case_id] for case_id in decided)
    pairs = [
        _Pair(
            human,
            verdicts[case_id].label,
            key.population[key.picked[case_id]] / labelled[key.picked[case_id]],
        )
        for case_id, human in decided.items()
    ]

    doubts = [
        f"none of the {size} {REASONS[reason]} is labelled, so the whole run can't "
        "be estimated"
        for reason, size in key.population.items()
        if not labelled[reason]
    ]
    complete = not doubts
    agreement = _agreement(pairs) if complete else None
    kappa = _kappa(pairs) if complete else None
    if complete and kappa is None:
        doubts.append(
            "kappa is undefined: the person and the judge both said "
            f"{pairs[0].human} every time"
        )
    counts = Counter(p.human for p in pairs)
    sides: tuple[Label, Label] = ("pass", "fail")
    doubts += [
        f"too few labels: {counts[side]} {side}, at least {MIN_PER_LABEL} needed"
        for side in sides
        if counts[side] < MIN_PER_LABEL
    ]
    # The false passes are what a review is for, and only these labels show them.
    judge_passes = sum(n for r, n in key.population.items() if r != "judge_fail")
    checked = sum(p.judge == "pass" for p in pairs)
    if 0 < checked < min(MIN_PER_LABEL, judge_passes):
        doubts.append(
            f"too few of the {judge_passes} cases the judge passed are labelled: "
            f"{checked}, at least {min(MIN_PER_LABEL, judge_passes)} needed"
        )
    outcome: Literal["pass", "fail", "inconclusive"] = "inconclusive"
    if kappa is not None and not doubts:
        outcome = "pass" if kappa >= min_kappa else "fail"

    table = Counter((p.human, p.judge) for p in pairs)
    disagreements = [
        Disagreement(
            case_id=case_id,
            human=human,
            judge=verdicts[case_id].label,
            judge_detail=verdicts[case_id].detail,
            note=labels[case_id].note,
            trace_id=verdicts[case_id].run.trace_id,
        )
        for case_id, human in decided.items()
        if human != verdicts[case_id].label
    ]
    return ReviewScore(
        run_id=report.run_id,
        dataset=report.dataset,
        agent=agent_label(report),
        labelled=len(pairs),
        unsure=len(labels) - len(decided),
        unlabelled=len(key.picked) - len(labels),
        coverage={
            reason: Coverage(
                run=size, exported=exported[reason], labelled=labelled[reason]
            )
            for reason, size in key.population.items()
        },
        confusion={h: {j: table[h, j] for j in sides} for h in sides},
        agreement=agreement,
        kappa=kappa,
        false_passes=_false_passes(pairs, judge_passes) if complete else None,
        min_kappa=min_kappa,
        outcome=outcome,
        inconclusive=doubts,
        disagreements=sorted(disagreements, key=lambda d: d.judge != "pass"),
    )
