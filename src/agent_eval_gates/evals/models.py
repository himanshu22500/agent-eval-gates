"""Datasets, cases, and run results: the data every other module exchanges.

A dataset file is YAML (``name``, ``description``, ``cases``) or JSONL (one
case per line, named after the file). A case is an input plus *expected
properties*: not one golden answer, but checks an agent's output and
trajectory must satisfy (contains, regex, JSON schema, which tools in what
order, a judge rubric).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from agent_eval_gates.evals.stats import mean_variance, pass_all_k, pass_at_k
from agent_eval_gates.tracing.tree import Retrieval, ToolCall


class ToolExpectation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    # Expected argument values; only the keys given are compared.
    arguments: dict[str, Any] | None = None


class Expected(BaseModel):
    """Properties an agent's run must have. Every field is optional."""

    model_config = ConfigDict(extra="forbid")

    output_equals: Any = None
    output_contains: list[str] = Field(default_factory=list)
    output_not_contains: list[str] = Field(default_factory=list)
    output_regex: str | None = None
    json_schema: dict[str, Any] | None = None
    tools: list[ToolExpectation] = Field(default_factory=list)
    # exact: these tools and no others, in this order. in_order: these tools
    # appear in this order (others may come between). any_order: all appear.
    tool_order: Literal["exact", "in_order", "any_order"] = "in_order"
    forbidden_tools: list[str] = Field(default_factory=list)
    max_tool_calls: int | None = None
    # State the run must leave its environment in, as recorded with
    # ``SpanHandle.set_environment``; only the keys given are compared.
    environment: dict[str, Any] | None = None
    # Ids of the documents the agent's searches must return, each in the first
    # ``retrieval_k`` results of some search (``None``: anywhere in them).
    relevant_documents: list[str] = Field(default_factory=list)
    retrieval_k: int | None = Field(default=None, ge=1)
    # Every number, date, time and id in the answer must be in the evidence:
    # the user's input, the tool results, the retrieved text.
    grounded: bool = False
    # The share of the answer's claims the evidence must support (LLM judge).
    faithfulness: float | None = Field(default=None, ge=0, le=1)
    # More evidence for both checks: facts from the agent's instructions, or
    # values it must work out ("6 days").
    known_facts: list[str] = Field(default_factory=list)
    rubric: str | None = None
    # Judge scores are 1-5; a case passes the judge at this score or above.
    judge_pass_score: int = 4

    @field_validator("tools", mode="before")
    @classmethod
    def _tool_names(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [{"name": v} if isinstance(v, str) else v for v in value]
        return value

    @field_validator("relevant_documents", "known_facts", mode="before")
    @classmethod
    def _as_text(cls, value: Any) -> Any:
        # YAML reads a bare 57 or 2026-12-03 as a number or a date.
        return [str(v) for v in value] if isinstance(value, list) else value

    def is_empty(self) -> bool:
        return self == Expected()


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    input: Any
    expected: Expected = Field(default_factory=Expected)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


SCHEMA_VERSION = 1
"""The dataset / report format version this release reads and writes.

Additive changes keep the version; a change that would make an older reader
misread a file bumps it, and readers refuse versions they don't know."""


def _check_schema_version(value: int) -> int:
    if value != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version {value}: this release of "
            f"agent-eval-gates reads version {SCHEMA_VERSION}"
        )
    return value


class Dataset(BaseModel):
    schema_version: int = SCHEMA_VERSION
    name: str
    description: str = ""
    cases: list[Case] = Field(default_factory=list)

    _version = field_validator("schema_version")(_check_schema_version)

    @field_validator("cases")
    @classmethod
    def _unique_ids(cls, cases: list[Case]) -> list[Case]:
        seen: set[str] = set()
        for case in cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id {case.id!r}")
            seen.add(case.id)
        return cases

    @classmethod
    def load(cls, path: str | Path) -> Dataset:
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            cases = [
                Case.model_validate_json(line)
                for line in text.splitlines()
                if line.strip()
            ]
            return cls(name=path.stem, cases=cases)
        data = yaml.safe_load(text) or {}
        if isinstance(data, list):
            data = {"cases": data}
        data.setdefault("name", path.stem)
        return cls.model_validate(data)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".jsonl":
            path.write_text(
                "".join(
                    json.dumps(c.model_dump(mode="json", exclude_defaults=True)) + "\n"
                    for c in self.cases
                ),
                encoding="utf-8",
            )
            return
        data = {
            "schema_version": self.schema_version,
            "name": self.name,
            "description": self.description,
            "cases": [
                c.model_dump(mode="json", exclude_defaults=True) for c in self.cases
            ],
        }
        path.write_text(
            yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=88),
            encoding="utf-8",
        )

    def add_case(self, case: Case, *, replace: bool = False) -> None:
        for index, existing in enumerate(self.cases):
            if existing.id == case.id:
                if not replace:
                    raise ValueError(f"case {case.id!r} already exists")
                self.cases[index] = case
                return
        self.cases.append(case)

    def get(self, case_id: str) -> Case:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(case_id)


# --- results ------------------------------------------------------------------ #


class Score(BaseModel):
    """One scorer's verdict on one case. ``value`` is 0..1."""

    name: str
    value: float
    passed: bool
    detail: str = ""


class AgentRun(BaseModel):
    """What the agent did on one case, read from its output and its trace."""

    case_id: str
    output: Any = None
    error: str | None = None
    trace_id: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    latency_ms: float = 0.0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    # The environment's state after the run, when the agent's trace records it.
    environment: Any = None
    # The searches the agent made (``retrieval`` spans).
    retrievals: list[Retrieval] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _omit_unset(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # A run without them keeps the JSON earlier releases wrote.
        data: dict[str, Any] = handler(self)
        if self.environment is None:
            data.pop("environment", None)
        if not self.retrievals:
            data.pop("retrievals", None)
        return data

    @property
    def output_text(self) -> str:
        if self.output is None:
            return ""
        if isinstance(self.output, str):
            return self.output
        return json.dumps(self.output, ensure_ascii=False, default=str)


class Attempt(BaseModel):
    """One run of a case and its scores. ``--repeats N`` gives a case N."""

    run: AgentRun
    scores: list[Score] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Every score passed and the run did not error."""
        return self.run.error is None and all(s.passed for s in self.scores)


class Spread(BaseModel):
    """Mean and sample variance of one per-case metric across attempts."""

    mean: float
    variance: float


class RepeatStats(BaseModel):
    """A repeated case in numbers.

    ``pass_at_k`` and ``pass_all_k`` are for ``k = attempts``: 1 when some
    (every) attempt passed, else 0. ``metrics`` holds the spread of
    ``latency_ms``, ``llm_calls``, ``tool_calls``, ``input_tokens``,
    ``output_tokens`` and, per scorer, ``<scorer>.value``.
    """

    attempts: int
    passes: int
    pass_at_k: float
    pass_all_k: float
    metrics: dict[str, Spread] = Field(default_factory=dict)


def _attempt_values(attempt: Attempt) -> dict[str, float]:
    run = attempt.run
    values = {
        "latency_ms": run.latency_ms,
        "llm_calls": float(run.llm_calls),
        "tool_calls": float(len(run.tool_calls)),
        "input_tokens": float(run.input_tokens),
        "output_tokens": float(run.output_tokens),
    }
    for score in attempt.scores:
        values[f"{score.name}.value"] = score.value
    return values


def repeat_stats(attempts: list[Attempt]) -> RepeatStats:
    """Pass counts and the spread of every per-case metric over ``attempts``."""
    n = len(attempts)
    passes = sum(a.passed for a in attempts)
    series: dict[str, list[float]] = {}
    for attempt in attempts:
        for name, value in _attempt_values(attempt).items():
            series.setdefault(name, []).append(value)
    metrics = {}
    for name, values in series.items():
        mean, variance = mean_variance(values)
        metrics[name] = Spread(mean=round(mean, 6), variance=round(variance, 6))
    return RepeatStats(
        attempts=n,
        passes=passes,
        pass_at_k=pass_at_k(n, passes, n),
        pass_all_k=pass_all_k(n, passes, n),
        metrics=metrics,
    )


class CaseResult(BaseModel):
    """One case of a run.

    A single run (the default) is ``run`` and ``scores``. With repeats,
    ``attempts`` holds every attempt in order and ``stats`` sums them up;
    ``run`` and ``scores`` are then the first failing attempt (else the
    first), so readers that know only one run, and the trace id the gate
    prints, point at a failure. A single run's JSON has neither field, so it
    is byte for byte what earlier releases wrote.
    """

    case_id: str
    run: AgentRun
    scores: list[Score] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    stats: RepeatStats | None = None

    @model_serializer(mode="wrap")
    def _single_run_format(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not self.attempts:
            data.pop("attempts", None)
        if self.stats is None:
            data.pop("stats", None)
        return data

    @classmethod
    def from_attempts(cls, case_id: str, attempts: list[Attempt]) -> CaseResult:
        """One attempt gives today's single-run result; more give repeats."""
        if not attempts:
            raise ValueError(f"case {case_id!r} has no attempts")
        if len(attempts) == 1:
            (only,) = attempts
            return cls(case_id=case_id, run=only.run, scores=only.scores)
        shown = next((a for a in attempts if not a.passed), attempts[0])
        return cls(
            case_id=case_id,
            run=shown.run,
            scores=shown.scores,
            attempts=attempts,
            stats=repeat_stats(attempts),
        )

    @property
    def passed(self) -> bool:
        """Every score passed and the run did not error, on every attempt.

        This is the gate's rule too. For a single run it is that run.
        """
        if self.attempts:
            return all(a.passed for a in self.attempts)
        return self.run.error is None and all(s.passed for s in self.scores)

    @property
    def all_attempts(self) -> list[Attempt]:
        """Every attempt; a single run is one."""
        return self.attempts or [Attempt(run=self.run, scores=self.scores)]

    @property
    def n_attempts(self) -> int:
        return len(self.attempts) or 1

    @property
    def passes(self) -> int:
        """How many attempts passed."""
        if self.attempts:
            return sum(a.passed for a in self.attempts)
        return int(self.passed)

    @property
    def intermittent(self) -> bool:
        """Passed on some attempts and failed on others."""
        return 0 < self.passes < self.n_attempts

    @property
    def failed_scores(self) -> list[Score]:
        return [s for s in self.scores if not s.passed]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[rank]


def compute_metrics(cases: list[CaseResult]) -> dict[str, float]:
    """The run's metrics, named the way gate configs refer to them.

    ``pass_rate``, ``error_rate``, ``n_cases``, ``latency_p50_ms``,
    ``latency_p95_ms``, ``llm_calls_mean``, ``tool_calls_mean``,
    ``input_tokens_mean``, ``output_tokens_mean``, and for each scorer
    ``<scorer>.pass_rate`` and ``<scorer>.mean`` over the cases it applied to.

    Every metric but ``n_cases`` is taken over attempts, so ``pass_rate`` is
    the share of attempts that passed: with one attempt per case that is the
    share of cases, and with repeats it estimates the same per-attempt
    probability, so runs with different repeat counts stay comparable. When
    cases were repeated, ``pass_at_k`` and ``pass_all_k`` are added: the mean
    over cases of pass@k and pass^k, ``k`` being the smallest attempt count.
    """
    n = len(cases)
    metrics: dict[str, float] = {"n_cases": float(n)}
    if not n:
        return metrics
    attempts = [a for c in cases for a in c.all_attempts]
    m = len(attempts)
    latencies = [a.run.latency_ms for a in attempts]
    metrics.update(
        pass_rate=sum(a.passed for a in attempts) / m,
        error_rate=sum(a.run.error is not None for a in attempts) / m,
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        llm_calls_mean=sum(a.run.llm_calls for a in attempts) / m,
        tool_calls_mean=sum(len(a.run.tool_calls) for a in attempts) / m,
        input_tokens_mean=sum(a.run.input_tokens for a in attempts) / m,
        output_tokens_mean=sum(a.run.output_tokens for a in attempts) / m,
    )
    by_scorer: dict[str, list[Score]] = {}
    for attempt in attempts:
        for score in attempt.scores:
            by_scorer.setdefault(score.name, []).append(score)
    for name, scores in sorted(by_scorer.items()):
        metrics[f"{name}.pass_rate"] = sum(s.passed for s in scores) / len(scores)
        metrics[f"{name}.mean"] = sum(s.value for s in scores) / len(scores)
    if m > n:
        k = min(c.n_attempts for c in cases)
        metrics["pass_at_k"] = (
            sum(pass_at_k(c.n_attempts, c.passes, k) for c in cases) / n
        )
        metrics["pass_all_k"] = (
            sum(pass_all_k(c.n_attempts, c.passes, k) for c in cases) / n
        )
    return {name: round(value, 6) for name, value in metrics.items()}


class RunReport(BaseModel):
    """One eval run: what ran, against what, and how it scored."""

    schema_version: int = SCHEMA_VERSION
    run_id: str
    dataset: str
    agent: str
    agent_version: str = ""
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_s: float = 0.0
    concurrency: int = 1
    # Attempts per case (`aeg eval run --repeats`); left out of the JSON when 1.
    repeats: int = Field(default=1, ge=1)
    metrics: dict[str, float] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)

    _version = field_validator("schema_version")(_check_schema_version)

    @model_serializer(mode="wrap")
    def _single_run_format(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.repeats == 1:
            data.pop("repeats", None)
        return data

    def case(self, case_id: str) -> CaseResult | None:
        return next((c for c in self.cases if c.case_id == case_id), None)

    @property
    def attempts_per_case(self) -> int:
        """How many times each case ran: 1 unless the run used ``--repeats``."""
        return max([self.repeats, *(c.n_attempts for c in self.cases)])

    @property
    def failing(self) -> list[CaseResult]:
        return [c for c in self.cases if not c.passed]

    @classmethod
    def load(cls, path: str | Path) -> RunReport:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
