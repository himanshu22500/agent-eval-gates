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
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent_eval_gates.tracing.tree import ToolCall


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
    rubric: str | None = None
    # Judge scores are 1-5; a case passes the judge at this score or above.
    judge_pass_score: int = 4

    @field_validator("tools", mode="before")
    @classmethod
    def _tool_names(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [{"name": v} if isinstance(v, str) else v for v in value]
        return value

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

    @property
    def output_text(self) -> str:
        if self.output is None:
            return ""
        if isinstance(self.output, str):
            return self.output
        return json.dumps(self.output, ensure_ascii=False, default=str)


class CaseResult(BaseModel):
    case_id: str
    run: AgentRun
    scores: list[Score] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Every score passed and the run did not error (the gate's rule too)."""
        return self.run.error is None and all(s.passed for s in self.scores)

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
    """
    n = len(cases)
    metrics: dict[str, float] = {"n_cases": float(n)}
    if not n:
        return metrics
    latencies = [c.run.latency_ms for c in cases]
    metrics.update(
        pass_rate=sum(c.passed for c in cases) / n,
        error_rate=sum(c.run.error is not None for c in cases) / n,
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        llm_calls_mean=sum(c.run.llm_calls for c in cases) / n,
        tool_calls_mean=sum(len(c.run.tool_calls) for c in cases) / n,
        input_tokens_mean=sum(c.run.input_tokens for c in cases) / n,
        output_tokens_mean=sum(c.run.output_tokens for c in cases) / n,
    )
    by_scorer: dict[str, list[Score]] = {}
    for case in cases:
        for score in case.scores:
            by_scorer.setdefault(score.name, []).append(score)
    for name, scores in sorted(by_scorer.items()):
        metrics[f"{name}.pass_rate"] = sum(s.passed for s in scores) / len(scores)
        metrics[f"{name}.mean"] = sum(s.value for s in scores) / len(scores)
    return {k: round(v, 6) for k, v in metrics.items()}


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
    metrics: dict[str, float] = Field(default_factory=dict)
    cases: list[CaseResult] = Field(default_factory=list)

    _version = field_validator("schema_version")(_check_schema_version)

    def case(self, case_id: str) -> CaseResult | None:
        return next((c for c in self.cases if c.case_id == case_id), None)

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
