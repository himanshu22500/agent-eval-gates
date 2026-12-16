"""Gate configuration: which metrics block a merge, and by how much.

    version: 1
    metrics:
      pass_rate: {min: 0.8, max_drop: 0.05}
      tool_calls.pass_rate: {min: 1.0}
      judge.mean: {max_drop: 0.10, optional: true}
      latency_p95_ms: {max_increase_pct: 50}
    block_on_new_failures: true
    quarantine: []
    repeats: {alpha: 0.05, flaky: warn}

A rule mixes two kinds of threshold:

- **absolute** (``min``, ``max``): the run must meet it on its own. These are
  the only checks that apply when there is no baseline.
- **relative** to the baseline: ``max_drop`` (absolute drop, for metrics where
  higher is better), ``max_increase`` (absolute rise) and ``max_increase_pct``
  (relative rise in percent) for metrics where lower is better. Without a
  baseline, or when the baseline lacks the metric, they are skipped with a
  reason rather than failed: there is nothing to compare against.

A metric missing from the current run fails its rule, unless the rule is
``optional`` (then it is skipped): a judge metric is absent when the run used
deterministic scorers only, a required metric being absent is a broken run.

Metric names are the ones ``compute_metrics`` produces (``pass_rate``,
``latency_p95_ms``, ``<scorer>.mean``...); see ``evals/models.py``.

``repeats`` sets how cases run more than once (``aeg eval run --repeats``)
are judged: see ``RepeatRules``.

The file is versioned (``version: 1``, assumed when absent) so a config
written for a future, incompatible schema fails loudly instead of being read
with different meanings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# The gate config schema this code reads, and the schema of the JSON it writes.
SCHEMA_VERSION = 1


def format_number(value: float) -> str:
    """A threshold as people write it: ``0.8``, ``50``, ``0.05``."""
    return f"{value:g}"


class MetricRule(BaseModel):
    """The thresholds one metric must meet. At least one must be set."""

    model_config = ConfigDict(extra="forbid")

    min: float | None = None
    max: float | None = None
    max_drop: float | None = Field(default=None, ge=0)
    max_increase: float | None = Field(default=None, ge=0)
    max_increase_pct: float | None = Field(default=None, ge=0)
    # A missing metric is skipped instead of failed (e.g. a judge metric in a
    # run that used deterministic scorers only).
    optional: bool = False

    @model_validator(mode="after")
    def _has_a_threshold(self) -> MetricRule:
        if not (self.has_absolute or self.has_relative):
            raise ValueError(
                "a metric rule needs at least one of min, max, max_drop, "
                "max_increase, max_increase_pct"
            )
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"min {self.min} is above max {self.max}")
        return self

    @property
    def has_absolute(self) -> bool:
        return self.min is not None or self.max is not None

    @property
    def has_relative(self) -> bool:
        return (
            self.max_drop is not None
            or self.max_increase is not None
            or self.max_increase_pct is not None
        )

    def describe(self) -> str:
        """A short human description, e.g. ``≥ 0.8, drop ≤ 0.05``."""
        parts = []
        if self.min is not None:
            parts.append(f"≥ {format_number(self.min)}")
        if self.max is not None:
            parts.append(f"≤ {format_number(self.max)}")
        if self.max_drop is not None:
            parts.append(f"drop ≤ {format_number(self.max_drop)}")
        if self.max_increase is not None:
            parts.append(f"rise ≤ {format_number(self.max_increase)}")
        if self.max_increase_pct is not None:
            parts.append(f"rise ≤ {format_number(self.max_increase_pct)}%")
        text = ", ".join(parts)
        return f"{text} (optional)" if self.optional else text


class RepeatRules(BaseModel):
    """How the gate judges a case that both runs made several attempts at.

    A case counts as **regressed** only when it fails significantly more
    often than in the baseline: a one-sided Fisher exact test on the two
    runs' pass/fail counts gives ``p <= alpha``. A case that passed every
    attempt in the baseline and fails every attempt now is regressed
    whatever the p-value (with two attempts a side no p-value can reach
    0.05). A case that failed at least once now without being significantly
    worse is **flaky** when the baseline was intermittent too, and **newly
    flaky** when the baseline passed every attempt. ``flaky`` decides
    whether both kinds only warn or also block.

    A case either run made one attempt at is judged by the exact rule: it
    passed only if it passed every attempt.
    """

    model_config = ConfigDict(extra="forbid")

    # Significance level of the one-sided Fisher exact test. Lower blocks
    # less noise and needs more repeats to catch a real regression.
    alpha: float = Field(default=0.05, gt=0, lt=1)
    # warn: report flaky cases and leave them out of blocking; fail: block.
    flaky: Literal["warn", "fail"] = "warn"


class GateConfig(BaseModel):
    """What blocks a merge: metric rules, case flips, and a quarantine list.

    ``block_on_new_failures`` covers two kinds of case:

    - a case that passed in the baseline and fails now (a regression), and
    - a case that is not in the baseline and fails now. New cases usually come
      from the fix loop (``aeg fix from-trace``): a regression case that still
      fails means the fix has not landed, and that must block too.

    Case flips are only tracked against a baseline; without one, failing cases
    are reported but only absolute metric thresholds can block.

    ``quarantine`` lists case ids known to be flaky. Their flips are reported
    but never block, and they are left out of the gate's metrics, so a
    quarantined case flipping cannot block through ``pass_rate`` either.

    ``repeats`` decides how cases run several times in both runs are judged
    (``RepeatRules``): only a significant rise in a case's failure rate is a
    regression, and flaky cases warn or block.
    """

    model_config = ConfigDict(extra="forbid")

    version: int = SCHEMA_VERSION
    metrics: dict[str, MetricRule] = Field(default_factory=dict)
    block_on_new_failures: bool = True
    quarantine: list[str] = Field(default_factory=list)
    repeats: RepeatRules = Field(default_factory=RepeatRules)

    @field_validator("version", mode="before")
    @classmethod
    def _supported_version(cls, value: object) -> object:
        if value is None:
            return SCHEMA_VERSION
        try:
            major = int(str(value).split(".", 1)[0])
        except ValueError:
            raise ValueError(f"version must be a number, got {value!r}") from None
        if major != SCHEMA_VERSION:
            raise ValueError(
                f"gate config version {value} is not supported: this "
                f"agent-eval-gates reads version {SCHEMA_VERSION} "
                "(upgrade agent-eval-gates or rewrite the config)"
            )
        return major

    @classmethod
    def default(cls) -> GateConfig:
        """The config used when no file is given.

        ``pass_rate`` may not drop at all versus the baseline, and any case
        that passed may not fail. That is the strictest rule that needs no
        number tuned to a particular dataset: absolute floors and latency or
        cost budgets depend on the agent, so they are opt-in through a config
        file. Noisy cases belong in ``quarantine`` rather than in a looser
        default. Without a baseline the default checks nothing absolute, so a
        first run passes and can be promoted with ``aeg gate baseline``.
        """
        return cls(metrics={"pass_rate": MetricRule(max_drop=0.0)})

    @classmethod
    def load(cls, path: str | Path) -> GateConfig:
        """Read a YAML config. A file replaces the default entirely."""
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: a gate config is a mapping, got {data!r}")
        return cls.model_validate(data)
