"""Dataset cases as pytest tests.

    from agent_eval_gates.testing import eval_cases
    from my_app import agent

    @eval_cases("evals/disks.yaml", repeats=3)
    def test_disks(aeg_case):
        aeg_case.check(agent)

Every case is one test named after its id (``test_disks[idle-disk]``), and
``pytest -k policy`` also selects the cases tagged ``policy``. ``check`` runs
the case as ``aeg eval run`` would and fails with what went wrong. The test
may be ``async def``, with or without an async pytest plugin.

The decorator is all a test module needs. If a module only imports tests that
were decorated in another one, name this module in ``pytest_plugins`` in the
top ``conftest.py``.

This module needs pytest, which the package does not install. Nothing else
in the package imports it. (PYTEST_DONT_REWRITE: it has no test assertions.)
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import itertools
import os
import shlex
import sys
import warnings
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

import pytest
import yaml

from agent_eval_gates.config import get_settings
from agent_eval_gates.evals.models import AgentRun, Case, CaseResult, Dataset, Score
from agent_eval_gates.evals.runner import EvalRunner, run_with_agent
from agent_eval_gates.evals.scorers import _short, default_scorers
from agent_eval_gates.llm.base import BaseProvider, get_provider
from agent_eval_gates.llm.fake import FakeProvider
from agent_eval_gates.tracing.sdk import ROUTER, flush_tracing
from agent_eval_gates.tracing.store import SQLiteSpanExporter

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")


def eval_cases(
    dataset: str | Path,
    *,
    repeats: int = 1,
    min_passes: int | None = None,
    judge: str | BaseProvider | None = None,
) -> Callable[[F], F]:
    """Run the decorated test once per case of ``dataset``, as ``aeg_case``.

    A relative path starts at the current directory, as for ``aeg eval run``.
    ``repeats`` runs the agent that many times per case, and ``min_passes`` of
    those attempts must pass (default: all). ``judge`` is a model string or a
    provider for the checks that need a model; without one they are skipped
    with a warning, and no model is called.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, got {repeats}")
    needed = repeats if min_passes is None else min_passes
    if not 1 <= needed <= repeats:
        raise ValueError(f"min_passes must be 1 to {repeats} (repeats), got {needed}")
    path = Path(dataset).absolute()
    try:
        data = Dataset.load(path)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise pytest.Collector.CollectError(
            f"can't read dataset {path}: {exc}"
        ) from exc
    if not data.cases:
        raise pytest.Collector.CollectError(f"dataset {path} has no cases")
    parametrize = pytest.mark.parametrize(
        "aeg_case",
        [
            pytest.param(EvalCase(case, data.name, repeats, needed, judge), id=case.id)
            for case in data.cases
        ],
        indirect=True,
    )

    def decorate(test: F) -> F:
        _use_as_plugin(sys.modules[test.__module__])
        return parametrize(test)

    return decorate


@dataclass(frozen=True, repr=False)
class EvalCase:
    """One dataset case, ready to run: a test's ``aeg_case`` argument."""

    case: Case
    dataset: str
    repeats: int = 1
    min_passes: int = 1
    judge: str | BaseProvider | None = None
    # The shell command that runs this test alone.
    command: str = ""

    def __repr__(self) -> str:  # pytest prints it above a failure
        return f"<EvalCase {self.case.id}, input {self.case.input!r}>"

    def check(self, agent: Any) -> CaseResult:
        """Run the case and fail the test unless enough attempts pass.

        ``agent`` is anything ``aeg eval run --agent`` accepts: a sync or async
        callable, or a context manager that provides one. This is a plain call
        in an ``async def`` test too: the agent then runs on an event loop of
        its own, so give it connections it opens itself (a context manager),
        not ones opened on the test's loop. Returns the result, for further
        assertions.
        """
        __tracebackhide__ = True  # show the test's line, not this one
        if not self.judge:
            self._warn_unjudged()
        result = _run_sync(self._run(agent))
        if result.passes < self.min_passes:
            raise AssertionError(self._explain(result))
        return result

    async def _run(self, agent: Any) -> CaseResult:
        judge = get_provider(self.judge) if isinstance(self.judge, str) else self.judge
        runner = EvalRunner(
            default_scorers(judge),
            concurrency=get_settings().concurrency,
            repeats=self.repeats,
        )
        data = Dataset(name=self.dataset, cases=[self.case])
        report = await run_with_agent(agent, lambda ready: runner.run(data, ready))
        (result,) = report.cases
        return result

    def _warn_unjudged(self) -> None:
        offline = {scorer.name for scorer in default_scorers()}
        skipped = [
            scorer.name
            for scorer in default_scorers(FakeProvider())
            if scorer.name not in offline and scorer.applies(self.case)
        ]
        if skipped:
            warnings.warn(
                f"not checked, because eval_cases() has no judge: {', '.join(skipped)}",
                stacklevel=3,
            )

    def _explain(self, result: CaseResult) -> str:
        n = result.n_attempts
        failed: dict[str, list[Score]] = {}
        for attempt in result.all_attempts:
            for score in attempt.scores:
                if not score.passed:
                    failed.setdefault(score.name, []).append(score)
        # pytest's one-line summary shows the start of the first line.
        lines = [f"{', '.join(failed)} failed"]
        if n > 1:
            lines[0] += f": {result.passes} of {n} attempts passed"
            lines[0] += f", {self.min_passes} needed"
        for name, scores in failed.items():
            count = f" ({len(scores)} of {n} attempts)" if n > 1 else ""
            lines.append(f"  {name}{count}: {scores[0].detail}")
        if n > 1:
            lines.append("First failing attempt:")
        if result.run.output is not None:
            lines.append(f"  output: {_short(result.run.output, 200)}")
        lines.append(f"  tools: {_tool_path(result.run)}")
        if store := _trace_store():
            flush_tracing()
            lines.append(
                f"  trace: aeg traces show {result.run.trace_id} "
                f"--store {shlex.quote(str(store))}"
            )
        if self.command:
            lines.append(f"Run it alone: {self.command}")
        return "\n".join(lines)


def _run_sync(coroutine: Coroutine[Any, Any, T]) -> T:
    """``asyncio.run``, on a thread when this one is already running a loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    context = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(context.run, asyncio.run, coroutine).result()


def _tool_path(run: AgentRun) -> str:
    """``list_disks > get_disk x2 > delete_disk (error)``."""
    names = [f"{c.name} (error)" if c.error else c.name for c in run.tool_calls]
    steps = []
    for name, group in itertools.groupby(names):
        count = len(list(group))
        steps.append(f"{name} x{count}" if count > 1 else name)
    return _short(" > ".join(steps) or "none called", 300)


def _trace_store() -> Path | None:
    """Where ``setup_tracing(store=...)`` writes traces, if it was called."""
    for processor in ROUTER.processors:
        for name in ("exporter", "span_exporter"):  # batching or not
            exporter = getattr(processor, name, None)
            if isinstance(exporter, SQLiteSpanExporter):
                return exporter.store.path
    return None


# --- the pytest plugin ---------------------------------------------------------- #


def _use_as_plugin(test_module: Any) -> None:
    """Have pytest load the fixture and hooks below for this test module.

    pytest reads ``pytest_plugins`` right after it imports a test module. A
    ``pytest11`` entry point would do the same in every pytest session of every
    application that installs this package for its tracing, evals or not, and
    would import the package before coverage starts measuring it.
    """
    named = getattr(test_module, "pytest_plugins", [])
    if isinstance(named, str):
        named = [name for name in named.split(",") if name]
    if __name__ not in named:
        test_module.pytest_plugins = [*named, __name__]


@pytest.fixture
def aeg_case(request: pytest.FixtureRequest) -> EvalCase:
    """The dataset case under test (see ``agent_eval_gates.testing``)."""
    # Node ids start at pytest's root directory, not where the user ran it.
    _, _, test = request.node.nodeid.partition("::")
    file = os.path.relpath(request.node.path, request.config.invocation_params.dir)
    return replace(request.param, command=f"pytest {shlex.quote(f'{file}::{test}')}")


def pytest_itemcollected(item: pytest.Item) -> None:
    """Let ``-k`` match a case's tags.

    Not marks: an unregistered mark is an error under ``--strict-markers``, and
    a tag named ``skip`` or ``xfail`` would change what the test does.
    """
    case = getattr(getattr(item, "callspec", None), "params", {}).get("aeg_case")
    if isinstance(case, EvalCase):
        item.extra_keyword_matches.update(case.case.tags)


def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> None:
    """Make an ``async def`` test sync if no async plugin has done so.

    pytest calls the function after this hook, and plugins such as
    pytest-asyncio replace it before this one.
    """
    test = pyfuncitem.obj
    if "aeg_case" in pyfuncitem.funcargs and inspect.iscoroutinefunction(test):

        @functools.wraps(test)
        def run(**arguments: Any) -> None:
            asyncio.run(test(**arguments))

        pyfuncitem.obj = run
