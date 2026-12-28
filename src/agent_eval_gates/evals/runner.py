"""The eval runner: drive an agent over a dataset, read each trace, score it.

Each case runs under its own root span (``eval case {id}``), so everything the
agent does (LLM calls, tool calls, MCP calls into other processes) lands in
one trace. The in-process ``SpanCollector`` hands that trace back as soon as
the agent returns, and tool calls, LLM calls and tokens are read from it:
agents return only their output.

Scoring happens inside the same root span, so judge calls appear in the
case's trace next to what they judged, and each score is recorded on the root
span as a ``gen_ai.evaluation.result`` event.

With ``repeats`` above 1 every case runs that many times, each attempt in
its own trace (tagged ``aeg.eval.attempt``), and the report records every
attempt with its pass count and spread (see ``CaseResult``).

Throughput: a fixed pool of ``concurrency`` workers pulls attempts from one
iterator (no task per attempt), sync agents run on a thread pool sized to the
concurrency, and per-attempt work is O(1) apart from the agent and its spans.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import hashlib
import importlib
import importlib.util
import inspect
import json
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from opentelemetry.context import Context
from opentelemetry.trace import (
    Span,
    SpanKind,
    Status,
    StatusCode,
    Tracer,
    format_trace_id,
)
from pydantic import BaseModel

from agent_eval_gates.evals.cache import KVCache, cache_key
from agent_eval_gates.evals.models import (
    AgentRun,
    Attempt,
    Case,
    CaseResult,
    Dataset,
    RunReport,
    Score,
    compute_metrics,
)
from agent_eval_gates.evals.scorers import Scorer
from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.collector import SpanCollector, collector
from agent_eval_gates.tracing.sdk import CONFIG, SpanHandle, get_tracer, to_attribute
from agent_eval_gates.tracing.tree import (
    environment_of,
    llm_spans,
    retrievals,
    tool_calls,
)

T = TypeVar("T")

# A new name whenever a cached run records more than before: a run cached without
# its searches or its environment would fail the checks that read them.
RUN_NAMESPACE = "run-2"
JUDGE_PURPOSE = "judge"


def new_run_id() -> str:
    """Sortable and unique: ``20261206-142233-1a2b3c``."""
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def agent_version_of(obj: Any) -> str:
    """The object's ``version`` attribute as a string, or ``""``."""
    version = getattr(obj, "version", None)
    if isinstance(version, bool) or not isinstance(version, (str, int, float)):
        return ""
    return str(version)


def _jsonable(value: Any) -> Any:
    """The agent's output in a form the JSON report can hold."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return json.loads(json.dumps(value, default=str))


def _json_text(value: Any) -> str:
    return to_attribute(json.dumps(value, default=str, ensure_ascii=False))


def _is_async_callable(obj: Any) -> bool:
    """An ``async def`` function, or an instance whose ``__call__`` is one."""
    # Python looks __call__ up on the type, so that's where to check.
    return inspect.iscoroutinefunction(obj) or (
        callable(obj) and inspect.iscoroutinefunction(type(obj).__call__)
    )


@dataclass(frozen=True)
class _RunContext:
    """Everything one ``run`` shares across its cases (read-only)."""

    run_id: str
    dataset: str
    agent: Callable[[Any], Any]
    agent_name: str
    agent_version: str
    is_async: bool
    executor: ThreadPoolExecutor | None
    tracer: Tracer
    collector: SpanCollector
    use_cache: bool
    repeats: int


class EvalRunner:
    """Runs a dataset against an agent and scores every case.

    ``agent(case.input)`` may be sync or async; a sync agent runs on a thread
    with the caller's context, so its spans join the case's trace. An agent
    error or timeout becomes the run's ``error`` (``"{Type}: {message}"``)
    and never stops the run. A timed-out sync agent's thread can't be killed;
    it finishes in the background and its spans are ignored.

    With a ``cache`` and a non-empty ``agent_version``, a run is reused for
    the same ``(agent_name, agent_version, input)``: bumping the version is
    how a changed agent invalidates it. Runs that errored aren't cached, so a
    flaky timeout is retried next time. Cached runs are still scored.

    ``repeats`` runs every case that many times. Attempts go round the
    dataset (every case once, then every case again), so one case's attempts
    are spread over the run instead of bunched together. With a cache, each
    attempt has its own key (the first keeps the single-run key), so a cached
    attempt is never reused as another attempt of the same run.
    """

    def __init__(
        self,
        scorers: Sequence[Scorer],
        *,
        concurrency: int = 4,
        cache: KVCache | None = None,
        timeout_s: float | None = None,
        repeats: int = 1,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if repeats < 1:
            raise ValueError("repeats must be at least 1")
        self.scorers = list(scorers)
        self.concurrency = concurrency
        self.cache = cache
        self.timeout_s = timeout_s
        self.repeats = repeats

    async def run(
        self,
        dataset: Dataset,
        agent: Callable[[Any], Any],
        *,
        agent_name: str = "agent",
        agent_version: str = "",
        run_id: str | None = None,
    ) -> RunReport:
        agent_version = agent_version or agent_version_of(agent)
        run_id = run_id or new_run_id()
        started_at = datetime.now(UTC)
        started = time.perf_counter()
        cases = dataset.cases
        repeats = self.repeats
        workers = min(self.concurrency, len(cases) * repeats)
        is_async = _is_async_callable(agent)
        # The collector attaches itself to the SDK provider (creating one if
        # the app hasn't), so it must exist before the first span starts.
        span_collector = collector()
        executor = (
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aeg-agent")
            if workers and not is_async
            else None
        )
        context = _RunContext(
            run_id=run_id,
            dataset=dataset.name,
            agent=agent,
            agent_name=agent_name,
            agent_version=agent_version,
            is_async=is_async,
            executor=executor,
            tracer=get_tracer(),
            collector=span_collector,
            use_cache=self.cache is not None and bool(agent_version),
            repeats=repeats,
        )
        slots: list[list[Attempt | None]] = [[None] * repeats for _ in cases]
        # Round the dataset once per attempt, so a case's repeats are spread
        # over the run rather than all in flight at once.
        pending = (
            (index, attempt, case)
            for attempt in range(repeats)
            for index, case in enumerate(cases)
        )

        async def worker() -> None:
            # One shared iterator: each worker takes the next attempt when free.
            for index, attempt, case in pending:
                slots[index][attempt] = await self._run_case(case, context, attempt)

        tasks = [asyncio.create_task(worker()) for _ in range(workers)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        finally:
            if executor is not None:
                # Don't wait for timed-out threads; they can't be stopped.
                executor.shutdown(wait=False, cancel_futures=True)

        done = []
        for case, attempts in zip(cases, slots, strict=True):
            finished = [a for a in attempts if a is not None]
            if finished:
                done.append(CaseResult.from_attempts(case.id, finished))
        return RunReport(
            run_id=run_id,
            dataset=dataset.name,
            agent=agent_name,
            agent_version=agent_version,
            started_at=started_at,
            duration_s=round(time.perf_counter() - started, 6),
            concurrency=self.concurrency,
            repeats=repeats,
            metrics=compute_metrics(done),
            cases=done,
        )

    # --- one case ------------------------------------------------------------ #

    async def _run_case(
        self, case: Case, ctx: _RunContext, attempt: int = 0
    ) -> Attempt:
        attributes: dict[str, Any] = {
            C.AEG_EVAL_RUN_ID: ctx.run_id,
            C.AEG_EVAL_CASE_ID: case.id,
            C.AEG_EVAL_DATASET: ctx.dataset,
        }
        if ctx.repeats > 1:
            attributes[C.AEG_EVAL_ATTEMPT] = attempt + 1
        if CONFIG.capture_content:
            attributes[C.AEG_INPUT] = _json_text(case.input)
        with ctx.tracer.start_as_current_span(
            f"eval case {case.id}",
            # Always a new trace: the caller may have a span open, and attempts
            # that share a trace id would read each other's tool calls.
            context=Context(),
            kind=SpanKind.INTERNAL,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            # Attempt 0 keeps the single-run key, so a cache written without
            # repeats still serves the first attempt.
            key = (
                cache_key(
                    ctx.agent_name,
                    ctx.agent_version,
                    case.input,
                    *((attempt,) if attempt else ()),
                )
                if ctx.use_cache
                else None
            )
            stored = self.cache.get(RUN_NAMESPACE, key) if key and self.cache else None
            if stored is not None:
                # Keeps the original trace id: that trace shows what the agent did.
                run = AgentRun.model_validate(
                    {**stored, "case_id": case.id, "cached": True}
                )
                span.set_attribute(C.AEG_EVAL_CACHED, True)
            else:
                run = await self._call_agent(case, ctx, span)
                if key and self.cache and run.error is None:
                    self.cache.set(RUN_NAMESPACE, key, run.model_dump(mode="json"))
            if run.output is not None:
                SpanHandle(span).set_output(run.output)

            scores = await self._score(case, run)
            for score in scores:
                span.add_event(
                    C.EVALUATION_RESULT_EVENT,
                    {
                        C.EVALUATION_NAME: score.name,
                        C.EVALUATION_SCORE_VALUE: float(score.value),
                        C.EVALUATION_SCORE_LABEL: "pass" if score.passed else "fail",
                        C.EVALUATION_EXPLANATION: (
                            to_attribute(score.detail[:1000])
                            if CONFIG.capture_content
                            else None
                        ),
                    },
                )
            span.set_attribute(C.AEG_EVAL_PASSED, all(s.passed for s in scores))
            if run.error:
                span.set_status(Status(StatusCode.ERROR, run.error[:500]))
        return Attempt(run=run, scores=scores)

    async def _call_agent(self, case: Case, ctx: _RunContext, span: Span) -> AgentRun:
        trace_id = format_trace_id(span.get_span_context().trace_id)
        ctx.collector.watch(trace_id)
        output: Any = None
        error: str | None = None
        started = time.perf_counter()
        try:
            call = self._invoke(ctx, case.input)
            if self.timeout_s is not None:
                output = await asyncio.wait_for(call, self.timeout_s)
            else:
                output = await call
        except TimeoutError as exc:
            message = str(exc)
            if not message and self.timeout_s is not None:
                message = f"no result within {self.timeout_s:g}s"
            error = f"TimeoutError: {message}"
        except Exception as exc:  # noqa: BLE001 - an agent failure is a result
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - started) * 1000
        spans = ctx.collector.pop(trace_id)
        # Judge calls are scored work, not the agent's: leave them out.
        agent_llm = [
            s
            for s in llm_spans(spans)
            if s.attributes.get(C.AEG_LLM_PURPOSE) != JUDGE_PURPOSE
        ]
        return AgentRun(
            case_id=case.id,
            output=_jsonable(output),
            error=error,
            trace_id=trace_id,
            tool_calls=tool_calls(spans),
            environment=environment_of(spans),
            retrievals=retrievals(spans),
            latency_ms=round(latency_ms, 3),
            llm_calls=len(agent_llm),
            input_tokens=sum(
                int(s.attributes.get(C.USAGE_INPUT_TOKENS) or 0) for s in agent_llm
            ),
            output_tokens=sum(
                int(s.attributes.get(C.USAGE_OUTPUT_TOKENS) or 0) for s in agent_llm
            ),
        )

    @staticmethod
    async def _invoke(ctx: _RunContext, value: Any) -> Any:
        if ctx.is_async:
            return await ctx.agent(value)
        loop = asyncio.get_running_loop()
        # Like asyncio.to_thread: the thread runs in a copy of this context,
        # so the case's root span is the parent of the agent's spans.
        call = functools.partial(contextvars.copy_context().run, ctx.agent, value)
        result = await loop.run_in_executor(ctx.executor, call)
        if inspect.isawaitable(result):  # a sync wrapper around an async agent
            result = await result
        return result

    async def _score(self, case: Case, run: AgentRun) -> list[Score]:
        scores = []
        for scorer in self.scorers:
            if not scorer.applies(case):
                continue
            try:
                scores.append(await scorer.score(case, run))
            except Exception as exc:  # noqa: BLE001 - one bad scorer, one failed score
                scores.append(
                    Score(
                        name=scorer.name,
                        value=0.0,
                        passed=False,
                        detail=f"scorer error: {type(exc).__name__}: {exc}",
                    )
                )
        return scores


# --- loading agents ------------------------------------------------------------ #


def _load_file(path: Path) -> Any:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"agent file not found: {path}")
    digest = hashlib.sha1(str(path).encode(), usedforsecurity=False).hexdigest()[:8]
    name = f"_aeg_agent_{path.stem}_{digest}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"can't import {path}")
    module = importlib.util.module_from_spec(spec)
    # Like running the file as a script: its siblings are importable.
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    sys.modules[name] = module  # dataclasses and pickling look modules up here
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_agent(spec: str) -> Any:
    """The object named by ``"package.module:attr"`` or ``"path/to/file.py:attr"``.

    ``attr`` may be dotted (``module:App.agent``). The object is returned
    as is: a callable agent, or an async context manager whose ``__aenter__``
    returns one (see ``run_with_agent``).
    """
    target, sep, attr = spec.strip().rpartition(":")
    if not sep or not target or not attr:
        raise ValueError(
            f"agent spec {spec!r} must be 'package.module:attr' "
            "or 'path/to/file.py:attr'"
        )
    if target.endswith(".py") or "/" in target or "\\" in target:
        obj: Any = _load_file(Path(target))
    else:
        obj = importlib.import_module(target)
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise ValueError(f"{target!r} has no attribute {attr!r}") from None
    return obj


async def run_with_agent(obj: Any, fn: Callable[[Any], Awaitable[T]]) -> T:
    """Await ``fn(agent)`` with the agent ``obj`` provides.

    An async context manager (say, an agent holding an MCP session) is
    entered first and what ``__aenter__`` returns is the agent (``obj``
    itself if that's ``None``); it is exited after ``fn`` finishes, even on
    error. A sync context manager is handled the same way. Anything else is
    passed through.
    """
    if not inspect.isclass(obj):
        if hasattr(obj, "__aenter__") and hasattr(obj, "__aexit__"):
            async with obj as entered:
                return await fn(obj if entered is None else entered)
        if hasattr(obj, "__enter__") and hasattr(obj, "__exit__"):
            with obj as entered:
                return await fn(obj if entered is None else entered)
    return await fn(obj)
