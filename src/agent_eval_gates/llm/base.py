"""The provider interface every LLM call goes through.

A provider turns ``(system, prompt, json_schema)`` into an ``LLMResponse``.
``BaseProvider.complete`` wraps each call in a ``chat`` span (gen_ai semantic
conventions), records token usage, and charges a process-wide call budget so
a large dataset can't quietly spend the plan.

Model strings are ``"<provider>:<model>"``:

- ``claude-code:<model>``: the signed-in Claude Code CLI, headless (default).
- ``anthropic:<model>``: the optional Anthropic API adapter.

Fable models are refused: they use the plan's limits fastest.
"""

from __future__ import annotations

import abc
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from agent_eval_gates.tracing import conventions as C
from agent_eval_gates.tracing.sdk import llm_span


class LLMError(RuntimeError):
    """The model call failed or returned no usable output."""


class BudgetExceeded(LLMError):
    """The process-wide LLM call budget is spent."""


@dataclass
class LLMResponse:
    text: str
    structured: Any = None
    model: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class CallBudget:
    """A thread-safe counter of real model calls with an optional cap."""

    def __init__(self, limit: int = 0) -> None:
        self.limit = limit
        self.calls = 0
        self._lock = threading.Lock()

    def spend(self) -> None:
        with self._lock:
            if self.limit and self.calls >= self.limit:
                raise BudgetExceeded(
                    f"LLM call budget of {self.limit} reached "
                    "(raise AEG_LLM_CALL_BUDGET, or 0 to disable)"
                )
            self.calls += 1

    def reset(self, limit: int | None = None) -> None:
        with self._lock:
            self.calls = 0
            if limit is not None:
                self.limit = limit


def _default_budget() -> CallBudget:
    from agent_eval_gates.config import get_settings

    return CallBudget(get_settings().llm_call_budget)


BUDGET: CallBudget | None = None


def budget() -> CallBudget:
    global BUDGET
    if BUDGET is None:
        BUDGET = _default_budget()
    return BUDGET


class BaseProvider(abc.ABC):
    """Subclasses implement ``_complete``; callers use ``complete``."""

    provider_name: str = "unknown"  # gen_ai.provider.name
    counts_against_budget: bool = True

    def __init__(self, model: str) -> None:
        self.model = model

    @property
    def model_string(self) -> str:
        return f"{self.provider_name}:{self.model}"

    @abc.abstractmethod
    async def _complete(
        self, prompt: str, *, system: str, json_schema: dict | None
    ) -> LLMResponse: ...

    async def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        json_schema: dict | None = None,
        purpose: str = "",
    ) -> LLMResponse:
        """One model call, traced as a ``chat`` span.

        ``purpose`` (e.g. ``judge``, ``agent``, ``fix``) is recorded as
        ``aeg.llm.purpose`` so judge calls can be told apart from agent calls.
        """
        if self.counts_against_budget:
            budget().spend()
        with llm_span(
            model=self.model,
            provider=self.provider_name,
            system=system,
            prompt=prompt,
            purpose=purpose,
        ) as span:
            started = time.perf_counter()
            response = await self._complete(
                prompt, system=system, json_schema=json_schema
            )
            response.latency_ms = (time.perf_counter() - started) * 1000
            if not response.model:
                response.model = self.model
            span.set_attribute(C.RESPONSE_MODEL, response.model)
            if response.input_tokens is not None:
                span.set_attribute(C.USAGE_INPUT_TOKENS, response.input_tokens)
            if response.output_tokens is not None:
                span.set_attribute(C.USAGE_OUTPUT_TOKENS, response.output_tokens)
            if response.cost_usd is not None:
                span.set_attribute(C.AEG_COST_USD, response.cost_usd)
            output = (
                json.dumps(response.structured)
                if response.structured is not None
                else response.text
            )
            span.set_output_messages(output)
            return response


async def complete(
    provider: BaseProvider, prompt: str, *, system: str = "", **kwargs: Any
) -> LLMResponse:
    return await provider.complete(prompt, system=system, **kwargs)


LLMProvider = BaseProvider


def model_string(model: str | BaseProvider | None) -> str:
    """What an agent's model is called; ``None`` is the configured one.

    An agent puts this in its ``version``, so that ``--cache`` does not answer
    for one model with the runs of another.
    """
    if isinstance(model, BaseProvider):
        return model.model_string
    if model:
        return model
    from agent_eval_gates.config import get_settings

    return get_settings().agent_model


def get_provider(model: str) -> BaseProvider:
    """Build a provider from a ``"<provider>:<model>"`` string."""
    prefix, _, name = model.partition(":")
    if not name:
        raise ValueError(
            f"model {model!r} needs a provider prefix, e.g. claude-code:{model}"
        )
    if "fable" in name.lower():
        raise ValueError("Fable models are not used by agent-eval-gates")
    if prefix == "claude-code":
        from agent_eval_gates.llm.claude_code import ClaudeCodeProvider

        return ClaudeCodeProvider(name)
    if prefix == "anthropic":
        from agent_eval_gates.llm.anthropic_api import AnthropicProvider

        return AnthropicProvider(name)
    raise ValueError(f"unknown provider {prefix!r} in {model!r}")
