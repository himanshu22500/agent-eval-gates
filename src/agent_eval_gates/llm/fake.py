"""A scripted provider for tests and offline runs: no process, no network."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from agent_eval_gates.llm.base import BaseProvider, LLMError, LLMResponse

Responder = Callable[[str, str, "dict | None"], Any]


class FakeProvider(BaseProvider):
    """Answers from a list of canned replies or a responder function.

    A reply that is a ``dict`` or ``list`` becomes ``structured`` output (and
    its JSON the text); a ``str`` is text; an ``Exception`` is raised. Every
    call is recorded in ``calls`` as ``(system, prompt, json_schema)``.
    """

    provider_name = "fake"
    counts_against_budget = False

    def __init__(
        self,
        replies: list[Any] | Responder | None = None,
        *,
        model: str = "fake-model",
        input_tokens: int | None = 10,
        output_tokens: int | None = 5,
    ) -> None:
        super().__init__(model)
        self._replies = replies if replies is not None else []
        self.calls: list[tuple[str, str, dict | None]] = []
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    async def _complete(
        self, prompt: str, *, system: str, json_schema: dict | None
    ) -> LLMResponse:
        self.calls.append((system, prompt, json_schema))
        if callable(self._replies):
            reply = self._replies(system, prompt, json_schema)
            if inspect.isawaitable(reply):
                reply = await reply
        else:
            if not self._replies:
                raise LLMError("FakeProvider ran out of replies")
            reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, LLMResponse):
            return reply
        if isinstance(reply, (dict, list)):
            import json

            return LLMResponse(
                text=json.dumps(reply),
                structured=reply,
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
            )
        return LLMResponse(
            text=str(reply),
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
        )
