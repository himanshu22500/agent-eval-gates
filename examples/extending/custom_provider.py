"""A custom LLM provider: a model served behind an in-house HTTP gateway.

Subclass ``BaseProvider`` and implement ``_complete``. Callers use
``complete()``, which the base class wraps for you: it charges the
process-wide call budget (``AEG_LLM_CALL_BUDGET``), opens a ``chat {model}``
span with the prompt, system instructions, reply, token usage and
``aeg.llm.purpose``, and measures latency.

The gateway contract assumed here (adapt ``_complete`` to yours):

    POST {base_url}/v1/complete
    {"model": ..., "system": ..., "prompt": ..., "json_schema": ... | null}
    -> {"text": ..., "structured": ... | null,
        "usage": {"input_tokens": ..., "output_tokens": ...}}

``get_provider`` (and so ``AEG_JUDGE_MODEL`` and the CLI) knows only the
``claude-code:`` and ``anthropic:`` prefixes; pass a custom provider in code:
``LLMJudge(provider)``, ``default_scorers(judge=provider)``,
``PairwiseJudge(provider)``, ``infer_expectations(..., provider=provider)``.

    uv run python examples/extending/custom_provider.py
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from agent_eval_gates.llm.base import BaseProvider, LLMError, LLMResponse


class GatewayProvider(BaseProvider):
    # Recorded as gen_ai.provider.name, and the prefix of model_string, which
    # is part of the judge's cache key: two providers never share verdicts.
    provider_name = "gateway"

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key: str = "",
        timeout_s: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(model)
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(
            base_url=base_url, headers=headers, timeout=timeout_s
        )

    async def _complete(
        self, prompt: str, *, system: str, json_schema: dict | None
    ) -> LLMResponse:
        try:
            response = await self._client.post(
                "/v1/complete",
                json={
                    "model": self.model,
                    "system": system,
                    "prompt": prompt,
                    "json_schema": json_schema,
                },
            )
            response.raise_for_status()
            data: dict[str, Any] = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            # LLMError is what callers handle: the judge turns it into a
            # failed score, the fix loop into exit code 1.
            raise LLMError(f"gateway call failed: {exc}") from exc
        if json_schema is not None and data.get("structured") is None:
            raise LLMError("gateway returned no structured output")
        usage = data.get("usage") or {}
        return LLMResponse(
            text=str(data.get("text") or ""),
            structured=data.get("structured"),
            model=str(data.get("model") or ""),  # empty: the base uses self.model
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )

    async def aclose(self) -> None:
        await self._client.aclose()


if __name__ == "__main__":
    import json

    from agent_eval_gates.evals.models import AgentRun, Case, Expected
    from agent_eval_gates.evals.scorers import LLMJudge

    def gateway(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        verdict = {"reasoning": "States the status.", "score": 5}
        return httpx.Response(
            200,
            json={
                "text": json.dumps(verdict),
                "structured": verdict if body["json_schema"] else None,
                "usage": {"input_tokens": 120, "output_tokens": 12},
            },
        )

    provider = GatewayProvider(
        "grader-large",
        base_url="https://gateway.invalid",
        client=httpx.AsyncClient(
            base_url="https://gateway.invalid", transport=httpx.MockTransport(gateway)
        ),
    )
    case = Case(
        id="a1", input="Where is A1?", expected=Expected(rubric="States the status.")
    )
    run = AgentRun(case_id="a1", output="A1 shipped on Monday.")
    print(asyncio.run(LLMJudge(provider).score(case, run)))
