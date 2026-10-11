"""Optional adapter for the Anthropic API (``anthropic:<model>``).

Not installed by default and never required: the default provider is the
headless Claude Code CLI. Install with ``uv pip install anthropic`` and set
``ANTHROPIC_API_KEY`` (or sign in with ``ant auth login``) to use it.
"""

from __future__ import annotations

import json
from typing import Any

from agent_eval_gates.llm.base import BaseProvider, LLMError, LLMResponse


class AnthropicProvider(BaseProvider):
    provider_name = "anthropic"

    def __init__(self, model: str, *, client: Any = None, max_tokens: int = 16000):
        super().__init__(model)
        self.max_tokens = max_tokens
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on env
                raise LLMError(
                    "the anthropic package is not installed; "
                    "use claude-code:<model> or `uv pip install anthropic`"
                ) from exc
            self._client = anthropic.AsyncAnthropic()
        return self._client

    async def _complete(
        self, prompt: str, *, system: str, json_schema: dict | None
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        if json_schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": json_schema}
            }
        message = await self._get_client().messages.create(**kwargs)
        if getattr(message, "stop_reason", None) == "refusal":
            raise LLMError("the model declined the request (stop_reason=refusal)")
        text = "".join(
            block.text for block in message.content if block.type == "text"
        ).strip()
        structured = None
        if json_schema is not None:
            try:
                structured = json.loads(text)
            except json.JSONDecodeError as exc:
                raise LLMError("structured output was not valid JSON") from exc
        usage = getattr(message, "usage", None)
        return LLMResponse(
            text=text,
            structured=structured,
            model=getattr(message, "model", self.model),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
        )
