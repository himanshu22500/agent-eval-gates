"""Headless Claude Code (``claude -p``) as an LLM provider.

The signed-in CLI does the model work, so no API key is needed anywhere. Every call is locked down, because
prompts can carry untrusted text (production traces, agent outputs):

- ``--tools ""`` and ``--strict-mcp-config`` with no config: no tools, no MCP.
- ``disableAllHooks``: the user's hooks never fire from a judge call.
- ``--no-session-persistence``: no transcript is written.
- ``--system-prompt`` replaces Claude Code's agent prompt, and the run happens
  in an empty temporary directory, so no project ``CLAUDE.md`` is loaded.
- ``ANTHROPIC_API_KEY``/``ANTHROPIC_AUTH_TOKEN`` are dropped from the child's
  environment, so a stray key can't override the CLI's own sign-in.

Structured output uses ``--json-schema``; the reply's ``structured_output``
field carries the parsed object.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agent_eval_gates.llm.base import BaseProvider, LLMError, LLMResponse

_DROPPED_VARS = (
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SSE_PORT",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
)

# `claude` processes are heavy; cap how many run at once per process.
_SEMAPHORES: dict[int, asyncio.Semaphore] = {}


def max_parallel() -> int:
    """``AEG_CLAUDE_MAX_PARALLEL`` from the environment or ``.env`` (default 3)."""
    from agent_eval_gates.config import get_settings

    return max(1, get_settings().claude_max_parallel)


def _semaphore() -> asyncio.Semaphore:
    loop_id = id(asyncio.get_running_loop())
    if loop_id not in _SEMAPHORES:
        _SEMAPHORES[loop_id] = asyncio.Semaphore(max_parallel())
    return _SEMAPHORES[loop_id]


def claude_binary() -> str:
    """``AEG_CLAUDE_BIN`` (environment or ``.env``), else ``claude`` on PATH,
    else ``~/.local/bin/claude``."""
    from agent_eval_gates.config import get_settings

    configured = (
        os.environ.get("AEG_CLAUDE_BIN", "").strip()
        or get_settings().claude_bin.strip()
    )
    if configured:
        return configured
    return shutil.which("claude") or str(Path.home() / ".local" / "bin" / "claude")


def inline_refs(schema: dict) -> dict:
    """A JSON schema with local ``$defs`` references expanded in place."""
    defs = schema.get("$defs", {})

    def expand(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                return expand(defs[ref.split("/")[-1]])
            return {k: expand(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [expand(v) for v in node]
        return node

    return expand(schema)


def build_args(
    binary: str, *, model: str, system_prompt: str, json_schema: dict | None
) -> list[str]:
    args = [
        binary,
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--strict-mcp-config",
        "--settings",
        json.dumps({"disableAllHooks": True}),
        "--no-session-persistence",
        "--system-prompt",
        system_prompt or "You are a careful assistant.",
    ]
    if json_schema is not None:
        args += ["--json-schema", json.dumps(inline_refs(json_schema))]
    return args


def child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _DROPPED_VARS}


def parse_output(stdout: bytes, *, want_structured: bool) -> LLMResponse:
    """Read the CLI's ``result`` event into an ``LLMResponse``."""
    data: dict[str, Any] | None = None
    for line in reversed(stdout.decode(errors="replace").strip().splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            data = event
            if event.get("type") == "result":
                break
    if data is None:
        raise LLMError("claude returned no JSON result")
    message = str(data.get("result") or "").strip()
    if data.get("is_error") or data.get("subtype") not in (None, "success"):
        status = data.get("api_error_status")
        detail = message.splitlines()[0][:200] if message else "unknown error"
        raise LLMError(f"claude error{f' {status}' if status else ''}: {detail}")
    structured = data.get("structured_output")
    if want_structured and structured is None:
        # Some CLI versions put the JSON in `result` instead.
        try:
            structured = json.loads(message)
        except (json.JSONDecodeError, TypeError):
            raise LLMError("claude returned no structured output") from None
    usage = data.get("usage") or {}

    def _int(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    input_tokens = _int(usage.get("input_tokens"))
    if input_tokens is not None:
        input_tokens += (_int(usage.get("cache_read_input_tokens")) or 0) + (
            _int(usage.get("cache_creation_input_tokens")) or 0
        )
    model_usage = data.get("modelUsage") or {}
    raw_cost: Any = data.get("total_cost_usd")  # None -> TypeError below
    try:
        cost = float(raw_cost)
    except (TypeError, ValueError):
        cost = None
    return LLMResponse(
        text=message,
        structured=structured,
        model=next(iter(model_usage), ""),
        input_tokens=input_tokens,
        output_tokens=_int(usage.get("output_tokens")),
        cost_usd=cost,
        raw={k: data.get(k) for k in ("duration_ms", "num_turns", "session_id")},
    )


class ClaudeCodeProvider(BaseProvider):
    provider_name = "anthropic"  # gen_ai.provider.name: who serves the model

    def __init__(
        self, model: str, *, binary: str | None = None, timeout: float | None = None
    ) -> None:
        super().__init__(model)
        self.binary = binary
        if timeout is None:
            from agent_eval_gates.config import get_settings

            timeout = get_settings().claude_timeout_seconds
        self.timeout = timeout

    @property
    def model_string(self) -> str:
        return f"claude-code:{self.model}"

    async def _complete(
        self, prompt: str, *, system: str, json_schema: dict | None
    ) -> LLMResponse:
        args = build_args(
            self.binary or claude_binary(),
            model=self.model,
            system_prompt=system,
            json_schema=json_schema,
        )
        async with _semaphore():
            with (
                tempfile.TemporaryDirectory(prefix="aeg-claude-") as workdir,
                tempfile.TemporaryFile() as stdin,
            ):
                # The prompt goes in as a file, all there when the CLI starts.
                stdin.write(prompt.encode())
                stdin.flush()
                stdin.seek(0)
                try:
                    proc = await asyncio.create_subprocess_exec(
                        *args,
                        stdin=stdin,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        cwd=workdir,
                        env=child_env(),
                    )
                except FileNotFoundError as exc:
                    raise LLMError(f"claude CLI not found at {args[0]}") from exc
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(), self.timeout
                    )
                except TimeoutError as exc:
                    proc.kill()
                    await proc.wait()
                    raise LLMError(
                        f"claude timed out after {self.timeout:.0f}s"
                    ) from exc
        if not stdout.strip():
            tail = stderr.decode(errors="replace").strip().splitlines()
            raise LLMError(
                f"claude exited {proc.returncode}: {(tail or ['no output'])[-1][:200]}"
            )
        return parse_output(stdout, want_structured=json_schema is not None)
