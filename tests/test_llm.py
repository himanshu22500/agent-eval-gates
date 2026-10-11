"""Providers: the locked-down `claude -p` call (a fake CLI script), budgets, fakes."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

from agent_eval_gates.llm import BudgetExceeded, FakeProvider, LLMError, get_provider
from agent_eval_gates.llm import base as llm_base
from agent_eval_gates.llm.anthropic_api import AnthropicProvider
from agent_eval_gates.llm.claude_code import ClaudeCodeProvider, parse_output
from agent_eval_gates.tracing import conventions as C

FAKE_CLAUDE = """\
import json, os, sys
record = {"argv": sys.argv[1:], "stdin": sys.stdin.read(), "cwd_files": os.listdir("."),
          "keys": [os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")]}
json.dump(record, open(os.environ["FAKE_CLAUDE_LOG"], "w"))
mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
if mode == "error":
    print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                      "api_error_status": 529, "result": "Overloaded"}))
    sys.exit(1)
if mode == "crash":
    print("not signed in", file=sys.stderr); sys.exit(2)
print(json.dumps({"type": "result", "subtype": "success", "is_error": False,
                  "result": "hello", "structured_output": json.loads(os.environ.get("FAKE_JSON", "null")),
                  "usage": {"input_tokens": 3, "cache_read_input_tokens": 7, "output_tokens": 4},
                  "modelUsage": {"claude-opus-5-5": {}}, "total_cost_usd": 0.01}))
"""


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    script = tmp_path / "claude"
    script.write_text(f"#!{sys.executable}\n{FAKE_CLAUDE}")
    script.chmod(0o755)
    log = tmp_path / "call.json"
    monkeypatch.setenv("AEG_CLAUDE_BIN", str(script))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    return lambda: json.loads(log.read_text())


def test_claude_code_call_is_locked_down(fake_claude, spans):
    provider = get_provider("claude-code:claude-opus-5-5")
    reply = asyncio.run(provider.complete("the prompt", system="be a judge"))
    assert reply.text == "hello"
    assert reply.input_tokens == 10 and reply.output_tokens == 4
    assert reply.model == "claude-opus-5-5"
    call = fake_claude()
    argv = call["argv"]
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    assert json.loads(argv[argv.index("--settings") + 1]) == {"disableAllHooks": True}
    assert argv[argv.index("--system-prompt") + 1] == "be a judge"
    assert call["stdin"] == "the prompt"
    assert call["cwd_files"] == []  # an empty directory: no CLAUDE.md
    assert call["keys"] == [None, None]  # API keys are not passed on
    (span,) = spans.get_finished_spans()
    assert span.name == "chat claude-opus-5-5"
    assert span.attributes[C.PROVIDER] == "anthropic"
    assert span.attributes[C.USAGE_OUTPUT_TOKENS] == 4


def test_claude_code_structured_output(fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_JSON", json.dumps({"score": 5}))
    schema = {"type": "object", "properties": {"score": {"type": "integer"}}}
    reply = asyncio.run(
        ClaudeCodeProvider("claude-opus-5-5").complete("x", json_schema=schema)
    )
    assert reply.structured == {"score": 5}
    argv = fake_claude()["argv"]
    assert json.loads(argv[argv.index("--json-schema") + 1]) == schema


@pytest.mark.parametrize("mode,message", [("error", "529"), ("crash", "not signed in")])
def test_claude_code_errors(fake_claude, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    with pytest.raises(LLMError, match=message):
        asyncio.run(ClaudeCodeProvider("claude-opus-5-5").complete("x"))


def test_missing_cli_is_a_clear_error():
    # conftest points AEG_CLAUDE_BIN at a file that doesn't exist.
    with pytest.raises(LLMError, match="not found"):
        asyncio.run(ClaudeCodeProvider("claude-opus-5-5").complete("x"))


def test_parse_output_reads_structured_from_result_text():
    out = json.dumps({"type": "result", "subtype": "success", "result": '{"a": 1}'})
    assert parse_output(out.encode(), want_structured=True).structured == {"a": 1}


def test_budget_caps_real_calls(fake_claude, monkeypatch):
    monkeypatch.setenv("AEG_LLM_CALL_BUDGET", "2")
    provider = ClaudeCodeProvider("claude-opus-5-5")
    asyncio.run(provider.complete("1"))
    asyncio.run(provider.complete("2"))
    with pytest.raises(BudgetExceeded):
        asyncio.run(provider.complete("3"))
    assert llm_base.budget().calls == 2


def test_fake_provider_scripts_and_records():
    provider = FakeProvider([{"verdict": "pass"}, "text", ValueError("x")])
    assert asyncio.run(provider.complete("a")).structured == {"verdict": "pass"}
    assert asyncio.run(provider.complete("b")).text == "text"
    with pytest.raises(ValueError):
        asyncio.run(provider.complete("c"))
    assert [c[1] for c in provider.calls] == ["a", "b", "c"]


def test_get_provider_rules():
    assert isinstance(get_provider("anthropic:claude-opus-5-5"), AnthropicProvider)
    with pytest.raises(ValueError, match="Fable"):
        get_provider("claude-code:claude-fable-5-2")
    with pytest.raises(ValueError, match="prefix"):
        get_provider("claude-opus-5-5")
    with pytest.raises(ValueError, match="unknown provider"):
        get_provider("openai:gpt")


def test_anthropic_adapter_uses_structured_output_format():
    class Block:
        type = "text"
        text = '{"score": 4}'

    class Usage:
        input_tokens, output_tokens = 12, 3

    class Message:
        content = [Block()]
        usage = Usage()
        model = "claude-opus-5-5"
        stop_reason = "end_turn"

    seen = {}

    class Messages:
        async def create(self, **kwargs):
            seen.update(kwargs)
            return Message()

    class Client:
        messages = Messages()

    provider = AnthropicProvider("claude-opus-5-5", client=Client())
    schema = {"type": "object"}
    reply = asyncio.run(provider.complete("q", system="s", json_schema=schema))
    assert reply.structured == {"score": 4} and reply.input_tokens == 12
    assert seen["output_config"] == {
        "format": {"type": "json_schema", "schema": schema}
    }
    assert seen["system"] == "s" and seen["model"] == "claude-opus-5-5"
