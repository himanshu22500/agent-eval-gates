"""Settings, read from the environment and an optional ``.env`` (prefix ``AEG_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AEG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Model strings are "<provider>:<model>". `claude-code:<model>` runs the
    # signed-in Claude Code CLI headless (`claude -p`): no API key needed.
    # `anthropic:<model>` uses the optional API adapter (needs the `anthropic`
    # package and ANTHROPIC_API_KEY). Fable models are not used by default.
    judge_model: str = "claude-code:claude-opus-5-5"
    fix_model: str = "claude-code:claude-opus-5-5"
    agent_model: str = "claude-code:claude-opus-5-5"

    # The headless CLI: binary (else `claude` on PATH) and per-call timeout.
    claude_bin: str = ""
    claude_timeout_seconds: float = 300.0
    # How many `claude` processes run at once per process.
    claude_max_parallel: int = 3

    # Hard cap on LLM calls per process, so a big dataset can't quietly spend
    # the plan. 0 disables the cap.
    llm_call_budget: int = 1000

    # Tracing. The local store is a SQLite file; JSONL and OTLP are optional.
    trace_store: Path = Path(".aeg/traces.db")
    trace_jsonl: Path | None = None
    otlp_endpoint: str = ""  # e.g. http://localhost:4318/v1/traces
    # Record prompts, tool arguments and outputs on spans. Needed by the fix
    # loop; turn off (or redact upstream) where content is sensitive.
    capture_content: bool = True
    # Built-in redactors applied to captured content before it leaves the
    # process (comma-separated): email, phone, card, secret, ip.
    redact: str = ""
    # Head sampling for traces started outside an eval run (0.0-1.0). Eval
    # runs are always traced; child spans follow their parent's decision.
    sample_ratio: float = 1.0
    # Export pipeline: bounded queue (spans beyond it are dropped and
    # counted, never blocking the app), batch size, and flush interval.
    export_queue_size: int = 50_000
    export_batch_size: int = 2_048
    export_delay_ms: int = 250
    export_max_retries: int = 5

    # Trace viewer (`aeg traces serve`): an API key required on every route
    # except /healthz. Binding a non-loopback host requires one.
    viewer_api_key: str = ""

    # Evals.
    cache_path: Path = Path(".aeg/cache.db")
    concurrency: int = 4


@lru_cache
def get_settings() -> Settings:
    return Settings()
