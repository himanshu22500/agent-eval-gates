# Working agreement for agents & collaborators

This file is the contract every contributor follows, human or AI. Claude Code
reads it automatically. Read it before starting work.

## The collaboration model

```
issue ─▶ branch + code + offline tests ─▶ PR ─▶ CI (ruff, mypy, pytest, scenario, Docker) 🟢
      ─▶ maintainer live-verifies anything that touches a real model ─▶ merge
```

The initial build (October–December 2026) was committed straight to `main`; from
here on, work goes through issues and PRs.

There are two environments, and the split is baked into the test suite:

| | CI / a cloud agent | The maintainer's machine |
|---|---|---|
| Write code + offline tests | ✅ | ✅ |
| `uv run pytest` (all mocked) and `uv run aeg scenario run` (scripted model) | ✅ | ✅ |
| Live runs through `claude -p` (`aeg scenario run --live`, judge agreement) | ❌ no sign-in | ✅ |
| Record measured numbers in the README | ❌ | ✅ |

## Definition of Done (every change)

1. **One feature per PR.** Branch `feat/<issue#>-slug` (or `fix/`, `chore/`, `docs/`).
2. **Offline tests for new logic**, and `uv run pytest` is green. Tests never
   need network, secrets, or a live LLM: use `FakeProvider` for model calls,
   `httpx.MockTransport` for HTTP, `tmp_path` SQLite for stores, and the
   `spans` / `trace_db` fixtures in `tests/conftest.py` for tracing.
3. **Numbers are measured, never written by hand.** Every number in the
   README is generated from a result file in `benchmarks/results/` that
   records the command, parameters, version and hardware
   (`benchmarks/render_readme.py`). Nothing unmeasured is stated as a result.
4. **LLM calls go through `agent_eval_gates.llm`** (provider interface). The
   default is headless Claude Code (`claude-code:claude-opus-5-5`). Nothing may
   require an API key. Fable models are refused by `get_provider`.
5. **Durable decisions go into the repo**: `ROADMAP.md` for direction,
   `docs/decisions.md` for the log. The next agent starts with only the repo.
6. **No secrets, personal data or employer code.** `.env` is git-ignored; use
   public or synthetic data only.
7. End commit messages with the co-author trailer, e.g.
   `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Project map

- `src/agent_eval_gates/tracing/` — the tracing contract (`conventions.py`),
  decorators and context managers (`sdk.py`), SQLite/JSONL store (`store.py`),
  trace reading (`tree.py`), MCP client/server instrumentation (`mcp.py`), the
  viewers (`viewer.py`, `web.py`).
- `src/agent_eval_gates/llm/` — provider interface; `claude -p`, fake, optional API.
- `src/agent_eval_gates/evals/` — datasets and results (`models.py`), scorers,
  the runner, reports, pairwise A/B.
- `src/agent_eval_gates/testing.py` — dataset cases as pytest tests.
- `src/agent_eval_gates/gate/` — baseline comparison and the PR-comment report.
- `src/agent_eval_gates/fixloop/` — failing trace → regression case → fix proposal.
- `src/agent_eval_gates/reference/` — the reference support agent, its MCP
  server, the scripted model, and the regression scenario (`aeg scenario`).
- `src/agent_eval_gates/reference/disks/` — the disk clean-up agent, the cloud
  simulator it runs on, its dataset and its planted bugs.
- `benchmarks/` — the scripts behind every number in the README; results in
  `benchmarks/results/`.
- `docs/` — architecture, tracing contract, operations, benchmarks, extending.
- `examples/` — a GitHub Action and gate config to copy into another repo.
