# Contributing

The full working agreement is in [`AGENTS.md`](AGENTS.md); decisions are logged
in [`docs/decisions.md`](docs/decisions.md). The short version:

## Local setup

```bash
uv sync                  # Python >= 3.11, installs dev deps (pytest, ruff, mypy)
uv run pytest            # the offline suite: no network, no model, no secrets
uv run aeg scenario run  # the regression scenario with the scripted model
cp .env.example .env     # optional: change models, budgets, exporters
```

Live runs use the Claude Code CLI already signed in on the machine
(`claude -p`); there is no API key to configure:

```bash
uv run aeg scenario run --live   # the same scenario through claude-opus-5-5
```

## Conventions

- Match the surrounding code's style and comment density; run
  `uv run ruff check .`, `uv run ruff format .` and `uv run mypy` before
  committing.
- Every new behaviour gets an offline test. Model calls use `FakeProvider`.
- Every number in docs comes from a script in `benchmarks/`, with its command
  and hardware, via a result file in `benchmarks/results/`.
- End commits with a `Co-Authored-By:` trailer when an AI agent wrote the change.
