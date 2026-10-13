# Contributing

The full working agreement is in [`AGENTS.md`](AGENTS.md); decisions are logged
in [`docs/decisions.md`](docs/decisions.md). The short version:

## Local setup

```bash
uv sync                  # Python >= 3.11, installs dev deps (pytest, ruff)
uv run pytest            # the offline suite: no network, no model, no secrets
uv run aeg demo          # the regression scenario with a scripted model
cp .env.example .env     # optional: change models, budgets, exporters
```

Live runs use the Claude Code CLI already signed in on the machine
(`claude -p`); there is no API key to configure:

```bash
uv run aeg demo --live   # the same scenario through claude-opus-5-5
```

## Conventions

- Match the surrounding code's style and comment density; `uv run ruff check .`
  and `uv run ruff format .` before committing.
- Every new behaviour gets an offline test. Model calls use `FakeProvider`.
- Every number in docs comes from a script in `bench/`, with its command and
  hardware. Unmeasured numbers are labelled **target**.
- End commits with a `Co-Authored-By:` trailer when an AI agent wrote the change.
