# agent-eval-gates

Production quality tooling for LLM agents: **trace every step, score every
release, and turn every production failure into a regression test.**

```
trace ─▶ eval ─▶ gate ─▶ ship        failing trace ─▶ regression case ─▶ gate
```

> **Status: MVP under construction.** This README is written first and updated
> as each piece lands. Anything not yet built or measured is marked
> **target**. No number in this file is made up: each one names the script that
> produced it and the hardware it ran on.

## Why agent quality is hard in production

A chat completion is one request and one response. An agent is a loop: it
plans, calls tools, reads results, retrieves documents, calls other services
over MCP, and decides when it is done. That makes quality hard in ways unit
tests don't catch:

- **Non-determinism.** The same input can take a different path through tools
  on two runs. A single green run proves little; you need scores over a
  dataset, compared against a baseline.
- **Multi-step failures.** The final answer can look fine while the path was
  wrong: it skipped the lookup and guessed, called a destructive tool it
  shouldn't have, or called tools in the wrong order. You have to score the
  *trajectory*, not just the text.
- **Silent regressions.** A one-line prompt edit, a model upgrade, or a new
  tool description can quietly break cases that used to pass. Nothing crashes.
  Without a gate in CI, users find it first.
- **Production failures don't become tests.** When a bad trace shows up, the
  fix usually lands without a test that pins it, so the same failure comes back
  two prompt edits later.

## What it does

1. **Tracing contract + SDK.** One OpenTelemetry convention for agent systems,
   built on the `gen_ai.*` semantic conventions where they exist: spans for
   agent run → LLM call → tool call → retrieval → MCP tool call. Trace context
   is propagated *across* MCP calls (client and server of the Python `mcp` SDK
   are both instrumented), so a tool executed in another process shows up
   inside the agent's trace. Decorators and context managers; exporters to OTLP
   and to a local SQLite/JSONL trace store; a CLI tree view and a minimal web
   viewer.
2. **Evals.** Datasets of cases in YAML/JSONL. Scorers: exact / regex,
   JSON-schema validity, tool-call expectations (which tools, in what order,
   which are forbidden), LLM-as-judge with a rubric, and pairwise A/B. A runner
   that drives any agent callable with concurrency and caching, and writes a
   Markdown/JSON report. Tool-call scorers read the agent's **trace**, so the
   same instrumentation serves production observability and evals.
3. **Release gate.** `aeg gate run` compares a run against a stored baseline
   with per-metric thresholds and exits non-zero to block a merge. It writes a
   PR-comment-style Markdown report. An example GitHub Action is included.
4. **Fix loop.** From a failing trace id: pull the trace → build a regression
   case (inputs + expected properties) into the dataset → optionally draft a
   fix proposal with an LLM → the gate confirms the fix and catches anything it
   broke.
5. **Demo.** A small support agent with local tools, a retrieval step and an
   MCP tool server, instrumented end to end. A scripted scenario shows a prompt
   change causing a regression that the gate catches, then the fix loop turning
   the failing trace into a test.

## Architecture

```mermaid
flowchart LR
    subgraph Agent process
        A[agent run<br/>invoke_agent] --> L[LLM call<br/>chat]
        A --> T[tool call<br/>execute_tool]
        A --> R[retrieval]
        A --> MC[MCP client<br/>tools/call]
    end
    subgraph MCP server process
        MS[MCP server<br/>tools/call] --> ST[tool body]
    end
    MC -- "traceparent in params._meta" --> MS

    A & MS -. spans .-> EXP{{exporters}}
    EXP --> OTLP[(OTLP collector<br/>Jaeger, Tempo, ...)]
    EXP --> STORE[(local trace store<br/>SQLite / JSONL)]

    STORE --> VIEW[aeg traces<br/>CLI tree + web]
    DS[(dataset<br/>YAML / JSONL)] --> RUN[eval runner<br/>concurrency + cache]
    RUN -- drives --> A
    STORE -- tool calls per case --> SC[scorers<br/>exact, regex, schema,<br/>tool calls, judge, A/B]
    RUN --> SC --> REP[report<br/>JSON + Markdown]
    REP --> GATE{aeg gate run<br/>vs baseline}
    BASE[(baseline)] --> GATE
    GATE -- exit 1 --> BLOCK[block merge]
    GATE -- exit 0 --> SHIP[ship]

    STORE -- failing trace id --> FIX[aeg fix<br/>trace → regression case]
    FIX --> DS
    FIX -. optional .-> PROP[fix proposal<br/>LLM]
```

All LLM work (the judge, fix proposals and the demo agent) goes through a
provider interface. The default provider runs the headless Claude Code CLI
(`claude -p`) that is already signed in on the machine, so **no API key is
required**. The test suite replaces it with a scripted fake.

## Numbers

| What | Result | Command | Hardware |
|---|---|---|---|
| Tracing overhead per span | **target:** < 50 µs | `bench/bench_tracing.py` (not yet run) | — |
| Eval runner throughput | **target:** > 100 cases/s with a stubbed agent | `bench/bench_runner.py` (not yet run) | — |
| Judge agreement with hand labels | **target:** ≥ 85 % | `bench/judge_agreement.py` (not yet run) | — |

## Design decisions

- **OpenTelemetry, not a bespoke trace format.** Spans go anywhere OTLP goes,
  and the local store is just another exporter. Attribute names follow the
  `gen_ai.*` semantic conventions; where no convention exists yet (retrieval,
  eval metadata) attributes live under `aeg.*` and are listed in one place.
- **Traces are the source of truth for trajectory scoring.** The eval runner
  reads tool calls from the spans the agent already emits instead of asking
  every agent to return a custom result object.
- **The gate compares against a baseline, not just absolute thresholds.** LLM
  metrics are noisy; "faithfulness may not drop more than 5 points versus
  main" is a better release rule than a fixed number nobody can justify.
- **Headless Claude Code as the default LLM provider.** No keys in `.env`, no
  key in CI. Calls are locked down: no tools, no MCP servers, no hooks, no
  saved session.
- **Offline test suite.** Every test mocks the network and the model, so CI
  needs no secrets.

More, with the reasoning, in [`docs/decisions.md`](docs/decisions.md) (target).

## Roadmap

- [ ] Tracing contract, SDK, SQLite/JSONL + OTLP exporters
- [ ] MCP client/server context propagation
- [ ] Trace viewer: CLI tree + web page
- [ ] Datasets, scorers, runner, reports
- [ ] Release gate + example GitHub Action
- [ ] Fix loop: trace → regression case → fix proposal
- [ ] Demo agent + scripted regression scenario
- [ ] Measured numbers (tracing overhead, runner throughput, judge agreement)
- Later: online sampling of production traces into evals, judge calibration
  reports, flaky-case detection across repeated runs, cost/latency budgets as
  gate metrics.

## License

MIT (target: `LICENSE` file lands with the first code commit).
