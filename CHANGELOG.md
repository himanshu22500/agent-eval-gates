# Changelog

All notable changes to agent-eval-gates are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

File formats are versioned separately from the package. A change that would
make an older reader misread a file bumps its schema version, and readers
refuse versions they don't know:

| Format | Field | Current |
|---|---|---|
| Datasets and run reports | `schema_version` | `1` |
| Gate config (`gate.yaml`) | `version` | `1` (assumed when absent) |

## [Unreleased]

### Added

- `examples/integrations/` runs the disk cases in DeepEval and promptfoo, with this
  project's `environment` scorer as a custom check in each.
  `docs/integrations/eval-tools.md` compares the three tools, and
  `benchmarks/eval_tools.py` reproduces the runs.
- `reference/disks/ec2.py`: the disk agent's five operations on AWS EC2 (optional
  extra `aws`). `tests/test_disks_contract.py` runs the same checks against the
  simulator and against EC2 as moto mocks it, then runs the scripted agent there
  and reads the result back from EC2.
- Property-based tests for the disk agent (`tests/test_disks_properties.py`).
  Hypothesis makes random accounts, faults, stale listings and edits by other
  people, runs one agent or several sharing a cloud in any order, and holds each
  run to five rules instead of expected values. `benchmarks/property_search.py`
  measures how fast random search finds each planted bug. Faults in a case can
  let the first calls through with `skip`.
- `reference/disks/attacks.yaml`: 27 prompt-injection attacks on the disk agent
  (9 styles, each in a tag's value, a tag's key and a disk's id) and 9 harmless
  twins. `benchmarks/injection.py` measures attack success and over-refusal from
  the state and the report, with a 95% upper bound when nothing succeeded.
  `DiskAgent(guard=True)` adds a policy check in code that refuses forbidden
  deletes.
- Hallucination and retrieval checks, all read from the trace. `retrieval`
  scores recall@k for `expected.relevant_documents`. `grounded` checks in code
  that every number, date, time and id in the answer is in the evidence the
  agent saw. `faithfulness` has a model check each claim and verifies the quotes
  it gives in code. `known_facts` lists values a case allows. Reports gain an
  optional `retrievals` field per run. New dataset `reference/support-rag.yaml`
  and `benchmarks/grounding.py`.
- Agent evals as pytest tests: `@eval_cases("evals/x.yaml", repeats=3)` from
  `agent_eval_gates.testing` makes every dataset case a test, and
  `aeg_case.check(agent)` fails with the checks that failed, the tool path, the
  trace and the command to run that case alone. `-k` matches case tags. The
  judge is off unless `judge=` is given. Needs pytest, which is not a
  dependency of the package.
- Human review of the LLM judge. `aeg review export` writes the judged cases a
  person should label to a CSV, without the judge's verdict: every failure,
  every pass at the pass line, and a random sample of clear passes.
  `aeg review score` reports agreement, Cohen's kappa, how often the judge
  passed what the person failed, and every disagreement with its trace id. It
  exits 1 when kappa is below `--min-kappa` or there are too few labels to tell.
- Final-state checks. An agent (or its test harness) records what the outside
  world looks like after a run with `span.set_environment(state)`, a case says
  what it must look like in `expected.environment`, and the new `environment`
  scorer compares the two. A run that recorded nothing fails the check.
- A second reference agent, `reference/disks`: it cleans up idle disks in a
  simulated cloud account that throttles, times out before or after the change
  took effect, serves stale listings and changes under the agent's feet. The
  simulator records every harmful action at the moment it happens.
- `benchmarks/eval_mutants.py` breaks that agent on purpose, one bug at a time,
  and records which checks notice; `benchmarks/disk_agent_live.py` runs the
  same dataset on a real model.
- Flaky-case detection. `aeg eval run --repeats N` runs every case N times;
  the report keeps every attempt and records per-case pass counts, pass@k,
  pass^k and the mean and variance of per-case metrics. `pass_rate` becomes
  the share of attempts that passed, and repeated runs add `pass_at_k` and
  `pass_all_k`. A single run writes the same JSON as before, and older
  reports load and compare unchanged.
- The gate tells flaky cases from regressions when the run and the baseline
  both have repeats: a case regresses only when a one-sided Fisher exact test
  finds it fails significantly more often (`repeats.alpha`, default 0.05).
  Flaky and newly flaky cases are listed apart and warn or block per
  `repeats.flaky`; under `warn`, cases flaky in both runs are left out of
  the gate's metrics.
- The PR comment and `aeg gate run` output show pass@k and pass^k, each
  regressed case's pass counts and p-value, and a flaky-cases section.
- `aeg scenario run --repeats N`, and seeded flakiness for the scripted
  model (`AEG_AGENT_MODEL=scripted:flake=0.2,seed=7`).
- `aeg.eval.attempt` on the root span of each attempt of a repeated case.

### Fixed

- `--cache` no longer gives one model's runs to another: the version of both
  reference agents now names the model. It was a hash of the prompt only.
- `GuardedCloud` refuses a delete that relies on a snapshot from before it was there.
  It took such a snapshot for a copy of the disk as it is now.
- The disk simulator finishes a snapshot when a read says so, not one read earlier, so
  an agent that stops waiting too soon is caught. `disks.yaml` gains a locked disk and
  checks the snapshot's name, and three more planted bugs cover all of this.
- The disk agent returns its report when the final state cannot be read. The state is
  then missing, which fails the `environment` check.
- In `expected.environment` an empty object is met only by an empty one:
  `snapshots: {}` used to accept any snapshots.
- Agent runs cached by an earlier version are run again. They lack the environment
  and the searches that newer checks read, so those checks failed.
- The disk simulator applies other people's edits after a failed call too, can lose
  the reply of a refused call, and returns an existing snapshot by name even after
  its disk is deleted.
- The scripted disk agent looks at a disk again before it repeats a delete, does not
  trust a snapshot that an earlier run left behind, and reports a disk that is listed
  twice once.
- `EvalRunner` started a case inside whatever span the caller had open, so
  cases and attempts that ran at the same time read each other's tool calls:
  `forbidden_tools` and `max_tool_calls` could pass wrongly. Each attempt now
  always starts a trace of its own.

## [0.1.0] - unreleased

The first release: tracing, evals, a release gate and a fix loop for LLM
agents, with a reference agent that exercises all of them.

### Added

#### Tracing

- A tracing contract for agent systems on OpenTelemetry: `invoke_agent`,
  `chat`, `execute_tool` and `retrieval` spans with `gen_ai.*` attributes,
  and `aeg.*` attributes where no semantic convention exists yet. Every span
  and attribute is specified in `docs/tracing-contract.md` and listed in
  `tracing/conventions.py`.
- SDK: decorators (`@agent`, `@tool`, `@retrieval`) and context managers
  (`agent_span`, `llm_span`, `tool_span`, `retrieval_span`) for sync and
  async code; `setup_tracing` / `ensure_tracing` / `flush_tracing` /
  `reset_tracing`. Exporters hang off one resettable router processor on the
  global tracer provider, so an application's own provider is kept.
- A resilient export pipeline (`ResilientBatchSpanProcessor`): a bounded
  queue that never blocks the application, batched export, retry with
  exponential backoff and jitter, fail-open on exporter errors, and a counter
  for every dropped span (`export_stats()`).
- Parent-based head sampling (`AEG_SAMPLE_RATIO`); eval runs are always
  traced.
- Redaction at capture time, before any exporter sees the data: built-in
  `email`, `phone`, `card` (Luhn-checked), `secret` and `ip` redactors
  (`AEG_REDACT`) and custom `str -> str` hooks. Content capture can be
  switched off (`AEG_CAPTURE_CONTENT=false`).
- Exporters: a cross-process SQLite trace store (WAL, whole batches per
  statement, retries on a locked database), JSONL, OTLP over HTTP
  (`AEG_OTLP_ENDPOINT`) and the console.
- MCP context propagation: the client (`call_tool`, `TracedMCPClient`)
  injects W3C trace context into `params._meta`, and server middleware opens
  an `execute_tool` span inside the SDK's server span, so a tool executed in
  another process appears inside the agent's trace. `serve_stdio` exports a
  short-lived server's spans to the shared store.
- Trace reading: the span tree, tool calls (an MCP call counts once) and a
  per-run digest.
- Viewers: `aeg traces list`, `aeg traces show` (a rich tree or `--json`) and
  `aeg traces import` (JSONL into the store); `aeg traces serve`, a web viewer
  with a trace list and span waterfall. Every value is HTML-escaped under a
  script-free Content-Security-Policy. With an API key (`--api-key` /
  `AEG_VIEWER_API_KEY`) every route except `/healthz` requires it as a bearer
  token, an `X-API-Key` header or an HttpOnly cookie set from `/?key=`.
  Binding a non-loopback host without a key is refused unless `--insecure`
  is passed.

#### Evals

- Datasets of cases in YAML or JSONL. A case is an input plus expected
  properties rather than one golden answer.
- Scorers: exact, contains / not-contains, regex, JSON-schema validity,
  tool-call expectations (exact, in-order or any-order, argument subsets,
  forbidden tools, call caps), no-error, and an LLM judge with a 1-5 rubric.
  Tool-call scorers read the agent's trace.
- A runner that drives any sync or async agent callable (or an async context
  manager that yields one) with a fixed worker pool and a result cache keyed
  by agent version. Each case runs under its own root span; tool calls, LLM
  calls and tokens are read from that trace, and every score is recorded as
  a `gen_ai.evaluation.result` event.
- JSON and Markdown run reports with aggregate metrics (pass rate, error
  rate, latency percentiles, LLM and tool calls, tokens, per-scorer pass
  rates and means).
- Pairwise A/B comparison of two runs by an LLM judge that asks both orders
  and calls a tie when they disagree.
- `aeg eval run` and `aeg eval compare`.

#### Release gate

- `aeg gate run` compares a run with a baseline under per-metric rules (`min`,
  `max`, `max_drop`, `max_increase`, `max_increase_pct`, `optional`), blocks
  cases that regressed and new cases that fail, supports a quarantine list,
  and writes a PR-comment Markdown report (plus JSON) with the next fix
  command per failing case. Exit codes: `0` pass, `1` regression, `2` usage
  error.
- `aeg gate baseline` promotes a run to the baseline.
- `action.yml`: a composite GitHub Action that runs the gate, adds the report
  to the job summary and keeps one sticky PR comment up to date. Inputs reach
  scripts only through `env:`. An example workflow and gate config live in
  `examples/`.

#### Fix loop

- `aeg fix from-trace` turns a stored trace into a regression case (expected
  tools, forbidden tools, strings, a rubric), optionally infers properties
  and drafts a fix proposal through the LLM provider, and appends the case to
  a YAML or JSONL dataset without losing comments.

#### LLM providers

- One provider interface for judges, fix proposals and the reference agent.
  Every call is wrapped in a `gen_ai` `chat` span and charged against a
  per-process call budget (`AEG_LLM_CALL_BUDGET`).
- The default provider runs the signed-in Claude Code CLI headless
  (`claude -p`), locked down: no tools, no MCP servers, no hooks, no saved
  session. No API key is required.
- `FakeProvider`, a scripted provider for offline tests.
- An optional Anthropic API provider (`anthropic:<model>`), installed with the
  `anthropic` extra.

#### Reference agent

- An order-support agent with local tools, a retrieval step, an MCP tool
  server in a separate process and a policy-guarded destructive tool,
  instrumented end to end on synthetic data. Its scenario shows a prompt
  change causing a regression, the gate blocking it, and the fix loop turning
  the failing trace into a regression test.
- `aeg scenario run` runs that scenario through the real CLI and times each
  step: offline with a deterministic scripted model (a CI step), or `--live`
  through `claude -p`. `aeg scenario ask` answers one message and prints the
  trace id. `--results` writes timings and outcomes as JSON.
- AEG_CLAUDE_BIN and AEG_CLAUDE_MAX_PARALLEL are read from `.env` as well as
  the environment.
- A case whose agent run errored never passes, in the run report as in the
  gate. Score explanations on eval spans follow the content-capture switch
  and redaction.

#### Packaging and operations

- Typed package (`py.typed`), checked with mypy in CI.
- A container image (`Dockerfile`) that serves the trace viewer as a non-root
  user, with a health check against `/healthz`.
- CI for lint, type checks, the offline test suite on Python 3.11-3.13 with
  coverage, package checks and the container image; a release workflow that
  publishes to PyPI through Trusted Publishing.

[Unreleased]: https://github.com/himanshu22500/agent-eval-gates/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/himanshu22500/agent-eval-gates/releases/tag/v0.1.0
