# Direction

agent-eval-gates is quality tooling for LLM agents in production: trace what
an agent did, score releases against a baseline, and turn production failures
into regression tests. It is deliberately small: one tracing convention, one
dataset format, one gate, one loop from failure to test.

## Principles

- **Standards over formats.** OpenTelemetry spans with the `gen_ai.*` and
  `mcp.*` semantic conventions. Anything without a convention yet lives under
  `aeg.*`, listed in `tracing/conventions.py`.
- **The trace is the record.** Trajectory scoring, regression cases and fix
  proposals all read the same spans production emits.
- **Gate on change, not on absolutes.** Compare to a baseline with per-metric
  tolerances and flag every case that used to pass.
- **No keys required.** Model work defaults to headless Claude Code; tests and
  the default scenario run use a scripted model.
- **Honest numbers.** Every number comes from a script in `benchmarks/`.

## Scope today

See the README roadmap for what has landed. Most recently: final-state checks
and a disk clean-up agent on a simulated cloud that fails (`reference/disks`),
tested with planted bugs, random worlds, prompt-injection attacks and a contract
test against mocked EC2; retrieval and hallucination checks; human review of the
judge; evals as pytest tests. Before that: flaky-case
detection (`aeg eval run --repeats N`, pass@k / pass^k, and a gate that
counts a case as regressed only when it fails significantly more often than
in the baseline).

## Next useful work

- Online sampling: pull a share of production traces into a review queue and
  let a judge pre-label them.
- Judge calibration: track judge agreement with human labels over time and
  warn when a rubric drifts.
- Cost and latency budgets as first-class gate metrics in the PR comment.
- Run the disk contract tests against a sandbox AWS account. Today EC2 is
  mocked, which cannot show eventual consistency.
- Give the disk agent's prompt the two rules that the property tests found missing,
  and measure the real models again.
- An OTLP receiver so the store can ingest spans from agents in any language.
