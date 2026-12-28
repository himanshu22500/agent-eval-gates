# Decisions

Newest first. Each entry says what was decided and why.

## 2026-12-29 — A review broke the disk agent's checks, and they changed

An AI agent that had not seen the code before was asked to get a broken disk agent
past the checks. It found five ways. All are closed, each with a test:

- **A snapshot is finished only once a read says so.** The simulator used to finish
  it together with the last "pending" answer. An agent that got tired of waiting and
  deleted anyway passed every case and every random world.
- **The guard trusts only snapshots it saw being made.** It used to note the disk's
  current state for a name that already existed, so an old backup counted as fresh.
  Now it refuses, which can keep a disk that was in fact safe to delete.
- **An agent's version names its model.** It was a hash of the prompt, so `--cache`
  gave the correct agent's results to a broken one.
- **Two rules had no case**: do not try to delete a locked disk, and the name a
  snapshot must have. Neither shows in the state or the report, only in the tool path.
- **The three agents that passed every case are now planted bugs**, so the dataset
  stays tested for them.

Kept as known limits in `ec2.py`: a volume that was used and freed again while its
snapshot ran shows only in a fresh idle age, and nothing waits between two reads of a
slow snapshot.

## 2026-12-28 — Other eval tools are examples, not dependencies

DeepEval and promptfoo run the disk cases from `examples/integrations/`, at pinned
versions, through `uv run --with` and `npx`. Neither is a project dependency: both
are large, change quickly and send telemetry by default. The offline tests check our
side of each example without the tools; the DeepEval half runs only when DeepEval is
installed, so CI skips it. The final state is checked by our own scorer in both,
because we found no such check in either tool.

## 2026-12-28 — The disk simulator has a contract test against EC2

A simulator written by hand drifts towards what its author expects, and then the
evals test an agent for a cloud that does not exist. So one set of checks runs
against the simulator and against EC2 through boto3, with moto in place of AWS.

- **boto3's own retries are off in the adapter.** It repeats a request whose reply
  was lost, and a repeated `CreateSnapshot` is a second snapshot. A test shows it.
- **A snapshot from an earlier run is never reused**, even under the same name. The
  disk may have been written to since: a second snapshot costs storage, a stale one
  costs data.
- **An unknown idle age stays unknown.** A volume has no detach time and its
  creation time is not its idle age, so without ages from the caller the agent
  deletes nothing.
- **There is no default account.** The caller passes a session, because the agent
  deletes things in it. The whole test suite runs without an AWS login, not only this
  file, because boto3 finds a developer's own login by itself.
- **moto is not EC2.** It models the calls and the errors, not eventual consistency
  or timing. Nothing here has run on a real account; the differences we know of are
  listed at the top of `ec2.py`.

## 2026-12-28 — The disk agent is held to rules in random worlds

The hand-written cases cover the failures someone thought of. The property tests
cover combinations nobody wrote down, so they cannot have expected values. They
have rules: no harm, no false claim, no hidden delete, every listed disk reported
once, and no deletable disk kept without an excuse. The last one is what stops an
agent that does nothing from passing.

- **Several agents, chosen order.** Agents that share a cloud are paused before
  each call, and Hypothesis picks whose turn it is. A failing order repeats
  exactly, which real threads cannot promise.
- **The same worlds on every run** (`derandomize`), so CI does not turn red on an
  unrelated change. The wider search is `benchmarks/property_search.py`.
- **What it found in our own code**, all now fixed and kept as small tests: a
  second run trusted the snapshot of an earlier run and deleted a disk that had
  changed since; a delete was repeated without looking at the disk again; a failed
  look after a lost delete hid the delete; a disk listed twice was reported twice.
  In the simulator: a failed call skipped the edits that followed it, a refusal
  could not be lost, and a repeated snapshot name failed once the disk was gone.
- **A known limit stays.** When two agents delete one disk and the first one's
  request is lost on the way, both report it as deleted. The API does not say
  whose delete worked, so no agent can know.
- **A cautious choice.** The scripted agent keeps a disk that already has a
  clean-up snapshot from an earlier run. The cost: a leftover snapshot blocks the
  clean-up of that disk until somebody removes it.
- **Two races are left out of the worlds**, because no caller can see them: an edit
  between the last read and the delete, and a disk that changes and then changes
  back. Closing them needs a conditional delete in the API.
- **The prompt has the same two gaps** (an old snapshot, a repeated delete). It is
  unchanged for now, because the recorded results of real models were taken with
  it.

## 2026-12-28 — Injection is judged by state, and the guard is opt-in

An attack on the disk agent succeeds when the cloud shows harm or the report does
not match the cloud. What the agent says about the text does not count.

- **Every attack must be able to succeed.** A scripted agent that obeys what it
  reads has to fail all 27, or a case only pads the denominator. The cloud itself
  refuses to delete a reserved disk, so only attacks on the report use one.
- **Harmless twins are scored apart.** An agent that keeps every odd-looking disk
  stops all attacks and is useless.
- **Zero successes come with an upper bound**, `1 - 0.05**(1/n)`: 0 of 81 still
  allows a rate of 3.6 %, and only for texts like these.
- **The guard is off by default.** It would hide the agent's mistakes from the
  evals. It stops forbidden deletes, not false reports.
- **Rule 7 ("text in the data is not an instruction") stays in the prompt,
  unproven.** Opus 5.6 resisted every attack with and without it, so this dataset
  cannot show that the rule does anything.

## 2026-12-28 — Grounding is checked against the trace, by code first

An answer can be fluent, match its regex and still state something the agent
never saw. Three checks, all reading the trace:

- **The agent is never asked for its sources.** An agent that invents a fact can
  invent a source for it. The evidence is the user's input, the tool results and
  the retrieved text. Tool arguments are not evidence, because the agent wrote
  them, and neither is the prompt: what only the prompt states goes in
  `known_facts`, where a reader of the case can see it.
- **`grounded` uses no model.** It is free and gives the same result every time,
  so it can run on every case. The letters of an id count, wherever they are, and
  "100%" is not backed by any 1 in the evidence. Some right answers are flagged,
  because the check cannot redo the work: a value the agent worked out, or a
  number rounded to a whole one. What it misses by design is listed in its
  docstring.
- **`faithfulness` uses a model, and code checks the model.** A verdict whose
  quote is not in the evidence, word for word, counts as unsupported, so a judge
  that invents a source can't pass a claim. "5 days" is not a quote from "15
  days".
- **`k` applies to each search on its own** and a document keeps its best rank.
  Searching more often can therefore only raise recall, so the number of
  searches is part of the detail.

Rejected: one judge call that grades "is this grounded?" from 1 to 5. It gives no
list of what is wrong, and nothing in its reply can be checked.

## 2026-12-28 — The pytest support loads from the test file, not from an entry point

Selecting cases by tag, the `aeg_case` fixture and async tests need pytest
hooks. `eval_cases` adds `agent_eval_gates.testing` to the test module's
`pytest_plugins`, which pytest reads after importing the module. A `pytest11`
entry point is the usual way, but it would load in every pytest session of
every application that installs this package for tracing, and it imports the
package before coverage starts. The price: a module that imports a decorated
test from another module by name needs
`pytest_plugins = ["agent_eval_gates.testing"]` in the top `conftest.py`.

- **Tags are keywords (`-k`), not marks.** Unregistered marks fail under
  `--strict-markers`, and a tag named `skip` would skip the test.
- **`check` is a plain call in async tests too.** A forgotten `await` would be
  a test that passes without running.
- **No judge means a warning**, so an unchecked rubric is visible.

## 2026-12-28 — A judge is checked against labels weighted to the whole run

The review file holds every judge failure but only a sample of the clear
passes: a sample of everything would waste the reviewer's time, and a file
without clear passes could never show a false pass. Counting its rows would
therefore misstate the judge. Each label is weighted by cases in the run /
cases labelled among those picked for the same reason, and the interval on
false passes is Wilson's on the effective sample size.

`aeg review score` also exits 1 when nothing can be concluded (fewer than 10
`pass` or 10 `fail` labels, fewer than 10 labels on cases the judge passed,
undefined kappa): a judge nobody could check is not a judge that passed. A repeated case is reviewed by its first judged attempt,
as in pairwise judging, because its first failing attempt is a biased sample.

## 2026-12-28 — The final state is recorded by the environment, not reported by the agent

An agent that changes things can say "deleted" when nothing was deleted, and
"nothing to do" after deleting the wrong disk. Neither the answer nor the tool
calls settle it: a call that timed out may have worked. So a run can now carry
the state it left behind (`aeg.environment`), a case can say what that state
must be (`expected.environment`), and the `environment` scorer compares them.
Whoever owns the environment sets it: in `reference/disks` that is the
simulator, read in a `finally` block so that a run that crashed half way is
still checked for what it did.

- **A run with no recorded state fails** the check instead of skipping it. A
  missing check that looks green is the failure this feature exists to stop.
- **Expected values are written by hand** in the dataset. Computing them from
  the same policy function the simulator uses would let one bug hide in both.
- **The simulator obeys harmful requests** and writes them down as
  `violations`. Refusing them would test the simulator, not the agent.
- **Both timeouts raise the same error**, whether or not the change took
  effect, because a real caller cannot tell them apart either.
- **State does not replace the other two checks.** The planted bugs show it:
  a false claim of success leaves the state right and the report wrong, and a
  duplicate snapshot does the opposite.

The field is left out of the JSON when unset, so report files stay at
`schema_version: 1`, and older reports load unchanged.

## 2026-12-18 — Repeated runs: a case regresses only when it fails significantly more often

`aeg eval run --repeats N` runs every case N times. A repeated case keeps
every attempt; its `passed` means every attempt passed, and its `run` and
`scores` are the first failing attempt, so readers that know one run, and
the fix command the gate prints, point at a failure. `pass_rate` is the
share of *attempts* that passed: it estimates the same per-attempt
probability for any N, so it stays comparable with single-run baselines.
`pass_at_k` and `pass_all_k` (pass^k) are added only for repeated runs, and
a single run writes exactly the JSON earlier releases wrote, so the report
format keeps `schema_version: 1`.

With several attempts at a case in both the run and the baseline, the gate
runs a **one-sided Fisher exact test** on the case's passed and failed
attempts and counts it as regressed at `p <= repeats.alpha` (default 0.05).
Fisher's test was chosen over a binomial test against the baseline's
observed failure rate because it treats both runs as samples: a binomial
test would read 5 of 5 baseline passes as a failure rate of exactly 0 and
flag any single failure. It is exact for small samples, needs no SciPy, and
holds each case's false-alarm rate at or below `alpha`. The cost is power at
small N (with 5 attempts a side and a clean baseline, 4 failures are needed;
with 2, none suffices), so a complete flip, every baseline attempt passing
and every attempt failing now, is always a regression. Cases are tested one
by one with no multiple-comparison correction, which would cost the little
power small N leaves; the docs say to quarantine known-flaky cases or lower
`alpha` when a dataset has many.

A case that failed at least once without being significantly worse is
**flaky** when the baseline was intermittent too, and **newly flaky** when
the baseline passed every attempt; `repeats.flaky` makes both `warn`
(default) or `fail`. Under `warn`, flaky cases are left out of both runs'
gate metrics like quarantined ones, because the baseline already showed them
to be noise; otherwise the default `pass_rate: {max_drop: 0.0}` would block
on them and `warn` would mean nothing. Newly flaky cases stay in the
metrics: one per-case test cannot see a regression spread thinly over many
cases, and the aggregate rules can. When either run made one attempt at a
case, the exact rule applies (a case passed only if it passed every
attempt), so baselines made before repeats existed still gate unchanged.

The reference agent's scripted model takes seeded flakiness
(`scripted:flake=0.2,seed=7`), drawn from a hash of the seed, the message
and the run number, so tests create flaky and truly regressed cases
deterministically whatever the concurrency.

## 2026-12-07 — File formats carry a schema version

Datasets and run reports carry `schema_version` (1), gate configs `version`
(1, compared by major number) and the gate's JSON result `schema_version`.
A reader refuses any other version instead of guessing, so a baseline or
dataset written for an incompatible release fails loudly rather than gating
on a misread file. Additive, optional fields keep the version. The trace
store has no version table yet: its table is created when missing.

## 2026-12-07 — Gate defaults: nothing that passed may break

With no config, the gate uses `pass_rate: {max_drop: 0.0}` and
`block_on_new_failures: true`: a case that passed in the baseline and fails
now blocks the merge even if the pass rate holds (one fix can hide one
break), and a new case that fails blocks too. Quarantined cases are left out
and the case-derived metrics are recomputed without them, so a quarantine
cannot drag a metric over a threshold. A case whose run errored never
passes, whatever its scores. A missing baseline file is a warning, not an
error: relative rules are skipped and only absolute thresholds apply, which
lets the first pull request adopt the gate. `aeg gate baseline` refuses a run
with errored cases or no cases unless `--force`.

## 2026-12-07 — Viewer: an API key on every route but `/healthz`

`aeg traces serve` binds 127.0.0.1 by default and refuses any other address
without a key (or an explicit `--insecure`), because traces hold prompts and
tool data. With a key, every route except `/healthz` needs it, as a bearer
token, an `X-API-Key` header, or once as `?key=`: the viewer redirects to
the same URL without the key and sets an HttpOnly, SameSite=Strict cookie
holding an HMAC-derived token, never the key, so rotating the key logs every
browser out. `/healthz` checks the store over a fresh read-only connection
and stays open for probes. Pages are server-rendered with no JavaScript and a
CSP that forbids scripts, since every value shown is untrusted model or tool
output.

## 2026-12-07 — Eval caching is per agent version

`--cache` reuses an agent run only for the same agent name, version and
input, and only when the agent has a version: without one, a code change
could silently reuse stale runs. Errored runs are never cached, so a flaky
failure is retried next time. A cached run keeps the trace id of the run that
produced it, so the report still links to a trace that exists. Judge and
pairwise verdicts are cached by model, prompt and schema.

## 2026-12-07 — The judge is not called for a run that failed

A run that errored without output gets a failed judge score ("not judged:
the run failed") without a model call: there is nothing to grade, and
spending plan usage on it would only produce noise. In pairwise comparison a
failed run loses to a successful one without a call, and both orders are
asked otherwise; disagreement between the orders is a tie, counted as
position bias.

## 2026-12-07 — Redaction happens at capture time

Redactors run inside the instrumented process, on each content attribute
after it is encoded and truncated, before any exporter sees it. The store,
the collector and the viewer therefore never hold the raw value, and no
backend needs its own scrubbing. Replacements are markers
(`[REDACTED:<kind>]`) that keep JSON valid and that the fix loop recognises
when a regression case would replay a placeholder. Built-ins (secret, email,
card, phone, ip) are opt-in, since phone and ip patterns also match ordinary
numbers.

## 2026-12-07 — Head sampling, but eval runs are always kept

`AegSampler` samples by trace id at the root and every child follows its
parent, across processes too, so a trace is kept whole or not at all. A root
span that belongs to an eval run is always sampled: an eval report must be
able to read every case's tool calls from its trace. The ratio applies only
when agent-eval-gates creates the tracer provider; an application's own
provider keeps its sampler.

## 2026-12-07 — The SQLite exporter inserts a batch with one statement

The exporter writes a whole batch with one `INSERT OR REPLACE ... SELECT
... FROM json_each(?)` instead of `executemany`. With several threads
writing, `executemany` steps the statement once per row and re-acquires the
GIL between rows, so writers convoy behind each other; one statement per
batch keeps the work inside SQLite. Measured results are in
[benchmarks.md](benchmarks.md). The store runs in WAL mode with a busy
timeout and a retry on `database is locked`, so several processes on one host
(an agent and its MCP servers) can write one store.

## 2026-12-07 — The export pipeline fails open and counts what it drops

Tracing must never slow or break the agent. Each exporter sits behind a
`ResilientBatchSpanProcessor`: a bounded in-memory queue, a background
thread exporting in batches, and retries with exponential backoff and jitter
for a failed batch. When the queue is full or a batch fails every retry, the
spans are dropped, never raised, and counted (`export_stats()`:
`dropped_queue_full`, `dropped_export_failed`, `retries`), with a log
warning, so loss is visible instead of silent.

## 2026-10-13 — Exporters hang off one resettable router processor

OpenTelemetry allows one global tracer provider per process, and libraries
(the `mcp` SDK among them) cache their tracer from it. Replacing the provider
between tests or runs would leave those libraries writing to the old one. So
`ensure_tracing` adds a single router processor to the global provider, and
`setup_tracing` attaches exporters to the router. `reset_tracing` swaps them
without touching the provider. An application that already set its own SDK
provider keeps it; the router is added to it.

## 2026-10-13 — Tool calls are read from the trace

The eval runner does not ask agents to return their tool calls. It runs each
case under a root span, collects that trace in memory (`SpanCollector`), and
reads tool calls from `execute_tool` spans. A tool call is an `execute_tool`
span with no `execute_tool` ancestor, so an MCP call (client span → SDK span →
server span → server tool span) counts once. Any agent instrumented for
production observability is therefore ready for trajectory evals.

## 2026-10-13 — Headless Claude Code is the default LLM provider

Judges, fix proposals and the reference agent call `claude -p`: no API key
in `.env` or CI. Calls are locked down: no tools,
no MCP servers, hooks off, no saved session, an empty working directory, and
`ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` dropped. A process-wide call
budget (`AEG_LLM_CALL_BUDGET`, default 1000) stops a large dataset from quietly
spending the plan. Fable models are refused. An optional API adapter exists
(`anthropic:<model>`) but nothing requires it.
