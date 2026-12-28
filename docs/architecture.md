# Architecture

How agent-eval-gates is put together: the components, how spans and results
flow between them, and why each piece is built the way it is. The span and
attribute names are specified in [`tracing-contract.md`](tracing-contract.md);
the decisions behind this design, with their reasoning, are logged in
[`decisions.md`](decisions.md). Measured costs (tracing overhead, export
throughput) are in [`benchmarks.md`](benchmarks.md), generated from the
scripts in `benchmarks/`; this document states none.

## Contents

1. [Components](#1-components)
2. [Instrumentation](#2-instrumentation)
3. [One global provider, one router](#3-one-global-provider-one-router)
4. [The export pipeline](#4-the-export-pipeline)
5. [Exporters](#5-exporters)
6. [Sampling](#6-sampling)
7. [Redaction](#7-redaction)
8. [MCP: one trace across processes](#8-mcp-one-trace-across-processes)
9. [Reading a trace](#9-reading-a-trace)
10. [The eval runner](#10-the-eval-runner)
11. [Scorers](#11-scorers)
12. [Pairwise judging](#12-pairwise-judging)
13. [The release gate](#13-the-release-gate)
14. [The fix loop](#14-the-fix-loop)
15. [The LLM provider layer](#15-the-llm-provider-layer)
16. [The reference agent](#16-the-reference-agent)

## 1. Components

```mermaid
flowchart LR
    subgraph agentproc["Agent process"]
        INST["instrumentation<br/>@agent @tool @retrieval<br/>agent_span llm_span tool_span"]
        PROV["LLM providers<br/>BaseProvider.complete"]
        MCPC["MCP client<br/>call_tool / TracedMCPClient"]
        TP["global TracerProvider<br/>AegSampler"]
        ROUTER["router processor"]
        COL["SpanCollector"]
        RBSP["ResilientBatchSpanProcessor<br/>one per exporter"]
        INST --> TP
        PROV --> TP
        MCPC --> TP
        TP --> ROUTER
        ROUTER --> COL
        ROUTER --> RBSP
    end

    subgraph serverproc["MCP server process"]
        MW["ToolTracingMiddleware<br/>serve_stdio"]
        SSP["SimpleSpanProcessor"]
        MW --> SSP
    end

    MCPC -- "tools/call, traceparent in params._meta" --> MW

    RBSP --> SQLITE[("SQLite trace store")]
    RBSP --> JSONL[("JSONL file")]
    RBSP --> OTLP[("OTLP collector")]
    SSP --> SQLITE

    SQLITE --> VIEW["aeg traces<br/>CLI tree, web viewer"]
    SQLITE --> FIX["aeg fix from-trace"]

    DS[("dataset<br/>YAML / JSONL")] --> RUN["eval runner<br/>aeg eval run"]
    RUN -- "calls" --> INST
    COL -- "the case's spans" --> RUN
    RUN --> SC["scorers + LLM judge"]
    SC --> REP[("run report<br/>JSON + Markdown")]
    REP --> GATE["release gate<br/>aeg gate run"]
    BASE[("baseline report")] --> GATE
    GATE --> PR["exit code + PR comment"]
    FIX -- "regression case" --> DS
```

| Package | Modules | Role |
|---|---|---|
| `agent_eval_gates.tracing` | `conventions`, `sdk`, `export`, `store`, `redaction`, `mcp`, `tree`, `collector`, `viewer`, `web`, `cli` | The tracing contract, instrumentation, the export pipeline and exporters, sampling, redaction, MCP propagation, reading traces, the viewers. |
| `agent_eval_gates.llm` | `base`, `claude_code`, `anthropic_api`, `fake` | One provider interface for every model call: the headless Claude Code CLI (default), an optional API adapter, a scripted provider for tests. |
| `agent_eval_gates.evals` | `models`, `runner`, `scorers`, `grounding`, `pairwise`, `review`, `cache`, `report`, `cli`, `review_cli` | Datasets and run reports, the concurrent runner, scorers, retrieval and hallucination checks, the LLM judge, pairwise A/B, human review of the judge, the result cache. |
| `agent_eval_gates.testing` | one module | Dataset cases as pytest tests, a thin layer over the runner. |
| `agent_eval_gates.gate` | `config`, `compare`, `report`, `cli` | Baseline comparison, the pass/fail verdict, the PR-comment report. |
| `agent_eval_gates.fixloop` | `regression`, `infer`, `propose`, `cli` | A failing trace to a regression case, optional inferred expectations and a drafted fix. |
| `agent_eval_gates.reference` | `agent`, `tools`, `shipping_server`, `scripted_model`, `scenario`, `cli` | The reference agent, its datasets and gate config, and the scenario that runs the whole loop ([section 16](#16-the-reference-agent)). |
| `agent_eval_gates.cli` | | The `aeg` command: `traces`, `eval`, `review`, `gate`, `fix`, `scenario`. |

Every component reads the same record, the trace. The eval runner scores
tool calls from the spans the agent already emits; the fix loop rebuilds a
case from a stored trace; the gate's report links each failing case to its
trace id. Nothing asks an agent to report what it did.

## 2. Instrumentation

`tracing/sdk.py` emits the contract's spans through the OpenTelemetry API
only. Until an application configures the SDK (`setup_tracing`, or anything
that calls `ensure_tracing`), the tracer is OpenTelemetry's proxy tracer and
every span is non-recording, so an instrumented library costs little in an
application that does not trace.

Two styles, same spans:

| Context manager | Decorator | Span |
|---|---|---|
| `agent_span(name, input=, agent_id=, version=, conversation_id=)` | `@agent(name)` | `invoke_agent {name}` |
| `llm_span(model=, provider=, system=, prompt=, purpose=)` | (providers call it) | `chat {model}` |
| `tool_span(name, arguments=, call_id=, transport=, description=, kind=)` | `@tool(name)` | `execute_tool {name}` |
| `retrieval_span(source, query=)` | `@retrieval(source)` | `retrieval {source}` |

Each context manager yields a `SpanHandle` with the contract's setters:
`set_output` (agent output), `set_result` (tool result),
`set_output_messages` (model reply), `set_documents` (retrieved documents
and their count), `record_usage` (tokens), `fail` (mark the span failed
without raising, for example on a tool error result) and `set_attribute`.
The decorators work on sync and async functions; they read the function's
signature once, at decoration, and record the call's arguments as the input
(`@agent`), the arguments (`@tool`, always a name → value object) or the
query (`@retrieval`, the first string argument), and the return value as the
output, result or documents.

### `_SpanScope`: the per-span hot path

Every helper returns a `_SpanScope`, a small class with `__enter__` and
`__exit__` rather than a generator-based context manager, because it runs for
every span. On enter it:

1. starts the span with its structural attributes (`None` values dropped);
2. **only if the span is recording and content capture is on**, calls the
   scope's content function and sets the content attributes (agent input,
   prompt and system instructions, tool arguments, retrieval query). Content
   is never JSON-encoded, cut or redacted for a span that will not be kept;
3. makes the span current (`context.attach`), so spans opened inside it
   become its children, on the same thread or asyncio task.

On exit it records an exception, if one escaped, as an exception event with
`error.type` set to the exception's class name and status `ERROR` (message cut
to 500 characters); detaches the context; ends the span. The exception is
re-raised. `GeneratorExit` is not treated as a failure.

Content values are encoded by `to_attribute` (strings as they are, anything
else as JSON) or `_json_attribute` (always JSON, so a string input
round-trips as a string), cut to `CONFIG.max_attribute_chars` (16 000) with a
`…[truncated N chars]` marker, and passed through the active redactors. A
JSON value that is cut is stored as a JSON string, so it still parses.

## 3. One global provider, one router

OpenTelemetry allows one global `TracerProvider` per process, and libraries
cache the tracer they get from it (the `mcp` SDK does). Replacing the
provider between runs or tests would leave those libraries writing to the old
one. So agent-eval-gates never replaces it:

- `ensure_tracing(service_name)` creates an SDK `TracerProvider` with the
  `service.name` resource and `AegSampler` if none is set, and adds **one**
  processor to it, the router (`_Router`), exactly once. If the application
  already set its own SDK provider, the router is added to that provider and
  its resource and sampler are kept.
- `setup_tracing(...)` attaches exporters to the router, each behind its own
  processor. Calls add up.
- `reset_tracing()` flushes and removes every processor from the router,
  clears the redactors and sets sampling back to 100 %, without touching the
  provider.
- The eval runner's `SpanCollector` is one more processor on the router.

`setup_tracing` takes its unset options from settings (`AEG_*`): content
capture, sample ratio, redactors, and the export pipeline's queue, batch,
delay and retry settings. Where spans go is explicit: `store=`, `jsonl=`,
`otlp_endpoint=`, `console=`, and `exporters=[...]` for any other
`SpanExporter`. With `batch=True` (the default) each exporter sits behind a
`ResilientBatchSpanProcessor`; `batch=False` uses OpenTelemetry's
`SimpleSpanProcessor`, which exports each span as it ends (short-lived
processes such as an MCP server on stdio, and tests).

## 4. The export pipeline

Tracing must never break or stall the application it observes.
`ResilientBatchSpanProcessor` (`tracing/export.py`) is the processor behind
every batching exporter:

```mermaid
flowchart TD
    SPANEND["span ends on an application thread"] --> ROUTER["router on_end"]
    ROUTER --> COLL["SpanCollector, when an eval run watches the trace"]
    ROUTER --> ONEND["ResilientBatchSpanProcessor on_end, one per exporter"]
    ONEND --> SAMPLED{"sampled and not shut down?"}
    SAMPLED -- no --> IGNORE["ignored"]
    SAMPLED -- yes --> FULL{"queue at max_queue_size?"}
    FULL -- yes --> DROPQ["dropped_queue_full + 1<br/>warning logged once"]
    FULL -- no --> APPEND["append to the queue, received + 1<br/>wake the worker at max_batch_size"]
    APPEND -.-> WORKER["worker thread aeg-span-export<br/>wakes on a full batch, the delay timer,<br/>force_flush or shutdown"]
    WORKER --> TAKE["take up to max_batch_size spans"]
    TAKE --> EXPORT["exporter.export(batch)"]
    EXPORT -- SUCCESS --> DONE["exported + n, batches + 1"]
    EXPORT -- "FAILURE or an exception" --> LEFT{"retries left and<br/>not shutting down?"}
    LEFT -- yes --> SLEEP["retries + 1<br/>sleep: exponential backoff with jitter"]
    SLEEP --> EXPORT
    LEFT -- no --> DROPF["dropped_export_failed + n<br/>warning logged"]
```

- **The hot path only appends.** `on_end` takes a lock, checks the bound and
  appends to an in-memory deque. It never waits on an exporter.
- **Bounded, and drops are counted.** When the queue holds
  `max_queue_size` spans (`AEG_EXPORT_QUEUE_SIZE`, default 50 000), new spans
  are dropped and counted in `dropped_queue_full`, with one warning logged.
  OpenTelemetry's stock `BatchSpanProcessor` discards spans without a
  counter; here every span is accounted for:
  `received + dropped_queue_full` spans arrived, `exported +
  dropped_export_failed` of the received ones are settled.
- **Batches.** One daemon worker thread (`aeg-span-export`) per processor
  takes up to `max_batch_size` spans (`AEG_EXPORT_BATCH_SIZE`, default
  2 048) when a batch is full, when `schedule_delay_ms`
  (`AEG_EXPORT_DELAY_MS`, default 250) passes, on `force_flush`, or at
  shutdown.
- **Retry with backoff and jitter.** A batch whose export returns
  `FAILURE` *or raises* is retried up to `max_retries` times
  (`AEG_EXPORT_MAX_RETRIES`, default 5). The delay before retry *n* is
  `min(5 s, 0.05 s × 2^(n-1))`, multiplied by a random factor between 0.5
  and 1, so processes that failed together do not retry in lockstep. After
  the last attempt the batch is dropped and counted in
  `dropped_export_failed`. During shutdown a failed batch is not retried.
- **Fail open.** An exporter's exception is caught and logged; nothing
  propagates into the application.
- **Flush and shutdown.** `force_flush(timeout)` wakes the worker and waits
  until the queue is empty and no batch is in flight, or the timeout passes
  (it returns `False` then). `shutdown()` flushes, stops the worker and shuts
  the exporter down.

`export_stats()` (in `agent_eval_gates.tracing.sdk`) sums `received`,
`exported`, `dropped_queue_full`, `dropped_export_failed`, `retries` and
`batches` over every batching processor on the router. See
[operations: reading `export_stats()`](operations.md#reading-export_stats).

## 5. Exporters

Every exporter is an ordinary OpenTelemetry `SpanExporter`, so the local
store is just one more place spans go and OTLP can run alongside it.

### SQLite trace store (`tracing/store.py`)

One table, one row per span:

| Column | Holds |
|---|---|
| `span_id` | primary key (16 hex characters) |
| `trace_id` | 32 hex characters; indexed (`spans_trace`) |
| `parent_span_id` | `NULL` for a root |
| `name`, `kind` | span name, `INTERNAL` / `CLIENT` / `SERVER` / ... |
| `start_ns`, `end_ns` | Unix epoch nanoseconds; `start_ns` is indexed (`spans_start`) |
| `status`, `status_message` | `UNSET` / `OK` / `ERROR` and its message |
| `service` | the resource's `service.name` |
| `operation` | `gen_ai.operation.name`, copied out of the attributes |
| `eval_run_id` | `aeg.eval.run_id`, copied out (set on eval case roots) |
| `attributes`, `events` | JSON text |

`TraceStore` reads and writes it: `spans(trace_id)` (a unique prefix of the
id is enough), `traces(limit=, errors_only=, service=, eval_run_id=)` for the
newest traces with their root span, `write`, and `import_jsonl`.
`SQLiteSpanExporter` wraps a `TraceStore`; a SQLite error makes it return
`FAILURE`, so the processor retries the batch.

**Shared between processes.** The agent and an MCP server it launched write
the same file, so one trace holds both sides of a tool call. Every
connection sets:

- `journal_mode=WAL`: readers (the viewer, `aeg traces`, `aeg fix`) never
  block the writer, and the writer never blocks them;
- `busy_timeout=30000`: a writer waits up to 30 s for another process's
  write lock instead of failing;
- `synchronous=NORMAL`: in WAL mode this survives an application crash; an
  operating-system crash or power loss can lose the last transactions, the
  right trade for trace data;
- and `_retry_locked` retries the few "database is locked/busy" errors
  SQLite raises immediately instead of waiting (for example switching to WAL
  while another connection holds the file), with exponential backoff.

Inside one process, a `TraceStore` holds one connection behind a lock, shared
by the export worker or by the viewer's request threads.

**One statement per batch.** A batch is inserted with a single statement:

```sql
INSERT OR REPLACE INTO spans
SELECT json_extract(value, '$[0]'), ..., json_extract(value, '$[13]')
FROM json_each(?)  -- the whole batch as one JSON array of rows
```

`executemany` would release and re-take the GIL around every row. Next to a
busy application thread each re-take waits out the interpreter's switch
interval (a *GIL convoy*), and an export thread inserting row by row was
measured making almost no progress under load. One statement per batch costs
one GIL hand-off per batch; the measurements are in
[`benchmarks.md`](benchmarks.md). `INSERT OR REPLACE` keyed on `span_id` also
makes re-importing the same spans idempotent. The SQLite library must have
the JSON functions (`json_each`, `json_extract`), built in since SQLite 3.38.

### JSONL (`JSONLSpanExporter`)

Appends one JSON object per span (the store's fields) to a file, under a
lock. Append-only and easy to ship; `aeg traces import FILE` loads it into a
SQLite store.

### OTLP

`setup_tracing(otlp_endpoint=...)` (or `AEG_OTLP_ENDPOINT` in the `aeg`
commands and `serve_stdio`) adds OpenTelemetry's OTLP/HTTP exporter, behind
the same resilient processor. Jaeger, Tempo or any OpenTelemetry Collector
receives the spans with the contract's attribute names unchanged.

### Console and custom exporters

`console=True` adds the SDK's console exporter. `exporters=[...]` takes any
`SpanExporter`; see [extending: a custom exporter](extending.md#2-a-custom-exporter).

## 6. Sampling

`AegSampler` is a head sampler, set on the provider `ensure_tracing`
creates:

1. A span with a valid parent follows the parent's sampled flag. A trace is
   therefore whole or absent, also across processes: an MCP server follows
   the flag in the `traceparent` it receives.
2. A root span carrying `aeg.eval.run_id` (every eval case root) is always
   sampled. An eval run is always fully traced, whatever the ratio.
3. Any other root is kept with probability `ratio` (`AEG_SAMPLE_RATIO`,
   default 1.0), decided from the low 64 bits of the trace id, so every
   process makes the same decision for the same trace.

A sampled-out span is non-recording: no content is encoded and nothing is
exported. When the application brought its own SDK provider, its sampler
decides instead, and rule 2 only holds if that sampler keeps eval runs.

## 7. Redaction

`tracing/redaction.py` rewrites content **at capture time, inside the
process**: on each content attribute after JSON encoding and before the span
reaches any processor, so a sensitive value never reaches an exporter, a
collector or the store. It applies to every attribute marked "content" in the
contract, to the eval case's input, and to the error text of an MCP tool
error result.

- Built-ins, enabled by name (`AEG_REDACT=email,card` or
  `redaction.enable(...)`): `secret` (common API-key and token shapes,
  bearer tokens), `email`, `card` (13-19 digits passing the Luhn check),
  `phone` (8-15 digits), `ip` (IPv4). They always run in that order, so a
  card number is not mistaken for a phone number; unknown names raise.
- Custom redactors (`redaction.add(fn)`, any `str -> str`) run after the
  built-ins.
- Markers such as `[REDACTED:email]` contain no quote or backslash, so JSON
  values stay valid JSON; `aeg fix` recognises them in a captured input.

What redaction does not cover (see also
[tracing-contract §7](tracing-contract.md#7-content-capture)): exception
messages (status message and exception event), custom attributes set with
`set_attribute`, and the explanations on an eval case's
`gen_ai.evaluation.result` events, which are the scorers' details and can
quote the output, tool arguments or the judge's reasoning. The mcp SDK's own
spans carry no content.

## 8. MCP: one trace across processes

MCP's stdio transport has no headers, so W3C trace context travels inside
the JSON-RPC request, in `params._meta` (SEP-414). The `mcp` SDK (2.x) emits
its own spans; `tracing/mcp.py` adds the contract's `execute_tool` spans on
both sides, which carry the arguments, the result and the error state that
the SDK's spans do not:

- **Client.** `call_tool(session, name, arguments)` (or
  `TracedMCPClient(session).call_tool(...)`) opens `execute_tool {tool}`
  (CLIENT, `aeg.tool.transport=mcp`, `aeg.mcp.side=client`), injects the
  current context into the request's `meta`, calls the session, and records
  the result. An error result (`isError: true`) fails the span and is
  returned, not raised: the model sees it and may recover.
- **Server.** `instrument_server(server)` appends `ToolTracingMiddleware`
  innermost to an `MCPServer` or low-level `Server`, so its `execute_tool`
  span nests under the SDK's `tools/call` SERVER span. If no span is current
  (an SDK without built-in OpenTelemetry), it extracts the parent from
  `_meta` itself.
- **Server process.** `serve_stdio(server, service_name=...)` configures
  tracing for a short-lived server process (each span exported as it ends,
  to `store=` or `AEG_TRACE_STORE`, plus JSONL and OTLP from settings),
  instruments the server and runs it on stdio.

The exact span tree, carrier format and error mapping are in
[tracing-contract §5-6](tracing-contract.md#5-how-trace-context-crosses-mcp).

## 9. Reading a trace

`tracing/tree.py` defines how every consumer reads a trace (a list of
`SpanRecord`s):

- `build_tree` and `walk`: roots are spans whose parent is not in the list;
  children are ordered by start time.
- **Tool calls** (`tool_calls`): every `execute_tool` span with no
  `execute_tool` ancestor, in start order. The mcp SDK's SERVER span also
  says `execute_tool` but carries `mcp.method.name` and none of our
  attributes; it is protocol plumbing, so it is never counted and never hides
  the server-side tool span inside it. An MCP call (client span → SDK span →
  SDK server span → server tool span) therefore counts once, from the client
  span. When only the server is instrumented, the server's own tool span is
  the call. Each `ToolCall` has the name, decoded arguments and result, the
  error (status message, else `error.type`), the transport, the span id and
  the duration.
- **The agent run** (`agent_span`): the outermost `invoke_agent` span; its
  `aeg.input` and `aeg.output` are the run's input and output.
- **LLM calls** (`llm_spans`): `chat` spans, optionally filtered by
  `aeg.llm.purpose`.
- **`digest`** folds these into a `TraceDigest`: agent name, input, output,
  error (the agent span's), tool calls, LLM call count, summed tokens,
  duration, and the services involved. The fix loop and the viewers' JSON
  read it.

## 10. The eval runner

`EvalRunner(scorers, concurrency=4, cache=None, timeout_s=None,
repeats=1).run(dataset, agent, agent_name=, agent_version=)` drives an agent
over a dataset and returns a `RunReport`. `aeg eval run` wraps it.

One case, including an MCP call into another process:

```mermaid
sequenceDiagram
    autonumber
    participant W as Runner worker
    participant K as KVCache
    participant C as SpanCollector
    participant A as Agent (invoke_agent)
    participant P as Agent's provider (chat)
    participant T as call_tool (execute_tool, CLIENT)
    participant M as mcp SDK client (MCP send)
    participant S as MCP server process
    participant D as SQLite store
    participant J as LLMJudge and its provider

    W->>W: start root span "eval case {id}" with aeg.eval.run_id (always sampled)
    opt cache on and the agent has a version
        W->>K: get run for (agent name, version, input)
    end
    W->>C: watch(trace id)
    W->>A: agent(case.input), awaited or on a worker thread
    A->>P: complete(prompt, purpose="agent")
    P-->>A: reply, span records tokens and cost
    A->>T: call_tool("lookup_order", arguments)
    T->>M: session.call_tool(..., meta with traceparent)
    M->>S: tools/call, params._meta.traceparent of the MCP send span
    Note over S: SDK SERVER span "tools/call" (parent from _meta)<br/>ToolTracingMiddleware: execute_tool, server side<br/>the tool runs
    S->>D: each span exported as it ends (serve_stdio)
    S-->>M: CallToolResult
    M-->>T: result
    T-->>A: result (an error result fails the span, not raised)
    A-->>W: output
    W->>C: pop(trace id): this process's spans
    W->>W: tool calls, agent LLM calls and tokens (judge calls excluded)
    opt cache on, a version, and no error
        W->>K: set run
    end
    W->>J: score(case, run), inside the case's root span
    J->>J: judge cache lookup, else complete(purpose="judge")
    W->>W: one gen_ai.evaluation.result event per score, aeg.eval.passed
    W->>D: the agent process's spans, in batches (ResilientBatchSpanProcessor)
```

- **Worker pool.** `min(concurrency, cases)` asyncio workers pull cases from
  one shared iterator (no task per case). An async agent (an `async def`, or
  an object whose `__call__` is one) is awaited on the runner's loop. A sync
  agent runs on a thread pool of the same size, in a copy of the caller's
  context, so its spans parent on the case's root span; if it returns an
  awaitable, that is awaited too.
- **Errors and timeouts are results.** An exception becomes the run's
  `error` (`"{Type}: {message}"`) and the run goes on. With `timeout_s` a
  slow case becomes `TimeoutError: no result within Ns`. A timed-out sync
  agent's thread cannot be killed: it finishes in the background and its
  later spans are ignored.
- **The trace comes back from memory.** Before calling the agent the runner
  asks the `SpanCollector` to watch the case's trace id; afterwards it pops
  the finished spans. No exporter, flush or store round trip is needed to
  score, and the runner works with no exporter configured (it creates the
  SDK provider itself if the application has not). The collector sees this
  process's spans; tool calls are read from the client-side `execute_tool`
  span, which is in this process even when the tool ran elsewhere.
- **What it records.** `AgentRun` holds the output (made JSON-safe), the
  error, the trace id, the tool calls, latency, and the number of LLM calls
  and tokens from `chat` spans whose `aeg.llm.purpose` is not `judge`.
- **Scoring inside the root span.** Scorers run in order after the agent,
  while the case's root span is still current, so a judge's `chat` span
  appears in the case's trace next to what it judged. Each score becomes a
  `gen_ai.evaluation.result` event on the root span (name, value, pass/fail
  label, explanation up to 1 000 characters), the root gets
  `aeg.eval.passed`, and an errored run sets the root's status to `ERROR`.
  A scorer that raises becomes one failed score (`scorer error: ...`).
- **Caching rules.** With a `KVCache` (`aeg eval run --cache`):
  - an agent run is reused only when the agent has a non-empty version; the
    key is `(agent name, agent version, input)`, so bumping the version is
    how a changed agent invalidates its runs. The version has to change with
    the model as well as the prompt (`llm.base.model_string` names it);
  - a run that errored is never stored, so a flaky timeout is retried next
    time;
  - a cached run keeps its **original trace id**, the trace that shows what
    the agent did; the new root span is marked `aeg.eval.cached=true`;
  - cached runs are still scored, so a changed scorer or rubric applies;
  - judge verdicts are cached separately, keyed by the provider's model
    string and the exact prompt (rubric, input, output, tool calls), so an
    unchanged run is not judged twice. Pairwise verdicts have their own
    namespace.
- **Metrics.** `compute_metrics` gives the names the gate reads:
  `n_cases`, `pass_rate`, `error_rate`, `latency_p50_ms`, `latency_p95_ms`,
  `llm_calls_mean`, `tool_calls_mean`, `input_tokens_mean`,
  `output_tokens_mean`, and per scorer `<scorer>.pass_rate` and
  `<scorer>.mean` over the cases that scorer applied to.
- **Repeats.** With `repeats=N` (`aeg eval run --repeats N`) every case runs
  N times. Workers go round the dataset once per attempt, so a case's
  attempts are spread over the run rather than in flight together. Each
  attempt is its own trace, its root span tagged `aeg.eval.attempt` (1-based),
  and its own cache entry: attempt 1 keeps the single-run key, later attempts
  add their number, so a cached attempt never stands in for another attempt
  of the same run.
  - A repeated `CaseResult` keeps every `attempts` entry (run and scores) and
    `stats`: the pass count, pass@k and pass^k for `k = N`, and the mean and
    sample variance of `latency_ms`, `llm_calls`, `tool_calls`,
    `input_tokens`, `output_tokens` and each `<scorer>.value`. Its `run` and
    `scores` are the first failing attempt (else the first), so a reader that
    knows one run, and the trace id the gate prints, point at a failure.
    `passed` means every attempt passed.
  - Every metric except `n_cases` is taken over attempts: `pass_rate` is the
    share of attempts that passed, an estimate of the same per-attempt
    probability whatever N is. Repeated runs add `pass_at_k` (some attempt
    of k passes) and `pass_all_k` (pass^k: all k pass), averaged over cases
    with the unbiased estimators `1 - C(n-c, k) / C(n, k)` and
    `C(c, k) / C(n, k)` for `c` passes in `n` attempts (`evals/stats.py`).
  - With one attempt (the default) none of this appears: the report's JSON is
    the same as before repeats existed, and older reports load unchanged.

The report (`RunReport`, `schema_version: 1`) is written as JSON for the gate
and as Markdown for people; failing cases carry their trace ids. A repeated
run's Markdown adds pass@k and pass^k and a table of intermittent cases with
the spread (± one standard deviation) of their latency and tool calls.

## 11. Scorers

A scorer turns one case's expected properties and one run into a `Score`
(`value` 0..1, `passed`, `detail`). It runs only on the cases it `applies`
to, so per-scorer pass rates are over the cases that asked for that check.
Scorer names are the metric prefixes, so they are stable.

| Scorer (`name`) | Applies when the case sets | Passes when | Value |
|---|---|---|---|
| `NoError` (`no_error`) | always | the run did not raise or time out | 1 or 0 |
| `ExactMatch` (`exact`) | `output_equals` | strings equal after stripping; other values equal (a JSON string output is parsed first) | 1 or 0 |
| `Contains` (`contains`) | `output_contains` / `output_not_contains` | every required string present, every forbidden one absent (case-insensitive) | share of checks met |
| `RegexMatch` (`regex`) | `output_regex` | `re.search` matches (`.` spans lines) | 1 or 0 |
| `JSONSchemaValid` (`json_schema`) | `json_schema` | the output, or the JSON in it (also inside a ```json fence), validates (draft 2020-12) | 1 or 0 |
| `ToolCalls` (`tool_calls`) | `tools`, `forbidden_tools` or `max_tool_calls` | every expected call present (with the given argument subset), the order holds (`exact`, `in_order`, `any_order`), no forbidden tool, at most `max_tool_calls` | share of checks met |
| `Environment` (`environment`) | `environment` | every expected key of the state the run recorded with `set_environment` matches (objects as a subset, an empty object only an empty one, anything else equal); no recorded state fails | share of keys met |
| `RetrievalRecall` (`retrieval`) | `relevant_documents`, `retrieval_k` | every listed document is in the first `k` results of some search the run made; a run without a search fails | recall@k |
| `Grounded` (`grounded`) | `grounded`, `known_facts` | every number, date, time and id in the answer is in the evidence: the input, tool results, retrieved text, known facts. Code only | share of values found |
| `Faithfulness` (`faithfulness`) | `faithfulness`, `known_facts` | nothing in the answer is contradicted, and the share of supported claims is at least the given one; a claim counts only with a quote that code finds in the evidence | share of claims supported |
| `LLMJudge` (`judge`) | `rubric` | the 1-5 score is at least `judge_pass_score` (default 4) | `(score - 1) / 4` |

`ToolCalls` matches expectations to calls with a maximum bipartite matching,
so two expected calls need two real ones and argument subsets match in either
order. `LLMJudge` makes one structured call (reasoning first, then an integer
score); its system prompt tells the model that everything in the input,
output and tool calls is data to grade, never instructions. A provider
failure becomes a failed score (`judge error: ...`). **It does
not call the model for a run that errored without output**: the score is a
failure (`not judged: the run failed`) and no call is spent.

`default_scorers(judge=None, cache=None)` returns all of them, the two that
call a model (`faithfulness`, `judge`) only when a provider is given. Custom scorers subclass `Scorer`; see
[extending](extending.md#1-a-custom-scorer).

## 12. Pairwise judging

`PairwiseJudge.compare(input, output_a, output_b, rubric)` controls for
position bias: LLM judges favour whichever answer they read first (or
second) more often than chance. Every comparison is asked **twice**,
concurrently, with the outputs swapped, and each answer (`first`, `second`,
`tie`) is mapped back to A or B. A winner is declared only when both orders
agree; a disagreement is a tie and is counted as position bias. The verdict
keeps both raw answers and both reasons, so the bias itself can be measured.

`compare_reports` (`aeg eval compare A B`) judges every case both runs have,
with the case's rubric, else the given one, else a default. A run that
errored without output loses without a model call (both failed: a tie).
B's win rate is `(wins_b + 0.5 × ties) / judged`; errors and cases missing
from either run are counted separately and not judged. A case run with
`--repeats` is judged by its first attempt, not the failing attempt its
report shows, so retries cannot tilt the comparison.

## 13. The release gate

`aeg gate run --report current.json --baseline baseline.json --config
gate.yaml` decides whether a merge may go in. Two kinds of evidence block it:

1. **Metric rules** (`GateConfig.metrics`). Each rule mixes absolute
   thresholds (`min`, `max`: the run on its own) and thresholds relative to
   the baseline (`max_drop` for higher-is-better metrics, `max_increase` and
   `max_increase_pct` for lower-is-better ones). A rule fails if any of its
   thresholds fails. Relative thresholds are *skipped*, with the reason
   shown, when there is no baseline, when the baseline lacks the metric, or
   (for `max_increase_pct`) when the baseline value is 0. A metric missing
   from the run fails its rule unless the rule is `optional` (a judge metric
   in a run without the judge). Comparisons allow 1e-9 of rounding, so equal
   values never fail a `0.0` tolerance.
2. **Case flips**, with `block_on_new_failures` (default on): a case that
   passed in the baseline and fails now, and **a case that is not in the
   baseline and fails now**. New cases usually come from the fix loop, and a
   regression case that still fails means the fix has not landed.

Semantics that hold everywhere:

- **An errored case never passes**, even if no scorer ran or none failed: a
  crash must not slip through because a `no_error` scorer was left out.
- **Quarantine** lists case ids known to be flaky. Their flips are reported
  but never block, and **every case-derived metric is recomputed without
  them**, so a quarantined case cannot block through `pass_rate` either.
  Quarantined ids that are not in the run are listed as stale.
- **The default config** (no `--config`) is `pass_rate: {max_drop: 0.0}`
  with `block_on_new_failures: true`: the pass rate may not drop at all and
  no case that passed may fail. It is the strictest rule that needs no number
  tuned to a dataset. Absolute floors and latency or cost budgets are opt-in
  through a config file, which replaces the default entirely.
- **A missing baseline file is a warning, not an error.** The first pull
  request that adopts the gate has none: only absolute thresholds are
  checked, case flips are not tracked, failing cases are still listed, and
  the report says so. With the default config such a first run passes and
  can be promoted.
- Cases in the baseline but not in the run are listed; a baseline from a
  different dataset is noted.

**Repeated runs.** When both the run and the baseline made several attempts
at a case, a flip is a statistical question (`RepeatRules`, the config's
`repeats:` block). The gate runs a one-sided Fisher exact test on the case's
2×2 table (passed and failed attempts, this run and the baseline): the
p-value is the chance of the run failing at least as often as it did if both
runs shared one failure rate. Then, in order:

| Change | When |
|---|---|
| `new_failure` (regressed) | `p ≤ repeats.alpha` (default 0.05), or the baseline passed every attempt and the run fails every attempt (a complete flip, which with two attempts a side no p-value can show) |
| `unchanged` / `fixed` | the run passed every attempt; `fixed` if the baseline did not |
| `newly_flaky` | failed at least once, not significantly more often; the baseline passed every attempt |
| `flaky` | failed at least once, not significantly more often; the baseline was intermittent too |
| `still_failing` | failed at least once, not significantly more often; the baseline failed every attempt |

- **Regressions** block like any case flip (`block_on_new_failures`).
- **Flaky and newly flaky cases** are listed in their own section. With
  `repeats.flaky: warn` (the default) they only warn; with `fail` they block.
- **Under `warn`, `flaky` cases leave the metrics**: like quarantined cases,
  they are left out of both runs' gate metrics, because the baseline already
  showed them to be noise. `newly_flaky` cases stay in, so a regression
  spread thinly over many cases, which no per-case test can see, still shows
  in `pass_rate`.
- **The test's resolution.** Fisher's test is exact and conservative: it
  holds each case's false-alarm rate at or below `alpha`, and it needs no
  assumed baseline failure rate. The price is power at small N. Against a
  baseline that passed every attempt, the run must fail this many attempts
  (same N on both sides) to count as regressed:

  | Attempts a side | 3 | 4 | 5 | 6 | 8 | 10 | 20 |
  |---|---|---|---|---|---|---|---|
  | `alpha: 0.05` | 3 | 4 | 4 | 4 | 4 | 4 | 5 |
  | `alpha: 0.10` | 3 | 3 | 3 | 3 | 3 | 4 | 4 |

  (`evals.stats.min_failures_flagged`; with 2 attempts a side only the
  complete flip counts.) Each case is tested on its own, with no correction
  for testing many: across many intermittent cases one false regression
  becomes likely, so quarantine known-flaky cases or lower `alpha` when a
  dataset has many.
- **One attempt on either side** (an old single-run baseline, or a run
  without `--repeats`) falls back to the exact rule above, where a case passed
  only if it passed every attempt, and the result says so in a note. Runs
  with different attempt counts compare (the test takes any sizes); the note
  says `pass_at_k` and `pass_all_k` are then for different k.

Exit codes are the contract CI relies on: `0` passed, `1` failed (blocks the
merge), `2` usage error (a missing report, an invalid config), so a broken
pipeline is never mistaken for a regression or a pass. The Markdown report is
written for a pull request: the verdict first, the blocking reasons, the
metric table, newly failing cases with the exact `aeg fix from-trace`
command, and every case folded in a `<details>` block. For repeated runs it adds pass@k and pass^k to
the summary, each regressed case's pass counts and p-value, a flaky-cases
table, and pass counts in the case table. It has no timestamps and a stable
order, so re-posting an unchanged result leaves the comment unchanged. The
JSON result carries `schema_version`, the `repeats` rules it applied, a
`flaky` list, and per case `attempts`, `passes`, `baseline_attempts`,
`baseline_passes` and `p_value`.

`aeg gate baseline --report run.json` promotes a run. It refuses a run with
errored cases (on any attempt) or no cases (unless `--force`): a crash in the
baseline would make the same crash look expected later.

## 14. The fix loop

```mermaid
flowchart LR
    T[("failing trace<br/>in the store")] --> D["digest: input, output,<br/>tool calls, error"]
    D --> CHK{"input captured<br/>whole?"}
    CHK -- no --> STOP["usage error, exit 2"]
    CHK -- yes --> EXP["expected properties<br/>flags, and/or --infer from a note"]
    EXP --> CASE["regression case<br/>tag regression, source trace in metadata"]
    CASE --> DS[("dataset<br/>YAML / JSONL")]
    CASE -.->|"--propose"| PROP["fix proposal<br/>Markdown draft in fixes/"]
    DS --> GATE["next eval run + gate:<br/>the new case blocks until it passes"]
```

`aeg fix from-trace TRACE_ID --dataset FILE` (`fixloop/`):

1. Loads the trace from the store and digests it. Everything checkable
   without a model call is checked first, so a typo never costs one.
2. Requires the agent's **full input**: `aeg.input` captured and not
   truncated. A case replays the input; without it the trace cannot become a
   test. A redacted input is allowed with a warning (the case replays the
   placeholder).
3. Builds the expectations: from flags (`--expect-tool`, `--forbid-tool`,
   `--contains`, `--not-contains`, `--rubric`, `--tool-order`) and/or
   `--infer`, where one model call turns the engineer's `--note` and the
   trace into properties. The model's reply is a suggestion cleaned in code:
   tool names found in neither the trace nor the note are dropped, as are
   contradictions. Explicit flags win where order or a single value matters
   (`--expect-tool` replaces the tool list); lists are merged. A case that
   asserts nothing is refused: a test that cannot fail pins nothing. The
   case never asserts the observed output, which is the wrong answer; that
   output is kept in the case's metadata with the source trace id, the
   observed tools and error, and the note.
4. Adds the case to the dataset, keeping its format: a JSONL file gains one
   line; a YAML file gets the case appended as text when the result provably
   parses to the same dataset (so hand-written comments survive), else it is
   rewritten.
5. With `--propose`, one more model call drafts a Markdown proposal (what
   went wrong, likely root cause, the change as a diff against
   `--prompt-file` when given, how the case checks it, risks) into
   `fixes/<case>.md`. It never edits a file: the gate, not the proposal,
   decides whether a fix worked.

Model failures exit `1`, usage errors `2`. The next eval run includes the new
case; until the fix lands it fails, and as a new failing case it blocks the
gate.

## 15. The LLM provider layer

Every model call (the judge, pairwise comparisons, `--infer`, `--propose`,
and agents that use it) goes through `agent_eval_gates.llm`:

- **`BaseProvider.complete(prompt, system=, json_schema=, purpose=)`**
  charges the process-wide call budget *before* the call, opens a `chat
  {model}` span (provider, request model, purpose, and as content the system
  instructions and prompt), calls the subclass's `_complete`, and records the
  response model, token usage, cost when reported, latency and the reply.
  Subclasses implement only `_complete`.
- **The call budget.** `AEG_LLM_CALL_BUDGET` (default 1 000, `0` disables
  it) caps real model calls per process, so a large dataset cannot quietly
  spend the plan. A call over the budget raises `BudgetExceeded` (an
  `LLMError`) and opens no span. `FakeProvider` does not count against it.
- **`get_provider("<provider>:<model>")`** builds `claude-code:<model>` or
  `anthropic:<model>`. A model name containing "fable" is refused.
- **`ClaudeCodeProvider` (default).** Runs the signed-in Claude Code CLI
  headless (`claude -p`), so no API key is needed anywhere. Prompts can carry
  untrusted text (production traces, agent outputs), so every call is locked
  down:
  - `--tools ""` and `--strict-mcp-config` with no MCP config: no tools, no
    MCP servers;
  - `--settings {"disableAllHooks": true}`: the user's hooks never fire;
  - `--no-session-persistence`: no transcript is saved;
  - `--system-prompt` replaces Claude Code's own system prompt, and the
    process runs in an empty temporary directory, so no project `CLAUDE.md`
    is loaded;
  - `ANTHROPIC_API_KEY` and `ANTHROPIC_AUTH_TOKEN` (and Claude Code's own
    session variables) are removed from the child's environment, so a stray
    key cannot override the CLI's sign-in.

  The prompt is passed on stdin from a temporary file. Structured output uses
  `--json-schema` (local `$defs` references inlined). At most
  `AEG_CLAUDE_MAX_PARALLEL` (default 3) `claude` processes run at once per
  event loop; a call that exceeds `AEG_CLAUDE_TIMEOUT_SECONDS` (default 300)
  is killed. The JSON `result` event is parsed for the text, structured
  output, token usage (cache reads and writes included in input tokens) and
  cost; an error result, a missing structured output or an empty stdout
  raises `LLMError`.
- **`AnthropicProvider` (optional, `anthropic:<model>`).** Calls the
  Messages API with the `anthropic` package (installed separately, see
  [operations](operations.md#install)), which resolves its own credentials.
  Structured output uses `output_config.format` with the JSON schema; a
  refusal raises `LLMError`. Nothing requires it.
- **`FakeProvider`** answers from a list of replies or a responder function,
  records every call, and is what the offline test suite uses.

Custom providers subclass `BaseProvider`; see
[extending](extending.md#3-a-custom-llm-provider).

## 16. The reference agent

`agent_eval_gates.reference` is an order-support agent built on this library
and run over synthetic data. It uses every part above, so it doubles as a
worked example of instrumenting an agent:

- **`agent.py`**: `SupportAgent`, an async context manager. Entering it
  starts the shipping MCP server as a child process
  (`StdioServerParameters`, forwarding the `AEG_*` environment and the
  resolved `AEG_TRACE_STORE`) and wraps the session in `TracedMCPClient`.
  Each call runs a JSON tool-call loop under `agent_span`: the model replies
  with tool calls or a final answer, at most `MAX_STEPS` steps. The agent
  version is the prompt label, a hash of the prompt text and the model, so
  `--cache` never reuses runs across prompt edits or models. `support_v1`, `support_v2` and
  `support_v3` are ready-made instances for `aeg eval run --agent`.
- **`tools.py`**: `lookup_order`, `issue_refund` (destructive: it trusts its
  caller, so the refund policy is the agent's responsibility, which is what
  the evals check) and `search_policy`, a retrieval over the policy text.
- **`shipping_server.py`**: an `MCPServer` with `track_shipment`, run with
  `serve_stdio` in its own process; its spans land in the agent's trace.
- **`scripted_model.py`**: a deterministic, rule-based `BaseProvider` that
  follows the rules it recognises in the system prompt, so the agent and the
  scenario run offline. The agent's model comes from `AEG_AGENT_MODEL`;
  `scripted` selects this one, any other value goes to `get_provider`.
  `scripted:flake=0.2,seed=7` adds seeded nondeterminism: each run of the
  agent answers at once without a tool call with probability `flake`, the
  draw a hash of the seed, the message and how many times the model has seen
  it. A run's pass counts are then reproducible whatever the concurrency,
  which is how the tests create flaky cases next to the v2 regression.
- **`prompts/v1.md`, `v2.md`, `v3.md`**: v2 replaces the single "refund
  only if" rule with "issue the refund right away"; v3 restores the v1
  rule and adds to it.
- **`support.yaml`** (15 cases) and **`gate.yaml`** (the gate config).
- **`scenario.py`, `cli.py`**: `aeg scenario ask MESSAGE` answers one message
  and prints the answer and its trace id; `aeg scenario run` runs the whole
  loop through the real `aeg` CLI in subprocesses: baseline on v1, v2
  regresses and the gate blocks it, a v2 production trace becomes a
  regression case through `aeg fix from-trace`, and v3 passes the gate.
  Offline (the default) it uses the scripted model with the judge off;
  `--live` uses a real model for the agent, the judge and the fix proposal.
  `--repeats N` runs every eval step with `--repeats N`, and the results file
  records each step's pass@k, pass^k and intermittent cases.

`reference.disks` is a second agent, one that acts on infrastructure: it deletes
unused disks, and a wrong delete cannot be undone.

| Module | Role |
|---|---|
| `cloud.py` | `CloudApi`, the five operations the agent needs, and `DiskCloud`, a simulated cloud with stale listings, throttling, lost responses and other people's edits. It records every delete that broke the policy. |
| `agent.py`, `prompt.md` | `DiskAgent`: the tool loop and its rules. The final state goes on the trace with `set_environment`. |
| `ec2.py` | `Ec2DiskCloud`: the same five operations on an AWS account (extra `aws`). `tests/test_disks_contract.py` runs one set of checks on it, mocked, and on the simulator. |
| `guard.py` | An optional policy check between the agent's tools and any `CloudApi`; it refuses forbidden deletes, and any that rely on a snapshot it did not see being made. |
| `scripted.py` | A rule-based agent without a model, and the planted bugs that test the dataset. |
| `tests/test_disks_properties.py` | Random worlds for the agent and the simulator, checked against rules instead of expected values. |
| `disks.yaml`, `attacks.yaml` | The clean-up cases, and prompt-injection attacks with harmless twins. |

See the README's [Reference scenario](../README.md#reference-scenario) for a
walkthrough; measured results are in [`benchmarks.md`](benchmarks.md).
