# Operations

Installing, configuring and running agent-eval-gates: the settings, the
trace viewer, exporting to an OpenTelemetry collector, sampling and redaction
in production, the export pipeline's counters, store maintenance, the release
gate in CI, schema versions, and troubleshooting. How the pieces work inside
is in [`architecture.md`](architecture.md).

## Contents

- [Install](#install)
- [Commands](#commands)
- [Configuration reference](#configuration-reference)
- [The trace viewer](#the-trace-viewer)
- [Sending spans to an OTLP collector](#sending-spans-to-an-otlp-collector)
- [Sampling and redaction in production](#sampling-and-redaction-in-production)
- [Reading `export_stats()`](#reading-export_stats)
- [Maintaining the SQLite store](#maintaining-the-sqlite-store)
- [The release gate in CI](#the-release-gate-in-ci)
- [Schema versions and upgrades](#schema-versions-and-upgrades)
- [Troubleshooting](#troubleshooting)

## Install

agent-eval-gates needs Python 3.11 or newer.

```bash
uv add agent-eval-gates            # in a uv project
pip install agent-eval-gates       # or with pip
```

From a checkout (this also installs the development tools):

```bash
git clone https://github.com/himanshu22500/agent-eval-gates
cd agent-eval-gates
uv sync
uv run pytest -q                   # the offline suite: no network, model or secrets
```

**Model calls.** The LLM judge, pairwise comparisons and the fix loop's
`--infer` / `--propose` call a model through the provider set by
`AEG_JUDGE_MODEL` / `AEG_FIX_MODEL`. The default, `claude-code:<model>`, runs
the Claude Code CLI headless (`claude -p`) on the machine: install Claude Code
and run `claude` once to sign in. No API key is involved. Tracing, the
deterministic scorers, the gate and `aeg traces` make no model calls at all.

The optional API provider, `anthropic:<model>`, needs the `anthropic`
package (`pip install anthropic`, or the package's `anthropic` extra where
your version defines it) and credentials: `ant auth login` on a workstation,
or `ANTHROPIC_API_KEY` (for example from a CI secret).

## Commands

| Command | What it does | Exit codes |
|---|---|---|
| `aeg traces list [--limit N] [--errors]` | The newest traces, one line each. | 0; 1 if the store is missing |
| `aeg traces show TRACE_ID [--json]` | One trace as a span tree, or spans + digest as JSON. A unique prefix of the id works. | 0; 1 if the store or trace is missing |
| `aeg traces serve [--host] [--port] [--api-key] [--insecure]` | The web viewer (below). | 1 if refused |
| `aeg traces import FILE.jsonl` | Load spans written by the JSONL exporter into the store. | 0; 1 on a bad file |
| `aeg eval run -d DATASET -a AGENT [-o runs/report.json]` | Run every case against an agent; write the JSON and Markdown report. Options: `--agent-version`, `--agent-name`, `-c/--concurrency`, `--cache`, `--judge-model`, `--no-judge`, `--store` (`''` disables the store), `--timeout`, `--markdown`, `--repeats N` (run every case N times; see [Flaky cases](#flaky-cases-repeated-runs)). | 0 even when cases fail; 2 on a usage error |
| `aeg eval compare A.json B.json -d DATASET` | Pairwise A/B judging of two runs, both orders asked. | 0; 2 on a usage error |
| `aeg review export --report R -d DATASET [--out review.csv]` | Write the judged cases a person should label, without the judge's verdict; `--sample N` clear passes are added at random. See [review](review.md). | 0; 2 on a usage error |
| `aeg review score --labels review.csv --report R [--min-kappa 0.6]` | Measure the judge against the labels; `--json` writes the full result. | 0 agrees enough, 1 does not or too few labels, 2 usage error |
| `aeg gate run --report R [--baseline B] [--config C]` | Gate a run against a baseline; `--markdown` writes the PR comment, `--json` the full result, `--dataset` goes into the printed fix commands. | 0 pass, 1 fail, 2 usage error |
| `aeg gate baseline --report R [--out evals/baseline.json]` | Promote a run to the baseline; refuses a run with errored cases or no cases unless `--force`. | 0; 1 if refused; 2 usage error |
| `aeg fix from-trace TRACE_ID --dataset FILE` | Turn a stored trace into a regression case; `--infer` and `--propose` call the fix model. | 0; 1 a model call failed; 2 usage error |
| `aeg scenario ask MESSAGE [--prompt v1] [--model M]` | Answer one message with the reference agent; print the answer and its trace id. | 0 |
| `aeg scenario run [--live] [--workdir] [--results FILE] [--repeats N]` | Run the reference scenario end to end (offline unless `--live`); `--results` writes timings and outcomes as JSON; `--repeats` runs each eval step with `--repeats N`. | 0; 1 if a step did not turn out as expected |

Every `traces` and `fix` command reads the store at `--store`, else
`AEG_TRACE_STORE`.

## Configuration reference

Settings come from environment variables with the `AEG_` prefix and from a
`.env` file in the working directory (see [`.env.example`](../.env.example)).
An environment variable wins over `.env`; a command-line flag wins over
both. Settings are read once per process.

| Variable | Default | Read by | Meaning |
|---|---|---|---|
| `AEG_JUDGE_MODEL` | `claude-code:claude-opus-5-5` | `aeg eval run`, `aeg eval compare` | The judge, as `<provider>:<model>`: `claude-code:<model>` or `anthropic:<model>`. Fable models are refused. |
| `AEG_FIX_MODEL` | `claude-code:claude-opus-5-5` | `aeg fix from-trace --infer / --propose` | The model that infers expectations and drafts fix proposals. |
| `AEG_AGENT_MODEL` | `claude-code:claude-opus-5-5` | the reference agent (`aeg scenario ask`, `aeg eval run --agent agent_eval_gates.reference.agent:support_v1`) | The reference agent's model; `scripted` selects the offline rule-based model, `scripted:flake=0.2,seed=7` the same with seeded flaky runs. Your own agents can read it as `get_settings().agent_model`. |
| `AEG_CLAUDE_BIN` | empty: `claude` on `PATH`, else `~/.local/bin/claude` | the `claude-code` provider | Path to the Claude Code CLI (environment or `.env`). |
| `AEG_CLAUDE_TIMEOUT_SECONDS` | `300` | the `claude-code` provider | Per-call timeout; a call over it is killed and raises `LLMError`. |
| `AEG_CLAUDE_MAX_PARALLEL` | `3` | the `claude-code` provider | At most this many `claude` processes at once per event loop (environment or `.env`). |
| `AEG_LLM_CALL_BUDGET` | `1000` | every provider except the scripted one | Hard cap on model calls per process; `0` disables it. |
| `AEG_TRACE_STORE` | `.aeg/traces.db` | `aeg eval run`, `aeg traces`, `aeg fix`, `serve_stdio` | The SQLite trace store. `setup_tracing()` does not read it: pass `store=`. |
| `AEG_TRACE_JSONL` | unset | `aeg eval run`, `serve_stdio` | Also append spans to this JSONL file. |
| `AEG_OTLP_ENDPOINT` | empty | `aeg eval run`, `serve_stdio` | Also export over OTLP/HTTP to this URL (the full traces URL, e.g. `http://localhost:4318/v1/traces`). |
| `AEG_CAPTURE_CONTENT` | `true` | `setup_tracing` (every entry point) | Record prompts, model output, tool arguments and results, agent input and output. The fix loop needs it. |
| `AEG_REDACT` | empty | `setup_tracing` | Built-in redactors to apply to captured content, comma-separated: `secret`, `email`, `card`, `phone`, `ip`. Unknown names are an error. |
| `AEG_SAMPLE_RATIO` | `1.0` | `setup_tracing` | Share of traces kept when the root span is not part of an eval run (0.0-1.0). Eval runs are always traced. |
| `AEG_EXPORT_QUEUE_SIZE` | `50000` | `setup_tracing` | Spans held per exporter while waiting for export; beyond it new spans are dropped and counted. |
| `AEG_EXPORT_BATCH_SIZE` | `2048` | `setup_tracing` | Spans per export call. |
| `AEG_EXPORT_DELAY_MS` | `250` | `setup_tracing` | Longest wait before a partial batch is exported. |
| `AEG_EXPORT_MAX_RETRIES` | `5` | `setup_tracing` | Retries of a failed batch (exponential backoff with jitter) before it is dropped and counted. |
| `AEG_VIEWER_API_KEY` | empty | `aeg traces serve` | API key required on every viewer route except `/healthz`. Required to bind a non-loopback address. |
| `AEG_CACHE_PATH` | `.aeg/cache.db` | `aeg eval run --cache`, `aeg eval compare --cache` | The SQLite cache of agent runs and judge verdicts. |
| `AEG_CONCURRENCY` | `4` | `aeg eval run`, `aeg eval compare` | Cases run (or compared) at once, unless `-c` is given. |

**Applications that call `setup_tracing()` themselves** get content capture,
the sample ratio, the redactors and the export settings from these variables.
Where spans go is explicit, so pass the destinations:

```python
from agent_eval_gates.config import get_settings
from agent_eval_gates.tracing import setup_tracing

settings = get_settings()
setup_tracing(
    "support-agent",  # service.name of this process
    store=settings.trace_store,
    jsonl=settings.trace_jsonl,
    otlp_endpoint=settings.otlp_endpoint or None,
)
```

`service.name` is set when the process's tracer provider is created, so the
first `setup_tracing` call in a process names it (`aeg eval run` uses the
agent's name). Call `flush_tracing()` before a short-lived process exits.

## The trace viewer

`aeg traces serve` serves a trace list and a span waterfall over the SQLite
store. The pages are server-rendered HTML with no JavaScript, sent with a
Content-Security-Policy that forbids scripts, and every value from the store
is HTML-escaped (span attributes hold untrusted prompts, tool arguments and
model output).

| Route | Returns |
|---|---|
| `GET /` | The newest traces (`?errors=1`, `?service=`, `?limit=` up to 500). |
| `GET /traces/{trace_id}` | The waterfall of one trace; a unique id prefix works. |
| `GET /api/traces` | The list as JSON. |
| `GET /api/traces/{trace_id}` | Every span of a trace plus its digest, as JSON. |
| `GET /healthz` | Liveness and a store check; never needs the key. |

### Locally

```bash
aeg traces serve                   # http://127.0.0.1:8811/, store from AEG_TRACE_STORE
aeg traces serve --store runs/traces.db --port 9000
```

On a loopback address (`127.0.0.1`, `::1`, `localhost`) no key is needed. The
viewer can run while agents write to the store. It refuses to start when the
store file does not exist.

### API key

Binding any other address requires a key: `--api-key KEY` or
`AEG_VIEWER_API_KEY` (or `--insecure` to opt out explicitly). With a key, every
route except `/healthz` (unknown paths included) answers `401` without it.

- **Scripts** send `Authorization: Bearer <key>` or `X-API-Key: <key>`.
- **Browsers** open `/?key=<key>` once. The viewer answers with a `303`
  redirect to the same URL without the key (so it does not stay in history or
  referrers) and sets the `aeg_viewer` cookie: `HttpOnly`, `SameSite=Strict`,
  valid for 7 days, and `Secure` when the request arrived over HTTPS. The
  cookie holds a token derived from the key with HMAC, not the key itself.
- **Rotating the key** invalidates every issued cookie, because the token is
  derived from the key.

Generate a key with, for example, `openssl rand -hex 32`. The key is never
echoed by `aeg traces serve`.

### Docker

The repository's [`Dockerfile`](../Dockerfile) builds an image whose
entry point is `aeg` and whose default command is
`traces serve --host 0.0.0.0 --port 8811`. It runs as uid/gid 10001, keeps
the store at `/data/traces.db` (`AEG_TRACE_STORE`) on a `/data` volume, and
has a `HEALTHCHECK` on `/healthz`. Because the viewer binds `0.0.0.0` inside
the container, the container exits at once unless `AEG_VIEWER_API_KEY` is
set:

```bash
docker build -t agent-eval-gates .
export AEG_VIEWER_API_KEY="$(openssl rand -hex 32)"
docker run -d -p 127.0.0.1:8811:8811 \
  -e AEG_VIEWER_API_KEY \
  -v aeg-data:/data \
  agent-eval-gates
```

- **A named volume** (as above) starts with the empty store the image ships.
- **A bind mount** of a host directory must already hold a `traces.db`, and
  uid 10001 needs write access to the directory: SQLite creates the `-wal`
  and `-shm` files next to the database (see
  [store maintenance](#maintaining-the-sqlite-store)). Mount the directory,
  not the `.db` file alone, and keep it on a local disk of the host whose
  processes write the store.
- Other commands run in the same image:
  `docker run --rm -v aeg-data:/data agent-eval-gates traces list`.
- The image's health check targets port 8811; overriding `--port` in the
  command means overriding the health check too.

### Health probes

`GET /healthz` opens a fresh read-only connection and queries the store. It
returns `200 {"status": "ok", "version": "...", "store": "ok"}`, or `503`
with `"status": "error"` when the store cannot be read. It never needs the
key, so it suits load-balancer and orchestrator probes:

```yaml
livenessProbe:
  httpGet: {path: /healthz, port: 8811}
readinessProbe:
  httpGet: {path: /healthz, port: 8811}
```

### Behind a TLS reverse proxy

The viewer speaks plain HTTP; put TLS in front of it. Keep it bound to
loopback on the proxy's host and **still set an API key**: the loopback
check only guards the bind address, and the proxy makes the viewer public.

```nginx
server {
    listen 443 ssl;
    server_name traces.example.com;
    ssl_certificate     /etc/ssl/certs/traces.pem;
    ssl_certificate_key /etc/ssl/private/traces.key;

    location / {
        proxy_pass http://127.0.0.1:8811;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
```

The viewer runs on uvicorn, which trusts `X-Forwarded-Proto` only from the
addresses in `FORWARDED_ALLOW_IPS` (loopback by default). With the proxy on
the same host the browser cookie is then marked `Secure`. When the proxy runs
elsewhere (another container), set `FORWARDED_ALLOW_IPS` to its address.

## Sending spans to an OTLP collector

Any backend that accepts OTLP over HTTP receives the spans with the contract's
attribute names unchanged: Jaeger, Grafana Tempo, or an OpenTelemetry
Collector in front of anything else.

```bash
# The aeg commands and serve_stdio:
export AEG_OTLP_ENDPOINT=http://localhost:4318/v1/traces
aeg eval run -d evals/support.yaml -a my_agent:agent
```

In an application, pass `otlp_endpoint=` to `setup_tracing` (above). The
value is the full traces URL, including `/v1/traces`. The exporter is
OpenTelemetry's OTLP/HTTP exporter, so its standard variables apply for what
`setup_tracing` does not set: `OTEL_EXPORTER_OTLP_TRACES_HEADERS` (or
`OTEL_EXPORTER_OTLP_HEADERS`) for authentication headers, `..._TIMEOUT`,
`..._COMPRESSION` and the certificate variables. `OTEL_EXPORTER_OTLP_ENDPOINT`
alone does not turn OTLP on; only an endpoint passed to `setup_tracing` (or
`AEG_OTLP_ENDPOINT`) does. For full control, construct the exporter yourself
and pass it in `exporters=[...]`.

OTLP and the local store can run side by side; each exporter has its own
queue, so a slow collector never delays the store. To send to the collector
only, leave the store out (`aeg eval run --store ''`). Traces from an MCP
server process reach the collector when that process has `AEG_OTLP_ENDPOINT`
in its environment.

## Sampling and redaction in production

### Sampling

- `AEG_SAMPLE_RATIO` (or `setup_tracing(sample_ratio=)`) keeps that share of
  traces whose root is not an eval case. The decision is made from the trace
  id when the root span starts and every child, in every process, follows
  it: a trace is kept whole or not at all.
- It is **head** sampling: a trace that later fails is dropped if its root
  was not sampled, and the fix loop cannot turn it into a test. Keep the
  ratio at 1.0 where failures are rare and valuable, and lower it where span
  volume, not failure analysis, is the constraint.
- Eval runs are always fully traced, whatever the ratio.
- If your application installed its own SDK tracer provider before
  agent-eval-gates did, that provider's sampler decides instead of
  `AegSampler`, eval runs included.

### Redaction and content capture

- Content capture is on by default because the fix loop needs the agent's
  input, and trajectory scoring of argument values needs tool arguments.
  Turn it off (`AEG_CAPTURE_CONTENT=false`) in processes whose content may
  not be stored at all; structure, timings, token counts and errors are
  still traced.
- With capture on, enable the built-in redactors that fit your data, for
  example `AEG_REDACT=secret,email,card`. `phone` and `ip` can also match
  ordinary numbers (long numeric ids, dotted version strings); enable them
  where those values matter more than the false positives.
- Add redactors for your own identifiers with `redaction.add(fn)`; see
  [extending: a custom redactor](extending.md#4-a-custom-redactor).
  Redaction runs inside the process before export, so the store, the
  collector and the viewer only ever see redacted text.
- Not covered by capture or redaction: exception messages (recorded as the
  span's status message and exception event; redact them where you raise),
  attributes you set yourself with `set_attribute`, and eval score
  explanations, which quote output and tool arguments.
- Content attributes are cut to 16 000 characters
  (`tracing.CONFIG.max_attribute_chars`). An agent input longer than that
  cannot be replayed by `aeg fix`; raise the limit in code if your inputs are
  longer.
- The viewer shows whatever the store holds: give it an API key and TLS.

## Reading `export_stats()`

```python
from agent_eval_gates.tracing.sdk import export_stats

stats = export_stats()
# {'received': ..., 'exported': ..., 'dropped_queue_full': ...,
#  'dropped_export_failed': ..., 'retries': ..., 'batches': ...}
```

The counters are totals over every batching exporter in the process, since
it started or since the last `reset_tracing()`. Each exporter has its own
queue and counters, so a span sent to two exporters counts twice. Exporters
added with `batch=False` export synchronously and are not counted.

| Counter | Meaning |
|---|---|
| `received` | Spans accepted into an exporter's queue. |
| `exported` | Spans the exporter confirmed. |
| `batches` | Successful export calls. |
| `retries` | Export attempts repeated after a failure or an exception. |
| `dropped_queue_full` | Spans rejected because the queue held `AEG_EXPORT_QUEUE_SIZE` spans. |
| `dropped_export_failed` | Spans in batches that still failed after `AEG_EXPORT_MAX_RETRIES` retries (or failed during shutdown). |

`received - exported - dropped_export_failed` spans are still queued or in
flight. What a non-zero drop counter means:

- **`dropped_queue_full`**: the exporter fell behind the application for
  longer than the queue covers, usually because it was slow or down and
  retrying. Check the exporter first. Then raise `AEG_EXPORT_QUEUE_SIZE`
  (spans wait in memory), raise `AEG_EXPORT_BATCH_SIZE` so each call carries
  more, or sample. A warning is logged the first time it happens.
- **`dropped_export_failed`**: the destination rejected or never answered a
  batch through every retry: an unreachable collector, a full disk, a
  rejected payload. The logger `agent_eval_gates.tracing.export` records each
  dropped batch and every exporter exception.
- **`retries` rising with no drops**: transient failures that the backoff
  absorbed.

Drops never affect the application: nothing blocks and nothing raises. They
mean missing spans, so a trace can be incomplete. Publish the counters to
your metrics system if traces matter operationally.

## Maintaining the SQLite store

**Files.** A store at `.aeg/traces.db` is three files in WAL mode:
`traces.db`, `traces.db-wal` and `traces.db-shm`. Keep them together, on a
local disk: several processes on one host may write the same store, but
SQLite's WAL mode does not work across a network filesystem. Do not copy the
`.db` file alone while writers run; take a consistent copy instead:

```bash
sqlite3 .aeg/traces.db ".backup 'traces-backup.db'"
```

**Size.** Every span is a row with its attributes as JSON, content included
(each content attribute up to 16 000 characters). The store grows with span
volume and content size; nothing deletes old spans automatically, and there
is no `aeg traces prune` command. Lower growth with sampling, content
capture off where content is not needed, or retention.

**Retention.** Delete with plain SQL; `start_ns` is Unix time in nanoseconds
and is indexed. To delete whole traces that ended more than 30 days ago (so
no trace is left half-deleted):

```sql
DELETE FROM spans
WHERE trace_id IN (
    SELECT trace_id FROM spans
    GROUP BY trace_id
    HAVING MAX(end_ns) < CAST(strftime('%s', 'now', '-30 days') AS INTEGER) * 1000000000
);
VACUUM;
```

The simpler `DELETE FROM spans WHERE start_ns < ?` works too, but can split
a trace that straddles the cutoff. `DELETE` frees pages for reuse; `VACUUM`
returns the space to the file system. `VACUUM` rewrites the whole file, needs
free disk space about the size of the database, and holds the write lock
while it runs, so run it when no agent is writing (writers wait up to 30 s,
then their batches are retried and, at worst, counted as dropped).

**The WAL file** is checkpointed into the database automatically as it
grows. A reader that stays open for a long time can hold it back; to shrink
it explicitly:

```sql
PRAGMA wal_checkpoint(TRUNCATE);
```

**The eval cache** (`AEG_CACHE_PATH`, default `.aeg/cache.db`) is a separate
SQLite file with one table, `kv(namespace, key, value, created_at)`, in the
namespaces `run` (agent runs), `judge` and `pairwise` (verdicts). Deleting
the file, or rows from it, only costs re-running agents and judges:

```sql
DELETE FROM kv WHERE namespace = 'run';                        -- re-run agents
DELETE FROM kv WHERE created_at < '2026-11-01T00:00:00+00:00';  -- age out
```

## The release gate in CI

The repository ships a composite action, [`action.yml`](../action.yml), and a
workflow to copy, [`examples/github-action/eval-gate.yml`](../examples/github-action/eval-gate.yml),
with a commented gate config in [`examples/gate.yaml`](../examples/gate.yaml).
The workflow runs the evals itself (`aeg eval run`, which needs your agent
and its dependencies), then hands the report to the action:

```yaml
- name: Gate against the baseline
  uses: himanshu22500/agent-eval-gates@<tag or commit SHA>
  with:
    report: runs/current.json
    baseline: evals/baseline.json
    config: evals/gate.yaml
    dataset: evals/datasets/support.yaml
```

| Input | Default | Meaning |
|---|---|---|
| `report` | (required) | The eval run report (`aeg eval run --out`). |
| `baseline` | `""` | The baseline report. A missing file means only absolute thresholds are checked. |
| `config` | `""` | The gate config; empty uses the default (`pass_rate` may not drop, no case may break). |
| `dataset` | `""` | Dataset path printed in the report's `aeg fix from-trace` commands. |
| `comment` | `"true"` | Post or update a PR comment on `pull_request` events. |
| `python-version` | `"3.12"` | Python used to run agent-eval-gates. |
| `package` | `agent-eval-gates` | The pip spec it is installed from (pin it, e.g. `agent-eval-gates==0.1.0`, or a git URL). |
| `github-token` | `${{ github.token }}` | Token for the PR comment; needs `pull-requests: write`. |

| Output | Meaning |
|---|---|
| `passed` | `"true"` when the gate passed, else `"false"`. |
| `markdown-path` | Path of the Markdown report (the PR comment body). |
| `exit-code` | The gate's exit code: `0` pass, `1` regression, `2` usage error. |

What the action does: installs uv, runs `aeg gate run` from `package` (inputs
reach the shell only through environment variables, so a crafted input cannot
inject commands), appends the report to the job summary, edits its previous
PR comment or creates one (on a fork's read-only token it warns and goes on;
the job summary still has the report), and finally exits with the gate's
code. Make the job a required check and a regression cannot merge.

**The baseline** is a committed run report. Refresh it in the pull request
that changes expected behaviour: `aeg gate baseline --report
runs/current.json` (it refuses a run with errored cases unless `--force`),
then commit `evals/baseline.json`. The first pull request that adopts the gate
has no baseline yet; the gate then checks absolute thresholds only and says
so in the comment.

**The judge in CI.** The judge runs through the signed-in Claude Code CLI by
default, and a hosted CI runner has no sign-in. Choose one:

1. **Deterministic scorers only:** `aeg eval run ... --no-judge`. Contains,
   regex, JSON-schema and tool-call checks still gate the merge; mark judge
   rules `optional: true` so their absence is skipped, not failed.
2. **A self-hosted runner** with Claude Code installed and signed in: drop
   `--no-judge` and run the job there.
3. **The API provider:** `AEG_JUDGE_MODEL=anthropic:<model>`, the
   `anthropic` package installed in the environment that runs
   `aeg eval run`, and `ANTHROPIC_API_KEY` from a repository secret.

Your agent's own model calls need the same choice. Keep the trace store as a
build artifact (`AEG_TRACE_STORE=runs/traces.db` and upload it) so a failing
case can be pulled into `aeg fix from-trace --store runs/traces.db` locally.

### Flaky cases (repeated runs)

A live agent can pass a case on one run and fail it on the next. With one
attempt per case the gate cannot tell that noise from a regression, so the
choices are a strict gate that blocks on noise or a quarantine list. Repeats
let the gate measure it instead:

```bash
aeg eval run -d evals/support.yaml -a my_pkg.agent:support --repeats 5 -o runs/current.json
aeg gate baseline --report runs/current.json          # on main: the baseline needs repeats too
aeg gate run --report runs/current.json --baseline evals/baseline.json --config evals/gate.yaml
```

```yaml
# evals/gate.yaml
repeats:
  alpha: 0.05   # regressed when a one-sided Fisher exact test gives p <= alpha
  flaky: warn   # flaky cases: warn (report only) or fail (block the merge)
```

- A case **regresses** only when it fails significantly more often than in
  the baseline, or passed every attempt there and fails every attempt now.
  It blocks like any case that broke, with its pass counts and p-value.
- A case that failed some attempts without being significantly worse is
  **flaky** (the baseline was intermittent too) or **newly flaky** (the
  baseline passed every attempt). Both are listed in their own section of the
  PR comment; `repeats.flaky` decides whether they warn or block. Under
  `warn`, flaky cases are left out of both runs' gate metrics like
  quarantined ones; newly flaky cases are not, so a metric rule such as
  `pass_rate: {max_drop: 0.0}` still sees their lost passes. Give `pass_rate`
  a tolerance if a newly flaky case should not block on its own.
- **Choosing N.** More attempts resolve smaller changes: with 5 attempts a
  side and a clean baseline, a case must fail 4 of 5 to count as regressed at
  `alpha: 0.05` (3 at `0.10`); the full table is in
  [architecture](architecture.md#13-the-release-gate). Repeats multiply the
  model calls and the time of the eval step by N.
- **Mixed baselines.** If either the baseline or the run made one attempt
  per case, the gate uses the exact rule (a case passed only if it passed
  every attempt) and says so in a note. Older baselines therefore keep
  working; promote a repeated run to get the statistical rule.
- With `--cache`, each attempt has its own cache entry, so re-running the
  same command reuses all N attempts and never one attempt for another.

## Schema versions and upgrades

Every file format a release reads or writes carries a version, so a file
written for an incompatible release fails loudly instead of being misread:

| File | Field | Current | Rule |
|---|---|---|---|
| Dataset (YAML) | `schema_version` | 1 | Written by `Dataset.save`; absent means 1; any other value is refused. JSONL datasets have no header and are read as version 1. |
| Run report (JSON) | `schema_version` | 1 | Written by every run; a report with another version is refused (`aeg gate run` exits 2). |
| Gate config (YAML) | `version` | 1 | Absent means 1; the major number is compared (`1` and `1.2` are accepted); another major version is refused. |
| Gate result (JSON, `--json`) | `schema_version` | 1 | Written for tools that read the gate's result. |

Additive changes (a new optional field) keep the version: repeated runs add
`repeats`, `attempts` and `stats` to run reports (a single run's report is
written exactly as before), the `repeats:` block to the gate config, and
`flaky`, `repeats` and per-case attempt counts and p-values to the gate
result. A change that would make an older reader misread a file bumps it, and that release's notes say
how to move: usually re-run the evals to regenerate reports and the baseline,
and rewrite gate configs by hand. The trace store's table is created when
missing; spans written by any release are read by the current one, and there
is no migration step today.

## Troubleshooting

**`claude CLI not found at ...`.** The `claude-code` provider looks for
`AEG_CLAUDE_BIN`, then `claude` on `PATH`, then `~/.local/bin/claude`. Install
Claude Code or point `AEG_CLAUDE_BIN` at it (in the environment or `.env`).
In a judge run this shows as a failed `judge` score with
`judge error: LLMError: ...`; in `aeg fix` as exit code 1.

**Claude Code not signed in, or out of plan usage.** The CLI then answers
with an error result, reported as `claude error ...: <first line>` or
`claude exited N: <last stderr line>`. Run `claude` interactively to sign in
or to see the limit. To spend fewer calls: `--cache` (unchanged runs are not
re-judged), fewer rubric cases, `--no-judge`, or a lower
`AEG_CLAUDE_MAX_PARALLEL` to spread the calls out. `claude timed out after
Ns` means a call exceeded `AEG_CLAUDE_TIMEOUT_SECONDS`.

**`LLM call budget of N reached (raise AEG_LLM_CALL_BUDGET, or 0 to
disable)`.** The process made `AEG_LLM_CALL_BUDGET` model calls (default
1 000), counting the agent's calls through a provider and the judge's. Later
judge calls fail as scores (`judge error: BudgetExceeded: ...`) without
stopping the run. Raise the budget, or set `0` to disable it.

**A trace or span is missing from the store.**

- Sampled out: `AEG_SAMPLE_RATIO` below 1.0 drops whole traces outside eval
  runs (or your own tracer provider's sampler did).
- No destination: `setup_tracing()` without `store=` exports nothing to the
  store; `aeg eval run --store ''` disables it.
- Not flushed: a process that exits right after its work can lose the last
  queued batch. Call `flush_tracing()` (or `reset_tracing()`) before exit;
  short-lived processes can use `setup_tracing(batch=False)`.
- The MCP server side is missing: stdio MCP clients pass only a small, safe
  environment to the server process, so `AEG_TRACE_STORE` must be in the
  server's `env` (`StdioServerParameters(env=...)`) or passed as `store=` to
  `serve_stdio`.
- Dropped: check [`export_stats()`](#reading-export_stats) and the warnings
  of the `agent_eval_gates.tracing.export` logger.

**Spans exist but arguments, results or the input are missing.** Content
capture was off when they were recorded (`AEG_CAPTURE_CONTENT=false`, or
`setup_tracing(capture_content=False)`). `aeg fix` then refuses the trace
("has no captured agent input"); it also refuses an input that was truncated
at `max_attribute_chars`, and warns when the input holds redaction markers.

**`no trace store at ...`.** The read commands never create an empty store:
pass `--store`, set `AEG_TRACE_STORE`, or run something that writes spans
first. **`trace id prefix ... is ambiguous`**: give more characters of the id.

**The viewer answers 401.**

- The key differs from the one the server started with (`--api-key` wins over
  `AEG_VIEWER_API_KEY`), or the server was restarted with a new key, which
  invalidates existing cookies: open `/?key=<key>` again.
- `?key=` is accepted on `GET` and `HEAD` only.
- API clients must send the header on every request (`Authorization: Bearer
  <key>` or `X-API-Key: <key>`); the cookie is for browsers.
- `/healthz` never answers 401; a 503 there means the store cannot be read.

**`refusing to serve traces on <host> without an API key`.** A non-loopback
bind needs `--api-key` / `AEG_VIEWER_API_KEY` (or an explicit `--insecure`).

**`aeg gate run` exits 2.** The report, baseline or config could not be read
(missing, invalid, or an unsupported schema version); the message names the
file. A missing *baseline* file is not an error.
