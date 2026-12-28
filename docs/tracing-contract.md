# Tracing contract

This is the specification of the spans and attributes agent-eval-gates emits
and reads. Evals, release gates and the fix loop read agent behaviour from
traces, so anything that produces these spans can be evaluated, and anything
that reads them can rely on this document.

The source of truth for attribute names is
[`src/agent_eval_gates/tracing/conventions.py`](../src/agent_eval_gates/tracing/conventions.py);
this document must match it. Names follow the OpenTelemetry
[GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
(`gen_ai.*`) and the MCP semantic conventions (`mcp.*`, `jsonrpc.*`) wherever
one exists. Where none exists yet, the attribute lives under `aeg.*`. Both
upstream conventions are still in development status; if they rename an
attribute, `conventions.py` changes in one place and this document with it.

## 1. Span tree

One agent run is one trace. An MCP tool call adds two spans from the `mcp`
SDK and one from the server process, all in the same trace:

```
invoke_agent {agent}                     INTERNAL  agent run (root)
├── chat {model}                         CLIENT    one model call
├── retrieval {source}                   CLIENT    one retrieval
├── execute_tool {tool}                  INTERNAL  a local tool call
└── execute_tool {tool}                  CLIENT    an MCP tool call, client side   (ours)
    ├── MCP send tools/list              CLIENT    implicit, see 5.4               (mcp SDK)
    └── MCP send tools/call {tool}       CLIENT    the JSON-RPC request            (mcp SDK)
        └── tools/call {tool}            SERVER    in the server process           (mcp SDK)
            └── execute_tool {tool}      INTERNAL  the tool itself, server side    (ours)
```

Under the eval runner, each case gets its own root span and the agent run
nests under it:

```
eval case {case_id}                      INTERNAL  aeg.eval.* attributes, score events
└── invoke_agent {agent}                 INTERNAL  ...as above
```

Children are ordered by start time. Parentage is the only structure: a reader
must not assume a fixed depth (an agent may call another agent, a tool may
call a model).

## 2. Spans

| Span name | Kind | Emitted by | Always carries | Carries when known |
|---|---|---|---|---|
| `invoke_agent {agent}` | INTERNAL | `agent_span`, `@agent` | `gen_ai.operation.name=invoke_agent`, `gen_ai.agent.name` | `gen_ai.agent.id`, `gen_ai.agent.version`, `gen_ai.conversation.id`; content: `aeg.input`, `aeg.output` |
| `chat {model}` | CLIENT | `llm_span`, every `agent_eval_gates.llm` provider | `gen_ai.operation.name=chat`, `gen_ai.provider.name`, `gen_ai.request.model` | `gen_ai.response.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `aeg.usage.cost_usd`, `aeg.llm.purpose`; content: `gen_ai.system_instructions`, `gen_ai.input.messages`, `gen_ai.output.messages` |
| `retrieval {source}` | CLIENT | `retrieval_span`, `@retrieval` | `gen_ai.operation.name=retrieval`, `gen_ai.data_source.id` | `aeg.retrieval.count`; content: `gen_ai.retrieval.query.text`, `gen_ai.retrieval.documents` |
| `execute_tool {tool}` (local) | INTERNAL | `tool_span`, `@tool` | `gen_ai.operation.name=execute_tool`, `gen_ai.tool.name`, `gen_ai.tool.type`, `aeg.tool.transport=local` | `gen_ai.tool.description`, `gen_ai.tool.call.id`; content: `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` |
| `execute_tool {tool}` (MCP client) | CLIENT | `tracing.mcp.call_tool`, `TracedMCPClient` | as local, but `aeg.tool.transport=mcp`; plus `aeg.mcp.side=client`, `mcp.method.name=tools/call` | `aeg.mcp.server.name`, `mcp.protocol.version`, `gen_ai.tool.call.id` |
| `MCP send {method} [{name}]` | CLIENT | mcp SDK (`JSONRPCDispatcher`) | `mcp.method.name`, `jsonrpc.request.id` | on a JSON-RPC error: `error.type`, `rpc.response.status_code` |
| `{method} [{name}]` | SERVER | mcp SDK (`OpenTelemetryMiddleware`, on by default in mcp 2.x) | `mcp.method.name`, `mcp.protocol.version` | `jsonrpc.request.id` (requests); for `tools/call`: `gen_ai.operation.name=execute_tool`, `gen_ai.tool.name`; on failure: `error.type` |
| `execute_tool {tool}` (MCP server) | INTERNAL | `tracing.mcp.ToolTracingMiddleware` (`instrument_server`, `serve_stdio`) | as local, but `aeg.tool.transport=mcp`; plus `aeg.mcp.side=server`, `mcp.method.name=tools/call` | `aeg.mcp.server.name`, `jsonrpc.request.id` |
| `eval case {case_id}` | INTERNAL | the eval runner | `aeg.eval.run_id`, `aeg.eval.case_id`, `aeg.eval.dataset` | `aeg.eval.passed` (once scored), `aeg.eval.cached`, `aeg.eval.attempt` (with `--repeats`); content: `aeg.input`; one `gen_ai.evaluation.result` event per score |

Status: a span is `ERROR` when its operation failed (section 6); otherwise
`UNSET`. Status messages are cut to 500 characters.

The resource attribute `service.name` identifies the process (for example
`support-agent` and `orders-mcp`); the store keeps it per span as `service`.

## 3. Attributes

"Standard" means the name comes from an OpenTelemetry semantic convention;
"custom" means it is ours (`aeg.*`). "Content" marks attributes governed by
the content-capture switch (section 7). JSON-valued attributes are strings
holding JSON.

### 3.1 `gen_ai.*` (standard)

| Attribute | Constant | Carried by | Type | Example |
|---|---|---|---|---|
| `gen_ai.operation.name` | `OPERATION` | every contract span; the SDK's `tools/call` SERVER span | string | `invoke_agent`, `chat`, `execute_tool`, `retrieval` |
| `gen_ai.provider.name` | `PROVIDER` | `chat` | string | `anthropic` |
| `gen_ai.request.model` | `REQUEST_MODEL` | `chat` | string | `claude-opus-5-5` |
| `gen_ai.response.model` | `RESPONSE_MODEL` | `chat` | string | `claude-opus-5-5` |
| `gen_ai.usage.input_tokens` | `USAGE_INPUT_TOKENS` | `chat` | int | `1200` |
| `gen_ai.usage.output_tokens` | `USAGE_OUTPUT_TOKENS` | `chat` | int | `85` |
| `gen_ai.agent.name` | `AGENT_NAME` | `invoke_agent` | string | `support` |
| `gen_ai.agent.id` | `AGENT_ID` | `invoke_agent` | string | `support-prod-eu` |
| `gen_ai.agent.version` | `AGENT_VERSION` | `invoke_agent` | string | `v3` |
| `gen_ai.conversation.id` | `CONVERSATION_ID` | `invoke_agent` | string | `conv-42` |
| `gen_ai.system_instructions` | `SYSTEM_INSTRUCTIONS` | `chat` (content) | JSON | `[{"type":"text","content":"Be brief."}]` |
| `gen_ai.input.messages` | `INPUT_MESSAGES` | `chat` (content) | JSON | `[{"role":"user","parts":[{"type":"text","content":"Where is A1?"}]}]` |
| `gen_ai.output.messages` | `OUTPUT_MESSAGES` | `chat` (content) | JSON | `[{"role":"assistant","parts":[{"type":"text","content":"It shipped."}],"finish_reason":"stop"}]` |
| `gen_ai.tool.name` | `TOOL_NAME` | `execute_tool` (all three); SDK `tools/call` SERVER span | string | `lookup_order` |
| `gen_ai.tool.type` | `TOOL_TYPE` | `execute_tool` (ours) | string | `function` |
| `gen_ai.tool.description` | `TOOL_DESCRIPTION` | `execute_tool` (local; `@tool` uses the docstring's first line) | string | `Look up an order.` |
| `gen_ai.tool.call.id` | `TOOL_CALL_ID` | `execute_tool` (local, MCP client) | string | `toolu_01A09q90qw` |
| `gen_ai.tool.call.arguments` | `TOOL_CALL_ARGUMENTS` | `execute_tool` (ours, content) | JSON object | `{"order_id":"A1"}` |
| `gen_ai.tool.call.result` | `TOOL_CALL_RESULT` | `execute_tool` (ours, content) | JSON | `{"order_id":"A1","status":"shipped"}` |
| `gen_ai.retrieval.query.text` | `RETRIEVAL_QUERY` | `retrieval` (content) | string | `refund policy` |
| `gen_ai.retrieval.documents` | `RETRIEVAL_DOCUMENTS` | `retrieval` (content) | JSON | `[{"id":"refunds","score":0.91}]` |
| `gen_ai.data_source.id` | `DATA_SOURCE_ID` | `retrieval` | string | `kb` |
| `gen_ai.evaluation.result` | `EVALUATION_RESULT_EVENT` | event name on `eval case` | event | one event per score |
| `gen_ai.evaluation.name` | `EVALUATION_NAME` | `gen_ai.evaluation.result` event | string | `tool_calls` |
| `gen_ai.evaluation.score.value` | `EVALUATION_SCORE_VALUE` | `gen_ai.evaluation.result` event | float | `1.0` |
| `gen_ai.evaluation.score.label` | `EVALUATION_SCORE_LABEL` | `gen_ai.evaluation.result` event | string | `pass`, `fail` |
| `gen_ai.evaluation.explanation` | `EVALUATION_EXPLANATION` | `gen_ai.evaluation.result` event | string (≤1000 chars) | `expected lookup_order(A1)` |

An MCP tool call's result is recorded as the result's `structuredContent`
when present, else its content blocks joined by newlines, with non-text
blocks written as `[type]` (for example `[image]`).

### 3.2 `mcp.*`, `jsonrpc.*`, `error.*`, `service.*` (standard)

| Attribute | Constant | Carried by | Type | Example |
|---|---|---|---|---|
| `mcp.method.name` | `MCP_METHOD` | SDK `MCP send` and SERVER spans; our MCP `execute_tool` spans (both sides) | string | `tools/call` |
| `mcp.session.id` | `MCP_SESSION_ID` | reserved; not emitted today (stdio has no session id) | string | |
| `mcp.protocol.version` | `MCP_PROTOCOL_VERSION` | SDK SERVER spans; our MCP client span when the session knows the negotiated version | string | `2025-11-25` |
| `jsonrpc.request.id` | `JSONRPC_REQUEST_ID` | SDK `MCP send` and SERVER spans; our MCP server span | string | `"2"` |
| `error.type` | `ERROR_TYPE` | any failed span (section 6) | string | `tool_error`, `ConnectionError`, `-32602` |
| `service.name` | `SERVICE_NAME` | resource attribute of every span (not a span attribute) | string | `support-agent` |

### 3.3 `aeg.*` (custom)

| Attribute | Constant | Carried by | Type | Example |
|---|---|---|---|---|
| `aeg.input` | `AEG_INPUT` | `invoke_agent`, `eval case` (content) | JSON | `"Where is A1?"` |
| `aeg.output` | `AEG_OUTPUT` | `invoke_agent` (content) | JSON | `"It shipped on Monday."` |
| `aeg.environment` | `AEG_ENVIRONMENT` | `invoke_agent`, set with `span.set_environment(state)` (content) | JSON | `{"deleted": ["d1"]}` |
| `aeg.tool.transport` | `AEG_TOOL_TRANSPORT` | `execute_tool` (ours) | `local` \| `mcp` | `mcp` |
| `aeg.mcp.server.name` | `AEG_MCP_SERVER` | MCP `execute_tool` (both sides) | string | `orders` |
| `aeg.mcp.side` | `AEG_MCP_SIDE` | MCP `execute_tool` | `client` \| `server` | `client` |
| `aeg.llm.purpose` | `AEG_LLM_PURPOSE` | `chat` | string | `agent`, `judge`, `fix` |
| `aeg.usage.cost_usd` | `AEG_COST_USD` | `chat`, when the provider reports it | float | `0.0123` |
| `aeg.retrieval.count` | `AEG_RETRIEVAL_COUNT` | `retrieval` (recorded with content capture off too) | int | `3` |
| `aeg.eval.run_id` | `AEG_EVAL_RUN_ID` | `eval case` | string | `run-2026-12-06-1f3a` |
| `aeg.eval.case_id` | `AEG_EVAL_CASE_ID` | `eval case` | string | `refund-1` |
| `aeg.eval.dataset` | `AEG_EVAL_DATASET` | `eval case` | string | `support-v1` |
| `aeg.eval.passed` | `AEG_EVAL_PASSED` | `eval case` | bool | `true` |
| `aeg.eval.cached` | `AEG_EVAL_CACHED` | `eval case`, when the agent run came from the cache | bool | `true` |
| `aeg.eval.attempt` | `AEG_EVAL_ATTEMPT` | `eval case`, when each case runs more than once (`aeg eval run --repeats N`); one trace per attempt | int, 1-based | `3` |

The MCP server name defaults to the name the server reports at
initialization (client side) or the server's own name (server side); both
can be overridden (`call_tool(..., server_name=)`, `instrument_server(...,
server_name=)`).

## 4. Reading a trace

`agent_eval_gates.tracing.tree` defines how a trace is read:

- **Tool calls** (`tool_calls`): every span with
  `gen_ai.operation.name=execute_tool` that has no tool-call ancestor, in
  start order. The mcp SDK's own SERVER span also says `execute_tool`, but it
  carries `mcp.method.name` and no `aeg.tool.transport`: it is protocol
  plumbing, so it is never counted and never hides the spans nested in it.
  An MCP call is therefore counted once, from the client `execute_tool` span.
- **The agent run** (`agent_span`): the outermost `invoke_agent` span; its
  `aeg.input` and `aeg.output` are the run's input and output.
- **The environment** (`environment_of`): `aeg.environment` of that agent
  run: the state of the outside world after the run, read from the world
  itself and not from the agent's answer.
- **Searches** (`retrievals`): every `retrieval` span that has no `retrieval`
  ancestor, in start order, with its source, query and documents. A search built
  from other searches is one search: its documents are what the agent got.
- **LLM calls** (`llm_spans`): spans with `gen_ai.operation.name=chat`,
  optionally filtered by `aeg.llm.purpose`.

Consequence for MCP: instrument the client. When only the server is
instrumented (a client that does not use `call_tool`), the call is counted
from the server-side `execute_tool` span (`aeg.mcp.side=server`), which has
the arguments and result but sits in the server's process.

## 5. How trace context crosses MCP

### 5.1 The carrier

MCP has no transport headers on stdio, so W3C Trace Context travels inside
the JSON-RPC request, in `params._meta` (SEP-414):

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "lookup_order",
    "arguments": {"order_id": "A1"},
    "_meta": {
      "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    }
  }
}
```

`tracestate` travels the same way when present. The receiving side extracts
the context from `_meta`; a missing or malformed carrier yields no parent,
and the span falls back to the ambient context.

### 5.2 What the mcp SDK does (2.x)

- **Client.** The JSON-RPC dispatcher opens `MCP send {method} {name}`
  (CLIENT) around every outgoing request and injects *that span's* context
  into `params._meta`, overwriting any `traceparent` already there.
- **Server.** `OpenTelemetryMiddleware`, installed by default on every
  low-level `Server` (and so every `MCPServer`), opens `{method} {name}`
  (SERVER) for every inbound message, with the parent extracted from
  `_meta`. For `tools/call` it marks an error result (`isError: true`) as
  `ERROR` with `error.type=tool_error`, and a JSON-RPC error with its code.
- The SDK records no tool arguments or results, and its CLIENT span does
  not fail on an error result, because the JSON-RPC call itself succeeded.

### 5.3 What agent-eval-gates adds

- **`call_tool` (client).** Opens the `execute_tool {tool}` CLIENT span,
  injects the current context into the `meta` it passes to
  `session.call_tool` (keeping any keys the caller supplied), records
  arguments and result, and fails the span on an error result without
  raising. On mcp 2.x the SDK replaces our `traceparent` with its `MCP send`
  span's, which is one level more precise; on an SDK without SEP-414
  injection ours is what reaches the server, and the server's spans hang
  directly off the client `execute_tool` span. For sessions whose
  `call_tool` takes no `meta` argument, nothing is injected.
- **`ToolTracingMiddleware` (server).** Appended innermost to the server's
  middleware chain, so its `execute_tool {tool}` span nests under the SDK's
  SERVER span. If no span is current when a `tools/call` arrives (an SDK
  without built-in OpenTelemetry, or with that middleware removed), it
  extracts the parent from the request's `_meta` itself and parents on the
  caller's `MCP send` (or `execute_tool`) span.
- **`serve_stdio` (server process).** Configures tracing for a short-lived
  server process (each span exported as it ends, `batch=False`), installs
  the middleware, and runs the server on stdio. Spans go to `store=` or
  `$AEG_TRACE_STORE`; JSONL and OTLP exporters follow the settings too.

### 5.4 Practical notes

- **One store, two processes.** The SQLite store runs in WAL mode with a busy
  timeout, so the client and an MCP server process can write the same file;
  one trace then holds both sides. MCP stdio clients pass only a small safe
  environment to the server process, so set `AEG_TRACE_STORE` in the
  server's `env` (`StdioServerParameters(env=...)`) or pass `store=`.
- **Sampling.** The default sampler is parent-based: the server follows the
  sampled flag in the incoming `traceparent`, so a trace is whole or absent
  across processes. Roots carrying `aeg.eval.run_id` are always sampled.
- **Implicit `tools/list`.** On mcp 2.x, `ClientSession.call_tool` validates
  a successful result against the tool's output schema and lists the tools
  first if it has not seen them. That request appears as
  `MCP send tools/list` under the client `execute_tool` span. It is not a
  tool call and is not counted as one.
- **In-process clients.** `mcp.Client(server)` with its default mode talks
  to an in-process server through a direct dispatcher: no JSON-RPC, no
  `MCP send` span, and the SERVER span parents on the client `execute_tool`
  span. Use `mode="legacy"` or a real transport to see the full chain.

## 6. Errors

| What happened | `execute_tool` (MCP client) | `MCP send` | `tools/call` SERVER | `execute_tool` (MCP server) | `call_tool` |
|---|---|---|---|---|---|
| Tool returned `isError: true`; or, on `MCPServer`, the tool raised or its arguments failed validation (both become an error result) | `ERROR`, `error.type=tool_error`, message = result text | `UNSET` | `ERROR`, `error.type=tool_error` | `ERROR`, `error.type=tool_error`, message = result text | returns the result |
| JSON-RPC error (malformed params, a tool or handler raising `MCPError`) | `ERROR`, `error.type` = exception class | `ERROR`, `error.type` = JSON-RPC code | `ERROR`, `error.type` = JSON-RPC code | `ERROR`, `error.type` = exception class | raises |
| Transport failure or timeout | `ERROR`, `error.type` = exception class | `ERROR` | absent or unfinished | absent or unfinished | raises |

`MCPServer` keeps the message of a `ToolError` (`Error executing tool
cancel_order: order A1 already shipped`) and hides the details of any other
exception (`Error executing tool crash`). Local spans (`@tool`, `@agent`,
`tool_span`, ...) that exit with an exception record it as an exception
event, set `error.type` to the exception's class name and re-raise. An
error result is not an exception: the model sees it and may recover, so the
agent run continues and its own span is not failed by it.

## 7. Content capture

Content attributes hold what the agent saw and said: prompts and system
instructions, model output, tool arguments and results, retrieval queries
and documents, agent inputs and outputs (every attribute marked "content"
in section 3). The fix loop needs them to turn a failing trace into a
regression case; they are also where personal data ends up.

- **The switch.** `CONFIG.capture_content` (default on).
  `setup_tracing(capture_content=False)` or `CONFIG.capture_content = False`
  turns it off in-process. `AEG_CAPTURE_CONTENT=false` is applied by
  `setup_tracing()` whenever `capture_content` is not passed (the same goes
  for `AEG_SAMPLE_RATIO` and `AEG_REDACT`).
- **Off means absent.** Content attributes are not set and not even encoded.
  Structure stays: span names, models, token counts, `aeg.retrieval.count`,
  transport and server names, status and `error.type`. The status message of
  an MCP tool error result, which is the tool's error text, becomes the
  generic `tool returned an error` (on `MCPServer` that text can echo the
  rejected arguments).
- **Not covered by the switch.** An exception's message is recorded as the
  span's status message and exception event whatever the setting; code
  that raises with personal data in the message should redact it there.
  The mcp SDK's spans never carry content.
- **Redaction.** With content on, `AEG_REDACT` (or `redaction.enable(...)`:
  `secret`, `email`, `card`, `phone`, `ip`, plus custom functions via
  `redaction.add`) rewrites every content attribute after JSON encoding and
  before export, and our MCP spans pass a tool's error text through the same
  redactors. Markers such as `[REDACTED:email]` keep JSON values valid.
- **Size.** Content attributes are cut to `CONFIG.max_attribute_chars`
  (16 000) with a `…[truncated N chars]` marker. Tool arguments and results
  and agent inputs and outputs stay valid JSON when cut (the cut text is
  stored as a JSON string); message attributes are cut as plain text.
- **Sampled-out spans** are non-recording: nothing is encoded or recorded.
