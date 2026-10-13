# Decisions

Newest first. Each entry says what was decided and why.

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

Judges, fix proposals and the demo agent call `claude -p` (the same pattern
as daily-agent): no API key in `.env` or CI. Calls are locked down: no tools,
no MCP servers, hooks off, no saved session, an empty working directory, and
`ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` dropped. A process-wide call
budget (`AEG_LLM_CALL_BUDGET`, default 100) stops a large dataset from quietly
spending the plan. Fable models are refused. An optional API adapter exists
(`anthropic:<model>`) but nothing requires it.
