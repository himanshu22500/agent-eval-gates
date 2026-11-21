# Integration plan: daily-agent

**Status: plan only. Nothing in this repository depends on daily-agent, and
no daily-agent code or data is included here.**

daily-agent is a separate Python application (uv, typer, pydantic-settings)
that captures coding-session transcripts, extracts structured insights from
them with an LLM, and publishes them to a feed. Its model work goes through
pydantic-ai agents and a headless `claude -p` runner, the same pattern this
library uses, which makes it a natural first integration.

## Where the integration points are

| daily-agent module | What it does | What agent-eval-gates adds |
|---|---|---|
| `agents/claude_code.py` | runs `claude -p` with a JSON schema | an `llm_span` around each call: model, tokens, cost, latency, purpose |
| `agents/insight_extractor.py` | transcript → structured insights | an `agent_span` per extraction; a dataset of transcripts with expected properties |
| `agents/headline_writer.py`, `agents/question_answerer.py` | short structured generations | rubric-judged eval cases |
| feed ratings (👍 / 👎 with a reason) | human feedback on published items | human labels for judge calibration; 👎 items as fix-loop inputs |
| CI (`uv run pytest`, offline) | the existing gate on merges | `aeg gate run` on a scripted or cached eval run |

## Phases

1. **Trace (no behaviour change).** Call `setup_tracing("daily-agent",
   store=...)` at start-up and wrap the `claude -p` runner and the extractor
   in `llm_span` / `agent_span`. Turn on redaction (`AEG_REDACT=email,phone,
   card,secret,ip`): transcripts can contain anything. Capture can be switched
   off entirely with `AEG_CAPTURE_CONTENT=false` while keeping timings and
   token counts.
2. **Dataset.** Build `evals/extractor.yaml` from synthetic or explicitly
   approved transcripts. Expected properties are structural (JSON schema of
   the extraction, required fields, no insight without a source quote) plus a
   rubric for usefulness. Real transcripts never enter the repository.
3. **Gate.** Run the extractor dataset in CI with a scripted provider for
   the structural checks, and on the maintainer's machine with `claude -p` for
   the judged checks; gate prompt and model changes with
   `aeg gate run --config evals/gate.yaml`.
4. **Fix loop.** A 👎 rating carries a trace id; `aeg fix from-trace
   <id> --note "<the rating's reason>" --infer` turns it into a regression
   case, and the next prompt change has to pass it.
5. **Judge calibration.** Compare the judge's verdicts with the 👍 / 👎
   ratings (Cohen's kappa, as in `benchmarks/judge_agreement.py`) before
   letting the judge gate anything.

## Open questions

- Where the trace store lives when the feed runs on a server (SQLite next to
  the app, or OTLP to a collector).
- Which transcripts, if any, may be used as eval inputs; the default is
  synthetic only.
- Whether the gate should block merges or only comment, until the judge's
  agreement with ratings is known.
