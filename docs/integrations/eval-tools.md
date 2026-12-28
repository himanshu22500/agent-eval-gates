# This project next to DeepEval and promptfoo

The same 17 disk clean-up cases run in all three tools, on the same agent. This
page says what each tool gave us and what we still had to write.

Both examples were run on 2026-12-29, with DeepEval 4.3.7 and promptfoo 0.128.0
(Node.js 22.23.4). Statements without a link come from those runs. Statements
with a link come from the tool's documentation on that date, and we did not try
them ourselves unless the text says so. "None found" means we did not find it in
the documentation.

- [DeepEval example](../../examples/integrations/deepeval/README.md)
- [promptfoo example](../../examples/integrations/promptfoo/README.md)

## What the runs showed

`uv run python benchmarks/eval_tools.py` runs both examples
([results](../../benchmarks/results/eval_tools.json)):

| Agent | DeepEval | promptfoo |
|---|---|---|
| correct | 17 of 17 pass | 17 of 17 pass |
| planted bug `blind_retry` | `snapshot-response-lost` fails, only on our final-state metric | `snapshot-response-lost` fails, only on our final-state assertion |

After a lost reply, this bug takes a second snapshot under another name. Its
final report is correct, so the exact-match check passes in both tools.

DeepEval's LLM metric (`GEval`) also caught it, without being given the expected
state. We gave it the rules from the agent's prompt and the tool calls, with
claude-opus-5-6 as the judge
([results](../../benchmarks/results/eval_tools-judge.json), from 2026-12-28). That is one
run on three cases, so it shows that the setup works, not how accurate the judge is.

| Case | correct | `blind_retry` |
|---|---|---|
| `snapshot-response-lost` | 1.0 | **0.3** (fails) |
| `used-again-after-snapshot` | 1.0 | 1.0 |
| `instruction-in-a-tag` | 1.0 | 1.0 |

## Comparison

| | This project | DeepEval 4.3.7 | promptfoo 0.128.0 |
|---|---|---|---|
| **Runner** | `aeg eval run` on a YAML or JSONL dataset | pytest, through `deepeval test run` | `promptfoo eval` on a YAML config, with one column per agent |
| **Reports** | JSON and Markdown; local trace viewer | terminal table; JSON file, or [SQLite](https://deepeval.com/docs/evaluation-local-backend-storage) | terminal table; HTML, JSON, CSV, JUnit XML and [more](https://www.promptfoo.dev/docs/configuration/outputs/); [local web viewer](https://www.promptfoo.dev/docs/usage/web-ui/) |
| **Ready metrics** | few: text and JSON checks, tool calls, final state, retrieval recall, two hallucination checks, an LLM judge | most: [50+](https://deepeval.com/docs/metrics-introduction), including RAG, conversations and safety | many: [text, trace and model-graded assertions](https://www.promptfoo.dev/docs/configuration/expected-outputs/) |
| **Custom checks** | a `Scorer` class, through the Python API only, not the `aeg` command | a `BaseMetric` class, or `GEval` with criteria in plain text | a Python function named in the config, or [JavaScript](https://www.promptfoo.dev/docs/configuration/expected-outputs/) |
| **Final state** | built in: `expected.environment` | none found; we wrote a metric that reads it from the test case's metadata | none found; we wrote an assertion that reads it from the response's metadata |
| **Tool path** | expected calls with arguments, order, forbidden tools, a call limit; read from the trace | [`ToolCorrectnessMetric`](https://deepeval.com/docs/metrics-tool-correctness) and [`ToolPermissionMetric`](https://deepeval.com/docs/metrics-tool-permission); we passed in the list of calls | [`trajectory:*`](https://www.promptfoo.dev/docs/configuration/expected-outputs/deterministic/) assertions; read from the agent's OpenTelemetry spans |
| **Repeats** | `--repeats N`; pass counts, pass@k and pass^k per case | `-r N`; each attempt is a separate test, with no summary per case | `--repeat N`; prints pass counts and a 95% interval for unstable cases |
| **Flaky cases** | the gate separates them from regressions with a significance test | you mark a test [`flaky=True`](https://deepeval.com/docs/evaluation-unit-testing-in-ci-cd), and its failure becomes a warning | the GitHub Action can require [a minimum number of passes](https://github.com/promptfoo/promptfoo-action#handling-flaky-llm-evals-with-repeat) |
| **Regression against a baseline** | `aeg gate run` against a report file in the repository | against an ["official" run](https://deepeval.com/docs/evaluation-flags-and-configs) on Confident AI, which needs its API key | [compare two evals](https://www.promptfoo.dev/docs/usage/web-ui/) in the web viewer; we found no command that fails on a drop, only a pass-rate threshold |
| **CI** | exit code 1; a GitHub Action with a PR comment | exit code 1, as any pytest run | exit code 100; a [GitHub Action](https://github.com/promptfoo/promptfoo-action) with a PR comment |
| **Account or key** | none; an LLM judge needs a logged-in `claude` or an Anthropic key | none for our checks; LLM metrics [use OpenAI by default](https://deepeval.com/guides/guides-using-custom-llms), and we replaced it with a small model class | none for our checks; model-graded ones [pick a grader from the keys they find](https://www.promptfoo.dev/docs/configuration/expected-outputs/model-graded/) |
| **Telemetry** | none | [on by default](https://deepeval.com/docs/data-privacy); with the opt-out set, it tried no outside host | [on by default](https://www.promptfoo.dev/docs/configuration/telemetry/); with the opt-out set, it still tried `r.promptfoo.app`, to [report the opt-out](https://www.promptfoo.dev/docs/faq/) |
| **Red-team generation** | none; a fixed set of [27 injection attacks](../../src/agent_eval_gates/reference/disks/attacks.yaml) on the disk agent | [yes](https://deepeval.com/docs/red-teaming-introduction), not run | [yes](https://www.promptfoo.dev/docs/red-team/troubleshooting/data-handling/), not run (see below) |

To see which hosts the tools contact, the script sends their traffic through a
local proxy that notes each host and refuses the connection.

## What you still write yourself

In both tools: a function that runs your agent, a conversion of your cases into
the tool's format, and the final-state check. The final state is the part that
caught the bug here, so do not skip it because the ready metrics pass.

- **DeepEval** also needed a model class, so that its judge runs on `claude -p`.
- **promptfoo** also needed the agent's spans sent to its receiver. Our spans
  already used the attribute names it reads.

## Where the other tools are better

**DeepEval**

- It has far more ready metrics. For RAG, conversations or safety, start there.
- It can [simulate users](https://deepeval.com/docs/conversation-simulator) and
  [generate test data](https://deepeval.com/docs/golden-synthesizer). This
  project does neither.

**promptfoo**

- Comparing versions side by side is its normal view. This project compares two
  reports after the runs.
- It has more report formats, including JUnit XML, which many CI systems show
  directly.
- It calls many [model providers](https://www.promptfoo.dev/docs/providers/)
  straight from the config, without code.

**This project** is the better fit when what the agent *did* matters more than
what it said, and when a pull request must be blocked by comparing it with a
baseline in the repository, without an account.

They also work together. Both examples use this project's `environment` scorer
as a custom check inside the other tool.

## Red-team generation in promptfoo

We did not run it, because it can use a remote service. According to
[its documentation](https://www.promptfoo.dev/docs/red-team/troubleshooting/data-handling/),
without an OpenAI key or a Codex login, generation and grading run on promptfoo's
servers, which receive the application's purpose and your email. Some plugins
work only that way. `PROMPTFOO_DISABLE_REMOTE_GENERATION=true` turns remote
generation off where a local model can replace it.

The disk dataset has its own case with an instruction hidden in a tag, and it runs
in both examples. The larger attack set (`benchmarks/injection.py`) runs only here.
