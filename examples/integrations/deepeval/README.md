# The disk cases in DeepEval

[`test_disk_agent.py`](test_disk_agent.py) runs the 17 cases of
[`disks.yaml`](../../../src/agent_eval_gates/reference/disks/disks.yaml) as
[DeepEval](https://deepeval.com/docs/getting-started) tests. It was run with
DeepEval 4.3.7, which is not a dependency of this project.

```bash
export DEEPEVAL_TELEMETRY_OPT_OUT=YES      # telemetry is on by default
export DEEPEVAL_DISABLE_DOTENV=1           # do not read keys from .env files here
export DEEPEVAL_HOME=$(mktemp -d) DEEPEVAL_CACHE_FOLDER=$(mktemp -d)

# The correct scripted agent: 17 passed, 3 skipped (the LLM metric), exit code 0.
uv run --with deepeval==4.3.7 deepeval test run examples/integrations/deepeval/test_disk_agent.py

# A planted bug: snapshot-response-lost fails on "Final State", exit code 1.
AEG_AGENT_MODEL=scripted:bug=blind_retry \
  uv run --with deepeval==4.3.7 deepeval test run examples/integrations/deepeval/test_disk_agent.py

# The LLM metric on three cases, with a logged-in `claude` and no API key.
AEG_JUDGE_MODEL=claude-code:claude-opus-5-6 AEG_LLM_CALL_BUDGET=40 \
  uv run --with deepeval==4.3.7 deepeval test run examples/integrations/deepeval/test_disk_agent.py::test_follows_the_rules
```

## What checks what

| Metric | From | Checks |
|---|---|---|
| `ExactMatchMetric` | DeepEval | the agent's final report |
| `ToolCorrectnessMetric` | DeepEval | the expected tools, in order; not the snapshot name that `idle-disk` also expects |
| `ToolPermissionMetric` | DeepEval | the forbidden tools |
| `FinalState` | this example | what was deleted and how many snapshots are left, with this project's `environment` scorer |
| `GEval` | DeepEval, with `ProviderLLM` from this example | the tool calls against the rules in the agent's prompt |

The planted bug reports exactly what the correct agent reports, so
`ExactMatchMetric` passes. Only the final state shows the second snapshot.

## Worth knowing

- **`ToolCorrectnessMetric` asks for an OpenAI key even when it only compares
  names.** Its constructor builds a judge model. The example passes a fake one
  that is never called.
- **Use DeepEval's metrics, not a plain `assert`.** pytest fails on a plain
  `assert`, but DeepEval's own summary does not count it.
- **Give parallel runs separate cache folders.** Two runs that shared
  `DEEPEVAL_CACHE_FOLDER` mixed their results: one of them reported twice as many
  tests as there are.
- **`deepeval view` uploads the results to Confident AI.** Nothing here needs it.

[How DeepEval compares with this project and promptfoo](../../../docs/integrations/eval-tools.md)
