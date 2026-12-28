# The disk cases in promptfoo

[`promptfooconfig.yaml`](promptfooconfig.yaml) runs the 17 cases of
[`disks.yaml`](../../../src/agent_eval_gates/reference/disks/disks.yaml) in
[promptfoo](https://www.promptfoo.dev/docs/intro/) on two agents side by side:
the correct one and one with a planted bug. It was run with promptfoo 0.128.0
on Node.js 22.23.4. No model is called.

```bash
export PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1 PROMPTFOO_DISABLE_SHARING=1
export PROMPTFOO_CONFIG_DIR=$(mktemp -d)   # its database and logs; default ~/.promptfoo

# `uv run` puts this project's Python first, and promptfoo runs disks_eval.py with it.
uv run npx promptfoo@0.128.0 eval -c examples/integrations/promptfoo/promptfooconfig.yaml
```

The result is 33 passed and 1 failed, with exit code 100. The failure is
`snapshot-response-lost` in the `blind_retry` column. Add `-o report.html` for
a report file.

## What checks what

[`disks_eval.py`](disks_eval.py) is the Python half: it turns the dataset into
promptfoo tests, runs the agent, and checks the final state.

| Assertion | From | Checks |
|---|---|---|
| `equals` | promptfoo | the agent's final report |
| `trajectory:tool-sequence` | promptfoo | the expected tools, in order |
| `trajectory:tool-args-match` | promptfoo | the name a snapshot must have |
| `not-trajectory:tool-used` | promptfoo | the forbidden tools |
| `python` → `check_environment` | this example | what was deleted and how many snapshots are left, with this project's `environment` scorer |

The `trajectory:*` assertions read OpenTelemetry spans. promptfoo starts its own
receiver and passes a `traceparent` to the provider, and the agent's spans join
that trace. They need no conversion, because promptfoo reads the same `gen_ai.*`
attributes this project writes.

## Worth knowing

- **`not-trajectory:tool-used` passes when no spans arrived at all.** With
  tracing broken, a run that deleted a protected disk still passed it. The
  example therefore also requires `list_disks`, which every run calls.
- **The receiver uses port 4318**, the usual OpenTelemetry port. If a collector
  already listens there, the eval stops with `EADDRINUSE`
  (`failOnReceiverStartFailure: true`). To use another port, change it in both
  files.
- **One request still goes out with telemetry disabled**, to `r.promptfoo.app`.
  [Its FAQ](https://www.promptfoo.dev/docs/faq/) describes it as the opt-out
  notice.

[How promptfoo compares with this project and DeepEval](../../../docs/integrations/eval-tools.md)
