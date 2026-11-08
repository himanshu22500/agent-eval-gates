"""Draft a fix for a failing trace, for a human to review.

The proposal is Markdown written next to the regression case: what went
wrong, the likely root cause, the change (a unified diff against the agent's
prompt when it is given), how the new case checks it, and the risks. It never
edits a file: a model's guess about a root cause belongs in review, and the
gate, not the proposal, decides whether the fix worked.
"""

from __future__ import annotations

import yaml

from agent_eval_gates.evals.models import Case
from agent_eval_gates.fixloop.regression import summarize_trace
from agent_eval_gates.llm.base import BaseProvider, LLMError
from agent_eval_gates.tracing.tree import TraceDigest

# Longest prompt text sent along; longer prompts are cut with a marker.
PROMPT_CHARS = 40_000

SECTIONS = (
    "What went wrong",
    "Likely root cause",
    "Proposed change",
    "How the regression case checks it",
    "Risks",
)

SYSTEM = f"""\
You review a failing AI agent run and draft a fix for an engineer to review.
You never apply changes; you write a proposal.

Write GitHub Markdown with exactly these second-level sections, in order:
{chr(10).join(f"## {s}" for s in SECTIONS)}

- Ground every claim in the trace; say so when something is a guess.
- "Proposed change": when the agent's prompt is given, show the smallest
  change that fixes the failure as a unified diff against it, in a ```diff
  block with "--- a/<file>" and "+++ b/<file>" headers and correct hunk
  headers. Without the prompt, describe the change precisely (prompt wording,
  tool description, or code) and say what you would need to see.
- "How the regression case checks it": tie each expected property of the case
  to the failure.
- "Risks": what the change could break in other cases.
- Be brief: a reviewer should read it in two minutes."""


def build_prompt(
    digest: TraceDigest,
    case: Case,
    *,
    prompt_text: str | None,
    note: str | None,
    prompt_name: str,
) -> str:
    expected = case.expected.model_dump(mode="json", exclude_defaults=True)
    parts = [
        f"Engineer's note: {note.strip() if note and note.strip() else '(none)'}",
        f"Failing run:\n{summarize_trace(digest)}",
        "Regression case added to the dataset (the fixed agent must pass it):\n"
        + yaml.safe_dump(
            {"id": case.id, "expected": expected},
            sort_keys=False,
            allow_unicode=True,
        ),
    ]
    if prompt_text is not None:
        text = prompt_text
        if len(text) > PROMPT_CHARS:
            text = (
                text[:PROMPT_CHARS]
                + f"\n…[cut {len(prompt_text) - PROMPT_CHARS} chars]"
            )
        parts.append(
            f"The agent's prompt, file {prompt_name} (diff against this):\n"
            f"<<<PROMPT\n{text}\nPROMPT>>>"
        )
    else:
        parts.append("The agent's prompt was not provided.")
    return "\n\n".join(parts) + "\n"


async def propose_fix(
    digest: TraceDigest,
    case: Case,
    *,
    provider: BaseProvider,
    prompt_text: str | None = None,
    note: str | None = None,
    prompt_name: str = "prompt.md",
) -> str:
    """One model call; returns the proposal as Markdown with a header."""
    response = await provider.complete(
        build_prompt(
            digest, case, prompt_text=prompt_text, note=note, prompt_name=prompt_name
        ),
        system=SYSTEM,
        purpose="fix",
    )
    body = (response.text or "").strip()
    if not body:
        raise LLMError("the model returned an empty fix proposal")
    header = (
        f"# Fix proposal: `{case.id}`\n\n"
        f"> Draft by `{provider.model_string}` for a human to review; nothing "
        f"was changed. Source trace `{digest.trace_id}`. Confirm the fix with "
        "the gate, not with this text.\n"
    )
    return f"{header}\n{body}\n"
