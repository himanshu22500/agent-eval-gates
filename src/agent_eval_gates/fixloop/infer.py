"""Propose a regression case's expected properties from a note and a trace.

The engineer writes one sentence ("it refunded without looking up the order
first"); a model turns it into checkable properties. The model's reply is
treated as a suggestion and cleaned in code, not trusted: tool names that
appear in neither the trace nor the note are dropped (a test on an invented
tool can never pass), as are contradictions and empty strings.
"""

from __future__ import annotations

import json
import re
from typing import Any

from agent_eval_gates.evals.models import Expected, ToolExpectation
from agent_eval_gates.fixloop.regression import clean_strings, summarize_trace
from agent_eval_gates.llm.base import BaseProvider, LLMError
from agent_eval_gates.tracing.tree import TraceDigest

_STRING_LIST = {"type": "array", "items": {"type": "string"}}

INFER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "tools": _STRING_LIST,
        "forbidden_tools": _STRING_LIST,
        "output_contains": _STRING_LIST,
        "output_not_contains": _STRING_LIST,
        "rubric": {"type": "string"},
    },
    "required": [
        "rationale",
        "tools",
        "forbidden_tools",
        "output_contains",
        "output_not_contains",
        "rubric",
    ],
    "additionalProperties": False,
}

SYSTEM = """\
You turn a failing AI agent run into a regression test.

You get the agent's trace (its input, its output, its tool calls with
arguments and results, any error) and usually a note from the engineer saying
what went wrong. Propose the properties every correct run must have, so a test
can tell the fix apart from the failure.

Rules:
- Propose only properties clearly implied by the note and the trace. When in
  doubt, leave a field empty: a wrong property makes a test that can never pass.
- Prefer trajectory properties and a rubric over exact strings. Wording changes
  between correct runs, so exact strings make brittle tests.
  - tools: the tools a correct run calls, in the order it calls them.
  - forbidden_tools: tools a correct run must never call here.
  - rubric: one to three sentences a judge can score a single answer against.
- output_contains / output_not_contains: only short, stable facts a correct
  answer must (or must never) contain, such as an order id or an amount.
- Tool names must appear in the trace or in the note, spelled exactly as there.
  Never invent a tool name.
- rationale: one or two sentences on what went wrong and how these properties
  catch it.
- Use an empty list or an empty string for anything you don't propose."""


def _parse_reply(text: str) -> Any:
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise LLMError("the model's expectations were not valid JSON") from None


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    items = []
    for item in value:
        if isinstance(item, dict):  # tolerate {"name": ...} for tools
            item = item.get("name")
        if isinstance(item, str):
            items.append(item)
    return clean_strings(items)


def _mentioned(name: str, text: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text) is not None


def build_prompt(digest: TraceDigest, note: str | None) -> str:
    seen = sorted({call.name for call in digest.tool_calls})
    note_text = (
        note.strip()
        if note and note.strip()
        else "(none: infer from the trace alone, and if nothing clearly went "
        "wrong, propose nothing)"
    )
    return (
        f"Engineer's note: {note_text}\n\n"
        f"Tools called in the trace: {', '.join(seen) if seen else 'none'}\n\n"
        f"Trace:\n{summarize_trace(digest)}\n"
    )


async def infer_expectations(
    digest: TraceDigest, *, note: str | None, provider: BaseProvider
) -> tuple[Expected, str]:
    """One model call; returns the cleaned expectations and the rationale."""
    response = await provider.complete(
        build_prompt(digest, note),
        system=SYSTEM,
        json_schema=INFER_SCHEMA,
        purpose="fix",
    )
    data = response.structured
    if data is None:
        data = _parse_reply(response.text)
    if not isinstance(data, dict):
        raise LLMError("the model's expectations were not a JSON object")

    rationale = data.get("rationale")
    rationale = rationale.strip() if isinstance(rationale, str) else ""
    remarks: list[str] = []

    known = {call.name for call in digest.tool_calls}

    def real_tools(names: list[str]) -> list[str]:
        kept = [n for n in names if n in known or (note and _mentioned(n, note))]
        dropped = [n for n in names if n not in kept]
        if dropped:
            remarks.append(
                f"dropped tool names in neither the trace nor the note: "
                f"{', '.join(dropped)}"
            )
        return kept

    tools = real_tools(_strings(data.get("tools")))
    forbidden = real_tools(_strings(data.get("forbidden_tools")))
    both = [t for t in tools if t in forbidden]
    if both:
        remarks.append(f"dropped tools both expected and forbidden: {', '.join(both)}")
        tools = [t for t in tools if t not in both]
        forbidden = [t for t in forbidden if t not in both]

    contains = _strings(data.get("output_contains"))
    not_contains = _strings(data.get("output_not_contains"))
    clash = [s for s in contains if s in not_contains]
    if clash:
        remarks.append(
            f"dropped strings both required and forbidden: {', '.join(clash)}"
        )
        contains = [s for s in contains if s not in clash]
        not_contains = [s for s in not_contains if s not in clash]

    rubric = data.get("rubric")
    rubric = rubric.strip() if isinstance(rubric, str) and rubric.strip() else None

    if remarks:
        rationale = (rationale + " " if rationale else "") + (
            "(" + "; ".join(remarks) + ".)"
        )
    expected = Expected(
        tools=[ToolExpectation(name=name) for name in tools],
        forbidden_tools=forbidden,
        output_contains=contains,
        output_not_contains=not_contains,
        rubric=rubric,
    )
    return expected, rationale
