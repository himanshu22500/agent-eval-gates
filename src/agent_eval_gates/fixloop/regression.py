"""From a failing trace to a regression case in the dataset.

A production failure only stays fixed if a test pins it. The trace already
holds what the test needs: the exact input the agent received. What it can't
hold is what the agent *should* have done; that comes from the engineer (flags
on ``aeg fix from-trace``) or from a model reading their note (``--infer``).
The case asserts properties (tools, forbidden tools, strings, a rubric), never
the observed output, which is the wrong answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml

from agent_eval_gates.evals.models import Case, Dataset, Expected
from agent_eval_gates.tracing.tree import TraceDigest

ToolOrder = Literal["exact", "in_order", "any_order"]
AddAction = Literal["created", "appended", "replaced"]

# Longest value shown per field in a trace summary.
VALUE_CHARS = 400
# Longest observed output kept in a case's metadata.
OBSERVED_OUTPUT_CHARS = 2000

# The marker `tracing.sdk` appends to a value cut at `max_attribute_chars`.
_TRUNCATED = re.compile(r"…\[truncated \d+ chars\]")
# The markers `tracing.redaction`'s built-in redactors leave in captured content.
_REDACTED = re.compile(r"\[REDACTED:[\w-]+\]")


class MissingInputError(ValueError):
    """The trace can't reproduce the run: its input wasn't captured whole."""


# --- summary ------------------------------------------------------------------- #


def _short(value: Any, limit: int = VALUE_CHARS) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def summarize_trace(digest: TraceDigest, *, value_chars: int = VALUE_CHARS) -> str:
    """A compact plain-text account of one agent run.

    Used in model prompts (so it is cut to a bounded size: every value at
    ``value_chars``) and printed to the person running the fix loop.
    """
    head = [f"trace {digest.trace_id}"]
    if digest.agent:
        head.append(f"agent {digest.agent}")
    head.append(f"{digest.duration_ms / 1000:.2f} s")
    head.append(f"{digest.llm_calls} LLM call{'s' if digest.llm_calls != 1 else ''}")
    lines = [" · ".join(head)]
    if digest.input is None:
        lines.append("input:  (not captured; content capture was off)")
    else:
        lines.append(f"input:  {_short(digest.input, value_chars)}")
    lines.append(f"output: {_short(digest.output, value_chars)}")
    if digest.error:
        lines.append(f"error:  {_short(digest.error, value_chars)}")
    if not digest.tool_calls:
        lines.append("tool calls: none")
    else:
        lines.append(f"tool calls ({len(digest.tool_calls)}):")
        for number, call in enumerate(digest.tool_calls, 1):
            via = " [mcp]" if call.transport == "mcp" else ""
            line = (
                f"  {number}. {call.name}{via}({_short(call.arguments, value_chars)})"
            )
            if call.error:
                line += f" ✗ error: {_short(call.error, value_chars)}"
            else:
                line += f" → {_short(call.result, value_chars)}"
            lines.append(line)
    return "\n".join(lines)


# --- building a case ----------------------------------------------------------- #


def default_case_id(digest: TraceDigest) -> str:
    return f"regression-{digest.trace_id[:8]}"


def _as_text(value: Any) -> str:
    return (
        value
        if isinstance(value, str)
        else json.dumps(value, default=str, ensure_ascii=False)
    )


def input_redactions(digest: TraceDigest) -> list[str]:
    """Redaction markers in the captured input, e.g. ``[REDACTED:email]``.

    Not an error: the placeholder usually reproduces the failure as well as the
    original value did. But the case replays the placeholder, not the value,
    so the person building it should know.
    """
    if digest.input is None:
        return []
    return sorted(set(_REDACTED.findall(_as_text(digest.input))))


def check_input(digest: TraceDigest) -> None:
    """Raise ``MissingInputError`` unless the trace holds the agent's full input."""
    if digest.input is None:
        raise MissingInputError(
            f"trace {digest.trace_id} has no captured agent input (aeg.input), "
            "so it can't be replayed as a test. Content capture must be on when "
            "the agent runs (AEG_CAPTURE_CONTENT=true, or "
            "setup_tracing(capture_content=True)), and the agent must be traced "
            "with @agent or agent_span(input=...)."
        )
    if _TRUNCATED.search(_as_text(digest.input)):
        raise MissingInputError(
            f"trace {digest.trace_id} holds a truncated input (longer than "
            "tracing.CONFIG.max_attribute_chars when captured), so the case "
            "would test a different input. Raise max_attribute_chars and "
            "capture the failure again."
        )


def clean_strings(values: Iterable[str] | None) -> list[str]:
    """Strings stripped, empties dropped, duplicates removed, order kept."""
    out: list[str] = []
    for value in values or ():
        text = str(value).strip()
        if text and text not in out:
            out.append(text)
    return out


def asserts_something(expected: Expected) -> bool:
    """Whether the expectations check anything at all (``tool_order`` alone
    or a judge threshold without a rubric don't)."""
    return bool(
        expected.output_equals is not None
        or expected.output_contains
        or expected.output_not_contains
        or expected.output_regex
        or expected.json_schema is not None
        or expected.tools
        or expected.forbidden_tools
        or expected.max_tool_calls is not None
        or expected.rubric
    )


def merge_expected(
    base: Expected | None = None,
    *,
    expect_tools: Iterable[str] = (),
    forbid_tools: Iterable[str] = (),
    must_contain: Iterable[str] = (),
    must_not_contain: Iterable[str] = (),
    rubric: str | None = None,
    tool_order: ToolOrder | None = None,
) -> Expected:
    """``base`` (e.g. a model's proposal) with explicit properties applied.

    Explicit values win where order or a single value matters: ``expect_tools``
    replaces the base tool list (two orders can't be merged), ``rubric`` and
    ``tool_order`` replace theirs. Forbidden tools and the contains /
    not-contains strings are unions. Contradictions raise ``ValueError``.
    """
    data = (base or Expected()).model_dump()
    tools = clean_strings(expect_tools)
    if tools:
        data["tools"] = [{"name": name} for name in tools]
    data["forbidden_tools"] = clean_strings(
        [*data["forbidden_tools"], *clean_strings(forbid_tools)]
    )
    data["output_contains"] = clean_strings(
        [*data["output_contains"], *clean_strings(must_contain)]
    )
    data["output_not_contains"] = clean_strings(
        [*data["output_not_contains"], *clean_strings(must_not_contain)]
    )
    if rubric and rubric.strip():
        data["rubric"] = rubric.strip()
    if tool_order is not None:
        data["tool_order"] = tool_order
    expected = Expected.model_validate(data)

    both = sorted({t.name for t in expected.tools} & set(expected.forbidden_tools))
    if both:
        raise ValueError(f"tools both expected and forbidden: {', '.join(both)}")
    clash = sorted(set(expected.output_contains) & set(expected.output_not_contains))
    if clash:
        raise ValueError(
            f"strings both required and forbidden in the output: {', '.join(clash)}"
        )
    return expected


def _observed_output(value: Any) -> Any:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) <= OBSERVED_OUTPUT_CHARS:
        return value
    cut = len(text) - OBSERVED_OUTPUT_CHARS
    return text[:OBSERVED_OUTPUT_CHARS] + f"…[{cut} more chars]"


def build_regression_case(
    digest: TraceDigest,
    *,
    case_id: str | None = None,
    expect_tools: Iterable[str] = (),
    forbid_tools: Iterable[str] = (),
    must_contain: Iterable[str] = (),
    must_not_contain: Iterable[str] = (),
    rubric: str | None = None,
    tool_order: ToolOrder | None = None,
    note: str | None = None,
    expected: Expected | None = None,
    now: datetime | None = None,
) -> Case:
    """A case that replays the trace's input and asserts the given properties.

    ``expected`` (e.g. inferred by a model) is merged with the explicit
    properties (see ``merge_expected``). ``tool_order`` left as ``None`` keeps
    the base expectation's order, ``in_order`` by default. Raises
    ``MissingInputError`` when the trace can't be replayed, and ``ValueError``
    when the case would assert nothing: a test that can't fail pins nothing.
    """
    check_input(digest)
    merged = merge_expected(
        expected,
        expect_tools=expect_tools,
        forbid_tools=forbid_tools,
        must_contain=must_contain,
        must_not_contain=must_not_contain,
        rubric=rubric,
        tool_order=tool_order,
    )
    if not asserts_something(merged):
        raise ValueError(
            "a regression case must assert something: give expected tools, "
            "forbidden tools, strings the output must (not) contain, or a "
            "rubric (or infer them from a note)"
        )
    return Case(
        id=case_id or default_case_id(digest),
        input=digest.input,
        expected=merged,
        tags=["regression"],
        metadata={
            "source_trace_id": digest.trace_id,
            "observed_output": _observed_output(digest.output),
            "observed_tools": [call.name for call in digest.tool_calls],
            "observed_error": digest.error,
            "note": note,
            "created_at": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
        },
    )


# --- writing it to the dataset ------------------------------------------------- #


def _case_json(case: Case) -> str:
    # The same serialization `Dataset.save` uses for JSONL.
    return json.dumps(case.model_dump(mode="json", exclude_defaults=True))


def _parse_yaml_dataset(text: str, path: Path) -> Dataset:
    # Mirrors `Dataset.load` for YAML.
    data = yaml.safe_load(text) or {}
    if isinstance(data, list):
        data = {"cases": data}
    data.setdefault("name", path.stem)
    return Dataset.model_validate(data)


def _cases_indent(text: str, *, top_level_list: bool) -> str | None:
    """The indentation of the existing case items, or None if unclear."""
    in_cases = top_level_list
    for line in text.splitlines():
        if not in_cases:
            in_cases = bool(re.match(r"^cases:\s*(#.*)?$", line))
            continue
        match = re.match(r"^(\s*)-(\s|$)", line)
        if match:
            return match.group(1)
    return None


def _append_yaml(path: Path, case: Case, expected: Dataset) -> bool:
    """Append the case to a YAML dataset as text, keeping comments and layout.

    Only done when ``cases`` is the file's last block (or the file is a bare
    list), and the result is re-parsed and compared with ``expected``; any
    doubt returns False and the caller rewrites the file instead.
    """
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        return False
    if isinstance(data, list) and data:
        indent = _cases_indent(text, top_level_list=True)
    elif (
        isinstance(data, dict)
        and data
        and list(data)[-1] == "cases"
        and isinstance(data["cases"], list)
        and data["cases"]
    ):
        indent = _cases_indent(text, top_level_list=False)
    else:
        return False
    if indent is None:
        return False
    item = case.model_dump(mode="json", exclude_defaults=True)
    block = yaml.safe_dump([item], sort_keys=False, allow_unicode=True, width=88)
    block = "".join(
        indent + line if line.strip() else line
        for line in block.splitlines(keepends=True)
    )
    new_text = (text if text.endswith("\n") else text + "\n") + block
    try:
        if _parse_yaml_dataset(new_text, path) != expected:
            return False
    except Exception:  # any parse problem means "rewrite instead"
        return False
    path.write_text(new_text, encoding="utf-8")
    return True


def _write_jsonl(path: Path, case: Case, *, replace: bool) -> None:
    """Append (or replace in place) one line; every other line is untouched."""
    text = path.read_text(encoding="utf-8")
    line = _case_json(case)
    if not replace:
        if text and not text.endswith("\n"):
            text += "\n"
        path.write_text(text + line + "\n", encoding="utf-8")
        return
    out = []
    for existing in text.splitlines():
        try:
            is_case = json.loads(existing).get("id") == case.id
        except (json.JSONDecodeError, AttributeError):
            is_case = False
        out.append(line if is_case else existing)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def add_to_dataset(path: str | Path, case: Case, *, replace: bool = False) -> AddAction:
    """Add ``case`` to the dataset file, keeping its format.

    A JSONL file gains (or has replaced) one line. A YAML file gets the case
    appended as text when that is provably equivalent, so hand-written
    comments survive; otherwise (including ``replace``) it is rewritten with
    ``Dataset.save``. A missing file is created, named after the file. An
    existing id raises ``ValueError`` unless ``replace``.
    """
    path = Path(path)
    if not path.exists():
        Dataset(name=path.stem, cases=[case]).save(path)
        return "created"
    dataset = Dataset.load(path)
    existed = any(c.id == case.id for c in dataset.cases)
    dataset.add_case(case, replace=replace)  # raises on a duplicate id
    if path.suffix == ".jsonl":
        _write_jsonl(path, case, replace=existed)
    elif existed or not _append_yaml(path, case, dataset):
        dataset.save(path)
    return "replaced" if existed else "appended"
