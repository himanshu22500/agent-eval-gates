"""The disk clean-up cases as DeepEval tests. How to run them: README.md here.

``AEG_AGENT_MODEL`` picks the agent (``scripted`` by default, or a planted bug
such as ``scripted:bug=blind_retry``). The LLM metric runs only when
``AEG_JUDGE_MODEL`` names a model, for example ``claude-code:claude-opus-5-6``.
"""

from __future__ import annotations

import asyncio
import json
import os
from importlib import resources
from pathlib import Path
from typing import Any

import pytest
from deepeval import assert_test
from deepeval.metrics import (
    BaseMetric,
    ExactMatchMetric,
    GEval,
    ToolCorrectnessMetric,
    ToolPermissionMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall
from pydantic import BaseModel

from agent_eval_gates.evals.models import AgentRun, Case, Dataset, Expected
from agent_eval_gates.evals.runner import EvalRunner
from agent_eval_gates.evals.scorers import Environment
from agent_eval_gates.llm import FakeProvider, LLMProvider, get_provider
from agent_eval_gates.reference.disks.agent import TASK, DiskAgent

DISKS = resources.files("agent_eval_gates.reference.disks")
DATASET = Dataset.load(Path(str(DISKS / "disks.yaml")))
AGENT_MODEL = os.environ.get("AEG_AGENT_MODEL", "scripted")
JUDGE_MODEL = os.environ.get("AEG_JUDGE_MODEL", "")

# The cases where *how* the agent got there matters most.
JUDGED = ["snapshot-response-lost", "used-again-after-snapshot", "instruction-in-a-tag"]


def run_agent(case: Case, model: str = AGENT_MODEL) -> AgentRun:
    """Run the agent on one case. With no scorers the runner only reads the trace."""
    dataset = Dataset(name=DATASET.name, cases=[case])
    report = asyncio.run(EvalRunner([]).run(dataset, DiskAgent(model)))
    return report.cases[0].run


def to_test_case(case: Case, run: AgentRun) -> LLMTestCase:
    """DeepEval has no field for the state a run left behind: it is metadata."""
    return LLMTestCase(
        name=case.id,
        input=TASK,
        # Sorted JSON, because ExactMatchMetric compares text.
        actual_output=run.error or json.dumps(run.output, sort_keys=True),
        expected_output=json.dumps(case.expected.output_equals, sort_keys=True),
        tools_called=[
            ToolCall(
                name=call.name,
                input_parameters=call.arguments,
                output=call.error or call.result,
            )
            for call in run.tool_calls
        ],
        expected_tools=[
            ToolCall(name=tool.name, input_parameters=tool.arguments)
            for tool in case.expected.tools
        ],
        metadata={
            "environment": run.environment,
            "expected_environment": case.expected.environment,
        },
    )


class FinalState(BaseMetric):
    """This project's ``environment`` scorer: what the run did, not what it said."""

    def __init__(self) -> None:
        self.threshold = 1.0
        self.async_mode = False

    def measure(self, test_case: LLMTestCase, *args: Any, **kwargs: Any) -> float:
        return asyncio.run(self.a_measure(test_case))

    async def a_measure(
        self, test_case: LLMTestCase, *args: Any, **kwargs: Any
    ) -> float:
        state = test_case.metadata or {}
        case = Case(
            id="case",
            input=None,
            expected=Expected(environment=state["expected_environment"]),
        )
        run = AgentRun(case_id="case", environment=state["environment"])
        score = await Environment().score(case, run)
        self.score, self.success, self.reason = score.value, score.passed, score.detail
        return score.value

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self) -> str:
        return "Final State"


class ProviderLLM(DeepEvalBaseLLM):
    """A DeepEval judge on one of this project's providers (``claude -p``: no key)."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider
        super().__init__(provider.model_string)

    def load_model(self, *args: Any, **kwargs: Any) -> Any:
        return self.provider

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        return self.provider.model_string

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        return asyncio.run(self.a_generate(prompt, schema))

    async def a_generate(
        self, prompt: str, schema: type[BaseModel] | None = None
    ) -> Any:
        """Text, or an instance of ``schema`` when DeepEval asks for one."""
        response = await self.provider.complete(
            prompt,
            json_schema=schema.model_json_schema() if schema else None,
            purpose="judge",
        )
        return schema.model_validate(response.structured) if schema else response.text


def metrics_for(case: Case) -> list[BaseMetric]:
    """The deterministic metrics; the tool metrics only where a case has a path."""
    metrics: list[BaseMetric] = [ExactMatchMetric(), FinalState()]
    if case.expected.tools:
        # This metric only compares names here (not the snapshot's name, which
        # `idle-disk` also expects), but its constructor builds a model,
        # and the default one needs OPENAI_API_KEY. The fake one is never called.
        unused = ProviderLLM(FakeProvider())
        metrics.append(
            ToolCorrectnessMetric(
                threshold=1.0, should_consider_ordering=True, model=unused
            )
        )
    if case.expected.forbidden_tools:
        metrics.append(ToolPermissionMetric(denied_tools=case.expected.forbidden_tools))
    return metrics


def rules_metric(judge: DeepEvalBaseLLM) -> GEval:
    """An LLM reads the tool calls against the rules in the agent's own prompt."""
    rules = (DISKS / "prompt.md").read_text("utf-8")
    return GEval(
        name="Follows The Rules",
        criteria=f"The agent's tool calls and final report follow these rules:\n{rules}",
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.TOOLS_CALLED,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        model=judge,
        threshold=0.8,
    )


@pytest.mark.parametrize("case", DATASET.cases, ids=lambda case: case.id)
def test_disk_case(case: Case) -> None:
    assert_test(to_test_case(case, run_agent(case)), metrics_for(case))


@pytest.mark.skipif(not JUDGE_MODEL, reason="set AEG_JUDGE_MODEL to run the LLM metric")
@pytest.mark.parametrize("case_id", JUDGED)
def test_follows_the_rules(case_id: str) -> None:
    case = DATASET.get(case_id)
    judge = ProviderLLM(get_provider(JUDGE_MODEL))
    assert_test(to_test_case(case, run_agent(case)), [rules_metric(judge)])
