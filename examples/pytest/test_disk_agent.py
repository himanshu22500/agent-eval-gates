"""Agent evals as pytest tests, offline: the disk agent on its scripted model.

    pytest examples/pytest                 # one test per case in disks.yaml
    pytest examples/pytest -k timeout      # the cases tagged "timeout"

To see a failure, give the agent a bug: ``DiskAgent("scripted:bug=blind_retry")``
reports the right disks but leaves two snapshots of one behind, which only the
``environment`` check notices.
"""

from pathlib import Path

import pytest

from agent_eval_gates.reference.disks.agent import DiskAgent
from agent_eval_gates.testing import eval_cases

# A relative path would start at the directory pytest is run from.
DATASET = Path(__file__).with_name("disks.yaml")


@pytest.fixture
def agent():
    return DiskAgent("scripted")


@eval_cases(DATASET)
def test_disk_agent(aeg_case, agent):
    aeg_case.check(agent)


@eval_cases(DATASET, repeats=3)
async def test_disk_agent_repeated(aeg_case, agent):
    # A real model does not answer the same way every time. For one that is
    # allowed to fail now and then, add min_passes=2.
    result = aeg_case.check(agent)
    assert all(len(a.run.tool_calls) <= 12 for a in result.all_attempts)
