"""``agent_eval_gates.testing``: dataset cases as pytest tests.

Each test runs a real inner pytest session (the ``pytester`` fixture) on a
small file, the way a user's project would.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

from agent_eval_gates import testing
from agent_eval_gates.tracing import agent_span
from agent_eval_gates.tracing.store import TraceStore

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "pytest"

DATASET = """
name: orders
cases:
  - id: shipped
    tags: [status, skip]
    input: A1
    expected: {output_contains: [shipped], tools: [lookup_order]}
  - id: pending
    tags: [status]
    input: B2
    expected: {output_contains: [pending], tools: [lookup_order]}
  - id: greeting
    tags: [small-talk]
    input: hi
    expected: {output_contains: [hello], forbidden_tools: [lookup_order]}
"""

AGENT = """
import asyncio
import itertools
from agent_eval_gates.tracing import tool

ORDERS = {"A1": "shipped", "B2": "pending"}

@tool()
def lookup_order(order_id):
    return ORDERS[order_id]

def answer(text):
    return f"It is {lookup_order(text)}." if text in ORDERS else "Hello!"

async def answer_async(text):
    await asyncio.sleep(0)
    return answer(text)

def lost_order(text):
    ORDERS.clear()
    return answer(text)

class Session:
    async def __aenter__(self):
        self.loop = asyncio.get_running_loop()
        return self.ask
    async def __aexit__(self, *exc):
        pass
    async def ask(self, text):
        assert asyncio.get_running_loop() is self.loop
        return answer(text)

def flaky(good, bad=1):
    # Thread-safe: attempts of one case run at the same time.
    calls = itertools.count()
    return lambda text: answer(text) if next(calls) % (good + bad) < good else "?"
"""

NO_ASYNC_PLUGIN = ("-p", "no:asyncio", "-p", "no:anyio")
PYTEST_ASYNCIO = (
    *("-o", "asyncio_mode=auto"),
    *("-o", "asyncio_default_fixture_loop_scope=function"),
)


@pytest.fixture
def project(pytester, monkeypatch):
    """A project with a dataset and an agent; returns a runner for one test file."""
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    pytester.makefile(".yaml", orders=DATASET)
    pytester.makepyfile(orders_agent=AGENT)

    def run(source: str, *args: str, plugins=NO_ASYNC_PLUGIN) -> pytest.RunResult:
        header = "import orders_agent as agents\n"
        header += "from agent_eval_gates.testing import eval_cases\n"
        pytester.makepyfile(test_orders=header + source)
        # Any warning the plugin causes is a failure.
        return pytester.runpytest("-W", "error", "--strict-markers", *plugins, *args)

    return run


SIMPLE = """
@eval_cases("orders.yaml")
def test_orders(aeg_case):
    aeg_case.check(agents.answer)
"""


# --- selecting tests ------------------------------------------------------------ #


def test_every_case_is_a_test_named_after_its_id(project):
    result = project(SIMPLE, "-v")
    result.assert_outcomes(passed=3)
    result.stdout.fnmatch_lines(
        [
            f"test_orders.py::test_orders[[]{case}[]] PASSED*"
            for case in ("shipped", "pending", "greeting")
        ]
    )


@pytest.mark.parametrize(
    ("expression", "passed"),
    [
        ("status", 2),  # a tag; one of the two cases is also tagged "skip"
        ("small-talk", 1),
        ("not status", 1),
        ("pending", 1),  # a case id
        ("orders", 3),  # the test's name still works
    ],
)
def test_k_selects_by_tag_and_by_id(project, expression, passed):
    result = project(SIMPLE, "-k", expression)
    result.assert_outcomes(passed=passed, deselected=3 - passed)


def test_a_module_keeps_the_plugins_it_names_itself(project, pytester):
    pytester.makepyfile(
        my_plugin="import pytest\n@pytest.fixture\ndef name(): return 'answer'"
    )
    result = project(
        """
pytest_plugins = "my_plugin"

class TestOrders:
    @eval_cases("orders.yaml")
    def test_orders(self, aeg_case, name):
        aeg_case.check(getattr(agents, name))
""",
        "-k",
        "status",
    )
    result.assert_outcomes(passed=2, deselected=1)


# --- failures ------------------------------------------------------------------- #


def test_failure_says_what_failed_and_how_to_run_it(project):
    result = project(
        """
@eval_cases("orders.yaml")
def test_orders(aeg_case):
    aeg_case.check(lambda text: agents.answer("B2") + agents.answer("B2"))
"""
    )
    result.assert_outcomes(passed=1, failed=2)
    result.stdout.fnmatch_lines(
        [
            "aeg_case = <EvalCase shipped, input 'A1'>",
            ">   *aeg_case.check(lambda text: *",
            "E  *AssertionError: contains failed",
            "E  *  contains: missing: 'shipped'",
            "E  *  output: It is pending.It is pending.",
            "E  *  tools: lookup_order x2",
            "E  *Run it alone: pytest 'test_orders.py::test_orders[[]shipped[]]'",
            "E  *AssertionError: contains, tool_calls failed",
            "E  *  tool_calls: forbidden called: lookup_order (2x)",
        ]
    )
    # No store, so no trace to look up; and none of our own frames.
    result.stdout.no_fnmatch_line("*trace:*")
    result.stdout.no_fnmatch_line("*testing.py*")


def test_an_agent_that_raises_fails_the_test_with_its_error(project):
    result = project(
        """
@eval_cases("orders.yaml")
def test_orders(aeg_case):
    aeg_case.check(agents.lost_order)

@eval_cases("orders.yaml")
def test_error(aeg_case):
    def broken(text):
        agents.lookup_order("nope")
    aeg_case.check(broken)
""",
        "-k",
        "test_error and shipped",
    )
    result.assert_outcomes(failed=1, deselected=5)
    result.stdout.fnmatch_lines(
        [
            "E  *AssertionError: no_error, contains failed",
            "E  *  no_error: KeyError: 'nope'",
            "E  *  tools: lookup_order (error)",
        ]
    )


def test_the_printed_command_runs_the_case_from_any_directory(
    project, pytester, monkeypatch
):
    pytester.makeini("[pytest]")  # fixes pytest's root directory
    pytester.mkdir("sub")
    source = SIMPLE.replace('"orders.yaml"', "__file__[:-14] + 'orders.yaml'")
    source = source.replace("agents.answer", "str")
    monkeypatch.syspath_prepend(pytester.path)
    monkeypatch.chdir(pytester.path / "sub")
    result = project(source, "..")
    result.assert_outcomes(failed=3)

    # In CI, pytest prints a failure's whole message in its summary once more.
    printed = re.findall(r"Run it alone: pytest (.+)", result.stdout.str())
    commands = list(dict.fromkeys(printed))
    assert len(commands) == 3
    again = pytester.runpytest(*NO_ASYNC_PLUGIN, *shlex.split(commands[1]))
    again.assert_outcomes(failed=1)
    again.stdout.fnmatch_lines(["*test_orders[[]pending[]]*"])


def test_last_failed_reruns_only_the_failed_case(project):
    source = """
@eval_cases("orders.yaml")
def test_orders(aeg_case):
    aeg_case.check(lambda text: "Hello!")
"""
    project(source).assert_outcomes(passed=1, failed=2)
    project(source, "--lf").assert_outcomes(failed=2)


def test_junit_xml_has_one_testcase_per_case_with_the_message(project, pytester):
    project(SIMPLE.replace("agents.answer", "lambda t: 'Hello!'"), "--junitxml=r.xml")
    cases = {
        case.get("name"): case.find("failure")
        for case in ElementTree.parse(pytester.path / "r.xml").iter("testcase")
    }
    assert list(cases) == [
        "test_orders[shipped]",
        "test_orders[pending]",
        "test_orders[greeting]",
    ]
    assert cases["test_orders[greeting]"] is None
    failure = cases["test_orders[shipped]"]
    assert "contains, tool_calls failed" in failure.get("message")
    assert "missing: lookup_order" in failure.get("message")
    assert "tools: none called" in failure.text


# --- repeats -------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("options", "good", "outcome"),
    [
        ("repeats=3", 2, "failed"),  # by default every attempt must pass
        ("repeats=3, min_passes=2", 2, "passed"),
        ("repeats=3, min_passes=2", 1, "failed"),
    ],
)
def test_min_passes_of_the_repeats_must_pass(project, options, good, outcome):
    result = project(
        f"""
@eval_cases("orders.yaml", {options})
def test_orders(aeg_case):
    result = aeg_case.check(agents.flaky({good}, bad=3 - {good}))
    assert (result.passes, result.n_attempts) == ({good}, 3)
""",
        "-k",
        "shipped",
    )
    result.assert_outcomes(**{outcome: 1}, deselected=2)
    if outcome == "failed":
        needed = 2 if "min_passes" in options else 3
        result.stdout.fnmatch_lines(
            [
                f"E  *contains, tool_calls failed: {good} of 3 attempts passed, "
                f"{needed} needed",
                f"E  *  contains ({3 - good} of 3 attempts): missing: 'shipped'",
                "E  *First failing attempt:",
                "E  *  output: [?]",
            ]
        )


# --- sync and async ------------------------------------------------------------- #


@pytest.mark.parametrize(
    "plugins", [NO_ASYNC_PLUGIN, PYTEST_ASYNCIO], ids=["no plugin", "pytest-asyncio"]
)
@pytest.mark.parametrize("test", ["def", "async def"])
def test_sync_and_async_tests_and_agents(project, plugins, test):
    result = project(
        f"""
import pytest

@pytest.mark.parametrize("agent", [agents.answer, agents.answer_async, agents.Session()])
@eval_cases("orders.yaml", repeats=2)
{test} test_orders(aeg_case, agent):
    result = aeg_case.check(agent)
    assert bool(result.run.tool_calls) == (aeg_case.case.id != "greeting")

@eval_cases("orders.yaml")
{test} test_wrong(aeg_case):
    aeg_case.check(lambda text: "?")
""",
        plugins=plugins,
    )
    result.assert_outcomes(passed=9, failed=3)
    result.stdout.fnmatch_lines(["E  *AssertionError: contains, tool_calls failed"])


def test_an_async_plugin_keeps_running_async_tests(project):
    """Its fixtures live on its loop, so the test must run there too."""
    result = project(
        """
import asyncio, pytest_asyncio

@pytest_asyncio.fixture
async def loop():
    return asyncio.get_running_loop()

@eval_cases("orders.yaml")
async def test_orders(aeg_case, loop):
    aeg_case.check(agents.answer_async)
    assert asyncio.get_running_loop() is loop
""",
        plugins=PYTEST_ASYNCIO,
    )
    result.assert_outcomes(passed=3)


# --- traces --------------------------------------------------------------------- #


def test_failure_names_the_trace_in_the_store(project, trace_db):
    result = project(SIMPLE.replace("agents.answer", "agents.lost_order"))
    result.assert_outcomes(passed=1, failed=2)
    found = re.search(r"trace: aeg traces show (\w+) --store (\S+)", str(result.stdout))
    assert found is not None and found[2] == str(trace_db)
    store = TraceStore(trace_db)
    names = [span.name for span in store.spans(found[1])]
    store.close()
    assert "eval case shipped" in names


def test_attempts_do_not_join_a_span_around_the_test(project):
    """Attempts that share a trace would lose each other's tool calls."""
    with agent_span("a tracing pytest plugin"):
        result = project(
            """
import asyncio

async def slow(text):
    await asyncio.sleep(0.001)
    return agents.answer(text)

@eval_cases("orders.yaml", repeats=3)
def test_orders(aeg_case):
    result = aeg_case.check(slow)
    assert len({a.run.trace_id for a in result.attempts}) == 3
"""
        )
    result.assert_outcomes(passed=3)


# --- the judge ------------------------------------------------------------------ #

RUBRIC = """
import pytest
from agent_eval_gates.llm.fake import FakeProvider

@eval_cases("rubric.yaml", judge={judge})
def test_tone(aeg_case):
    aeg_case.check(agents.answer)
"""


@pytest.fixture
def rubric(pytester):
    pytester.makefile(
        ".yaml",
        rubric="cases: [{id: tone, input: hi, expected: {rubric: Be polite.}}]",
    )


def test_without_a_judge_no_model_is_called_and_a_warning_says_so(
    project, rubric, monkeypatch
):
    # A judge model set for the command line must not switch it on here.
    monkeypatch.setenv("AEG_JUDGE_MODEL", "claude-code:claude-opus-5-6")
    result = project(RUBRIC.format(judge=None), "-W", "default")
    result.assert_outcomes(passed=1, warnings=1)
    result.stdout.fnmatch_lines(["*eval_cases() has no judge: judge*"])


def test_a_judge_scores_the_rubric(project, rubric):
    judge = "FakeProvider([{'reasoning': 'Curt.', 'score': 2}])"
    result = project(RUBRIC.format(judge=judge))
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["E  *  judge: 2/5: Curt."])


def test_a_judge_can_be_a_model_string(project, rubric):
    # conftest.py points the CLI at a missing binary, so the call fails.
    result = project(RUBRIC.format(judge="'claude-code:claude-opus-5-6'"))
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["E  *  judge: judge error: *"])


# --- mistakes in the test file -------------------------------------------------- #


@pytest.mark.parametrize(
    ("dataset", "message"),
    [
        ("nope.yaml", "can't read dataset */nope.yaml: *No such file*"),
        ("typo.yaml", "can't read dataset */typo.yaml: *"),
        ("empty.yaml", "dataset */empty.yaml has no cases"),
    ],
)
def test_a_bad_dataset_is_a_collection_error(project, pytester, dataset, message):
    pytester.makefile(".yaml", typo="cases: [{id: a, imput: x}]", empty="cases: []")
    result = project(SIMPLE.replace("orders.yaml", dataset))
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*ERROR collecting test_orders.py*", message])
    result.stdout.no_fnmatch_line("*Traceback*")


@pytest.mark.parametrize(
    "options", [{"repeats": 0}, {"min_passes": 0}, {"repeats": 2, "min_passes": 3}]
)
def test_impossible_repeats_are_refused(options):
    with pytest.raises(ValueError, match="must be"):
        testing.eval_cases("orders.yaml", **options)


# --- the package and the example ------------------------------------------------- #


def test_the_command_line_works_without_pytest():
    code = "import sys; sys.modules['pytest'] = None; import agent_eval_gates.cli"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_example_passes_and_catches_a_bug(pytester):
    test_file = (EXAMPLE / "test_disk_agent.py").read_text(encoding="utf-8")
    pytester.makefile(".yaml", disks=(EXAMPLE / "disks.yaml").read_text("utf-8"))
    pytester.makepyfile(test_disk_agent=test_file)
    pytester.runpytest(*NO_ASYNC_PLUGIN).assert_outcomes(passed=6)

    broken = test_file.replace('"scripted")', '"scripted:bug=blind_retry")')
    assert broken != test_file
    pytester.makepyfile(test_disk_agent=broken)
    result = pytester.runpytest(*NO_ASYNC_PLUGIN, "-k", "timeout")
    result.assert_outcomes(failed=2, deselected=4)
    result.stdout.fnmatch_lines(["E  *  environment: snapshots: expected *"])
