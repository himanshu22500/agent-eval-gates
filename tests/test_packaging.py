"""Packaging: the installed distribution matches the source tree.

These run against the installed (editable) package, so they catch a version
that isn't single-sourced, a missing ``py.typed``, or a broken entry point
before a release does. The wheel's file list is checked in CI's package job.
"""

from __future__ import annotations

import importlib
from importlib import metadata, resources

import pytest
from typer.testing import CliRunner

import agent_eval_gates
from agent_eval_gates.cli import app

DIST = "agent-eval-gates"


def test_py_typed_marker_ships_in_the_package():
    assert (resources.files("agent_eval_gates") / "py.typed").is_file()


def test_version_is_single_sourced():
    assert metadata.version(DIST) == agent_eval_gates.__version__


def test_metadata_declares_license_and_python():
    meta = metadata.metadata(DIST)
    assert meta["License-Expression"] == "MIT"
    assert "LICENSE" in (meta.get_all("License-File") or [])
    assert meta["Requires-Python"] == ">=3.11"
    assert "Typing :: Typed" in (meta.get_all("Classifier") or [])


def test_aeg_entry_point_resolves_to_the_cli():
    (entry,) = metadata.entry_points(group="console_scripts", name="aeg")
    assert entry.value == "agent_eval_gates.cli:app"
    assert entry.load() is app

    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0, result.output
    for command in ("traces", "eval", "gate", "fix"):
        assert command in result.output


@pytest.mark.parametrize(
    ("module", "names"),
    [
        ("agent_eval_gates.tracing", None),
        ("agent_eval_gates.llm", None),
        (
            "agent_eval_gates.evals.models",
            [
                "SCHEMA_VERSION",
                "Case",
                "Dataset",
                "Expected",
                "ToolExpectation",
                "RunReport",
                "CaseResult",
                "Score",
                "AgentRun",
            ],
        ),
    ],
)
def test_public_api_imports(module: str, names: list[str] | None):
    mod = importlib.import_module(module)
    expected = names if names is not None else list(mod.__all__)
    assert expected, f"{module} exports nothing"
    missing = [name for name in expected if not hasattr(mod, name)]
    assert not missing, f"{module} lacks {missing}"
