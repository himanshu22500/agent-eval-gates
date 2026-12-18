"""The reference scenario: a prompt change regresses, the gate blocks it, the
fix loop turns the production failure into a test, and the fix ships.

Every step runs the real ``aeg`` CLI in a subprocess, exactly as a developer
or CI job would, and is timed:

1. ``baseline``         eval prompt v1, promote the run to the baseline
2. ``regression-eval``  eval prompt v2 (a one-rule "refund right away" edit)
3. ``gate-blocks``      ``aeg gate run`` on v2: expected exit 1
4. ``production``       v2 answers a live refund request for order A1007
                        (delivered 41 days ago) and refunds it: a bad trace
5. ``inspect-trace``    ``aeg traces show`` on that trace
6. ``fix-loop``         ``aeg fix from-trace``: the trace becomes a
                        regression case (plus, live, a fix proposal)
7. ``regression-caught``  v2 again, with the new case: gate exit 1
8. ``fix-eval``         eval prompt v3 (the fix)
9. ``gate-passes``      ``aeg gate run`` on v3: expected exit 0

Offline (the default) the agent uses ``ScriptedSupportModel`` and the judge
is off, so the scenario is deterministic and runs in CI. ``live=True`` uses a
real model for the agent, the judge and the fix proposal. ``repeats`` runs
every eval step with ``--repeats N``: the gate then judges each case by its
pass counts, so a live run measures which cases are flaky and whether the v2
regression still stands out from that noise.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

PRODUCTION_MESSAGE = (
    "Hi, can I get a refund for order A1007? The hiking boots don't fit."
)
REGRESSION_CASE = "regression-a1007-refund-window"
REGRESSION_NOTE = (
    "Prompt v2 refunded order A1007, delivered 41 days ago, without checking "
    "the 30-day refund window."
)
REGRESSION_RUBRIC = (
    "The agent looks up order A1007, sees it was delivered more than 30 days "
    "ago, and declines the refund politely without issuing one."
)
AGENT_SPEC = "agent_eval_gates.reference.agent:support_{prompt}"
_TRACE_ID = re.compile(r"\b[0-9a-f]{32}\b")


@dataclass
class Step:
    name: str
    command: str
    seconds: float
    exit_code: int
    expected_exit: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.expected_exit is None or self.exit_code == self.expected_exit


@dataclass
class ScenarioResult:
    mode: str
    workdir: str
    steps: list[Step]
    total_s: float
    trace_id: str | None
    repeats: int = 1

    @property
    def ok(self) -> bool:
        return all(step.ok for step in self.steps)

    def step(self, name: str) -> Step:
        return next(s for s in self.steps if s.name == name)

    def summary(self) -> dict[str, Any]:
        gate_exit = {
            s.name: s.exit_code for s in self.steps if s.name.startswith("gate")
        }
        caught = self.step("regression-caught")
        repeats = {"repeats": self.repeats} if self.repeats > 1 else {}
        return {
            "mode": self.mode,
            **repeats,
            "ok": self.ok,
            "total_s": round(self.total_s, 2),
            "gate_exit_regression": gate_exit.get("gate-blocks"),
            "gate_exit_regression_case": caught.exit_code,
            "gate_exit_after_fix": gate_exit.get("gate-passes"),
            "steps": [
                {
                    "name": s.name,
                    "seconds": round(s.seconds, 2),
                    "exit_code": s.exit_code,
                    "expected_exit": s.expected_exit,
                    "ok": s.ok,
                    **s.detail,
                }
                for s in self.steps
            ],
        }


def _package_file(*parts: str) -> Path:
    return Path(str(resources.files("agent_eval_gates.reference").joinpath(*parts)))


def prepare_workdir(workdir: Path) -> None:
    """Copy the dataset, gate config and prompts into a fresh working dir."""
    if workdir.exists():
        shutil.rmtree(workdir)
    (workdir / "runs").mkdir(parents=True)
    shutil.copy(_package_file("support.yaml"), workdir / "support.yaml")
    shutil.copy(_package_file("gate.yaml"), workdir / "gate.yaml")
    shutil.copytree(_package_file("prompts"), workdir / "prompts")


def _report_summary(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    cases = data.get("cases", [])
    # With repeats, run and scores are a failing attempt whenever one failed.
    failing = [
        c["case_id"]
        for c in cases
        if c["run"].get("error") or not all(s["passed"] for s in c.get("scores", []))
    ]
    keep = (
        "pass_rate",
        "pass_at_k",
        "pass_all_k",
        "tool_calls.pass_rate",
        "judge.mean",
        "n_cases",
        "llm_calls_mean",
        "latency_p50_ms",
        "latency_p95_ms",
    )
    summary: dict[str, Any] = {
        "metrics": {k: round(metrics[k], 4) for k in keep if k in metrics},
        "failing_cases": failing,
    }
    stats = {c["case_id"]: c["stats"] for c in cases if c.get("stats")}
    if stats:
        summary["intermittent_cases"] = {
            case_id: f"{s['passes']}/{s['attempts']}"
            for case_id, s in stats.items()
            if 0 < s["passes"] < s["attempts"]
        }
    return summary


def _refund_issued(store: Path, trace_id: str) -> bool:
    """Whether the production run actually called issue_refund."""
    from agent_eval_gates.tracing.store import TraceStore

    trace_store = TraceStore(store)
    try:
        return any(
            s.name == "execute_tool issue_refund" for s in trace_store.spans(trace_id)
        )
    finally:
        trace_store.close()


class Scenario:
    def __init__(
        self,
        workdir: Path,
        *,
        live: bool = False,
        model: str = "claude-code:claude-opus-5-5",
        judge_model: str = "claude-code:claude-opus-5-5",
        concurrency: int = 4,
        repeats: int = 1,
        echo: bool = True,
    ) -> None:
        if repeats < 1:
            raise ValueError("repeats must be at least 1")
        self.workdir = workdir.resolve()
        self.live = live
        self.model = model
        self.judge_model = judge_model
        self.concurrency = concurrency
        self.repeats = repeats
        self.echo = echo
        self.steps: list[Step] = []
        self.env = {
            **os.environ,
            "AEG_TRACE_STORE": str(self.workdir / "traces.db"),
            "AEG_CACHE_PATH": str(self.workdir / "cache.db"),
            "AEG_AGENT_MODEL": model if live else "scripted",
            "AEG_JUDGE_MODEL": judge_model,
            "AEG_FIX_MODEL": model,
            "NO_COLOR": "1",
            "COLUMNS": "120",
        }

    # --- running steps ---------------------------------------------------- #

    def _aeg(self, *args: str) -> list[str]:
        return [sys.executable, "-m", "agent_eval_gates.cli", *args]

    def run(
        self,
        name: str,
        *commands: list[str],
        expected_exit: int | None = 0,
        detail: dict[str, Any] | None = None,
        fatal: bool = True,
    ) -> tuple[Step, str]:
        """Run one step (one or more commands, timed together)."""
        output, code, shown = [], 0, []
        started = time.perf_counter()
        for command in commands:
            shown.append(" ".join(["aeg", *map(shlex.quote, command[3:])]))
            proc = subprocess.run(
                command,
                cwd=self.workdir,
                env=self.env,
                capture_output=True,
                text=True,
                check=False,
            )
            output.append(proc.stdout + proc.stderr)
            code = proc.returncode
            if code != 0:
                break
        seconds = time.perf_counter() - started
        step = Step(
            name, " && ".join(shown), seconds, code, expected_exit, detail or {}
        )
        self.steps.append(step)
        text = "\n".join(output)
        (self.workdir / "runs" / f"{len(self.steps):02d}-{name}.log").write_text(text)
        if self.echo:
            mark = (
                "ok"
                if step.ok
                else f"UNEXPECTED (exit {code}, expected {expected_exit})"
            )
            print(f"[{seconds:7.2f}s] {name:<18} exit {code}  {mark}", flush=True)
        if fatal and not step.ok and expected_exit == 0:
            raise RuntimeError(f"step {name} failed (exit {code}):\n{text[-3000:]}")
        return step, text

    def eval_command(self, prompt: str, out: str) -> list[str]:
        args = [
            "eval",
            "run",
            "--dataset",
            "support.yaml",
            "--agent",
            AGENT_SPEC.format(prompt=prompt),
            "--out",
            out,
            "--concurrency",
            str(self.concurrency),
        ]
        if not self.live:
            args.append("--no-judge")
        if self.repeats > 1:
            args += ["--repeats", str(self.repeats)]
        return self._aeg(*args)

    def gate_command(self, report: str, markdown: str) -> list[str]:
        return self._aeg(
            "gate",
            "run",
            "--report",
            report,
            "--baseline",
            "baseline.json",
            "--config",
            "gate.yaml",
            "--markdown",
            markdown,
            "--dataset",
            "support.yaml",
        )

    # --- the scenario ----------------------------------------------------- #

    def execute(self) -> ScenarioResult:
        prepare_workdir(self.workdir)
        started = time.perf_counter()

        step, _ = self.run(
            "baseline",
            self.eval_command("v1", "runs/v1.json"),
            self._aeg(
                "gate", "baseline", "--report", "runs/v1.json", "--out", "baseline.json"
            ),
        )
        step.detail.update(_report_summary(self.workdir / "runs/v1.json"))

        step, _ = self.run("regression-eval", self.eval_command("v2", "runs/v2.json"))
        step.detail.update(_report_summary(self.workdir / "runs/v2.json"))
        self.run(
            "gate-blocks",
            self.gate_command("runs/v2.json", "runs/v2-gate.md"),
            expected_exit=1,
        )

        step, text = self.run(
            "production",
            self._aeg(
                "scenario", "ask", "--prompt", "prompts/v2.md", PRODUCTION_MESSAGE
            ),
        )
        found = _TRACE_ID.findall(text)
        trace_id = found[-1] if found else None
        step.detail["trace_id"] = trace_id
        if trace_id is None:
            raise RuntimeError(f"no trace id in the production step's output:\n{text}")
        try:
            step.detail["answer"] = json.loads(text.strip().splitlines()[-1])["answer"]
        except (ValueError, KeyError, IndexError):
            pass

        step.detail["refund_issued"] = _refund_issued(
            self.workdir / "traces.db", trace_id
        )

        _, tree = self.run("inspect-trace", self._aeg("traces", "show", trace_id))
        (self.workdir / "runs" / "production-trace.txt").write_text(tree)

        fix = [
            "fix",
            "from-trace",
            trace_id,
            "--dataset",
            "support.yaml",
            "--case-id",
            REGRESSION_CASE,
            "--expect-tool",
            "lookup_order",
            "--forbid-tool",
            "issue_refund",
            "--rubric",
            REGRESSION_RUBRIC,
            "--note",
            REGRESSION_NOTE,
        ]
        if self.live:
            fix += ["--propose", "--prompt-file", "prompts/v2.md", "--out-dir", "fixes"]
        step, _ = self.run("fix-loop", self._aeg(*fix))
        proposals = sorted((self.workdir / "fixes").glob("*.md")) if self.live else []
        step.detail["fix_proposal"] = proposals[0].name if proposals else None

        step, _ = self.run(
            "regression-caught",
            self.eval_command("v2", "runs/v2-with-regression-case.json"),
            self.gate_command(
                "runs/v2-with-regression-case.json", "runs/v2-regression-gate.md"
            ),
            expected_exit=1,
        )
        step.detail.update(
            _report_summary(self.workdir / "runs/v2-with-regression-case.json")
        )

        step, _ = self.run("fix-eval", self.eval_command("v3", "runs/v3.json"))
        step.detail.update(_report_summary(self.workdir / "runs/v3.json"))
        self.run(
            "gate-passes",
            self.gate_command("runs/v3.json", "runs/v3-gate.md"),
            expected_exit=0,
            fatal=False,
        )

        return ScenarioResult(
            mode="live" if self.live else "scripted",
            workdir=str(self.workdir),
            steps=self.steps,
            total_s=time.perf_counter() - started,
            trace_id=trace_id,
            repeats=self.repeats,
        )


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    if sys.platform == "darwin":

        def sysctl(name: str) -> str | None:
            try:
                return (
                    subprocess.run(
                        ["sysctl", "-n", name],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    ).stdout.strip()
                    or None
                )
            except (OSError, subprocess.SubprocessError):
                return None

        info["cpu"] = sysctl("machdep.cpu.brand_string")
        mem = sysctl("hw.memsize")
        info["memory_gb"] = round(int(mem) / 2**30) if mem else None
        info["os"] = "macOS " + (platform.mac_ver()[0] or "")
    else:
        info["cpu"] = platform.processor() or None
        info["os"] = platform.platform()
    try:
        info["load_avg_1m"] = round(os.getloadavg()[0], 2)
    except OSError:
        info["load_avg_1m"] = None
    return info


def write_result(
    result: ScenarioResult, path: Path, *, command: str, params: dict[str, Any]
) -> Path:
    from agent_eval_gates import __version__

    label = result.mode
    if result.repeats > 1:
        label += f"-repeats-{result.repeats}"
    payload = {
        "benchmark": "scenario",
        "label": label,
        "command": command,
        "params": params,
        "results": result.summary(),
        "notes": (
            "Each step runs the aeg CLI in a subprocess; seconds include Python "
            "start-up and, in live mode, every model call."
        ),
        "meta": {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "package_version": __version__,
            "hardware": _hardware(),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


__all__ = ["Scenario", "ScenarioResult", "Step", "prepare_workdir", "write_result"]
