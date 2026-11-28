"""Shared benchmark plumbing: run metadata and result files.

Every benchmark writes one JSON file to ``benchmarks/results/`` with the
parameters it ran with, the seed, the package version and git commit, and the
hardware, so a number in the README can always be traced to a file, and the
file to a command. ``benchmarks/render_readme.py`` builds the README table
from these files.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).parent / "results"


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(
            ["sysctl", "-n", name], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "machine": platform.machine(),
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    if sys.platform == "darwin":
        info["cpu"] = _sysctl("machdep.cpu.brand_string")
        mem = _sysctl("hw.memsize")
        info["memory_gb"] = round(int(mem) / 2**30) if mem else None
        info["os"] = "macOS " + (platform.mac_ver()[0] or "")
    else:
        info["cpu"] = platform.processor() or None
        try:
            pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            info["memory_gb"] = round(pages / 2**30)
        except (ValueError, OSError):
            info["memory_gb"] = None
        info["os"] = platform.platform()
    info.update(load_avg())
    return info


def load_avg() -> dict[str, Any]:
    """The 1, 5 and 15 minute load averages (``None`` where unavailable)."""
    try:
        one, five, fifteen = (round(x, 2) for x in os.getloadavg())
    except OSError:
        return {"load_avg_1m": None, "load_avg_5m": None, "load_avg_15m": None}
    return {"load_avg_1m": one, "load_avg_5m": five, "load_avg_15m": fifteen}


def hardware_label(hw: dict[str, Any]) -> str:
    parts = [hw.get("cpu") or hw.get("machine"), f"{hw.get('memory_gb')} GB"]
    parts.append(hw.get("os") or hw.get("system"))
    parts.append(f"Python {hw.get('python')}")
    return ", ".join(str(p) for p in parts if p)


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    if not sha:
        return None
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
    ).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def write_result(
    name: str,
    *,
    params: dict[str, Any],
    results: Any,
    command: str,
    label: str = "",
    notes: str = "",
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write ``benchmarks/results/<name>[-<label>].json``. ``meta`` adds keys
    to the run metadata (e.g. the load average when the run started)."""
    from agent_eval_gates import __version__

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": name,
        "label": label,
        "command": command,
        "params": params,
        "results": results,
        "notes": notes,
        "meta": {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "package_version": __version__,
            "git_commit": git_commit(),
            "hardware": hardware(),
            **(meta or {}),
        },
    }
    stem = f"{name}-{label}" if label else name
    path = RESULTS / f"{stem}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def command_line() -> str:
    args = " ".join(sys.argv[1:])
    script = Path(sys.argv[0]).as_posix()
    if "benchmarks/" in script:
        script = "benchmarks/" + script.split("benchmarks/", 1)[1]
    return f"uv run python {script} {args}".strip()
