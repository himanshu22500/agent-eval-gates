"""The disk cases in DeepEval and promptfoo: what each reports, and who it calls.

Runs both examples in ``examples/integrations/`` on the correct scripted agent
and on one planted bug, and records which checks failed on which cases. With
telemetry switched off, every outside connection goes to a local proxy that
notes the host and refuses it, so the result also lists the hosts each tool
still tried to reach. Needs ``uv`` and Node.js; the first run downloads both tools.

    uv run python benchmarks/eval_tools.py
    uv run python benchmarks/eval_tools.py --judge claude-code:claude-opus-5-6

``--judge`` runs only DeepEval's LLM metric, on its three cases, with that model.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from _common import command_line, write_result

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "integrations"
DEEPEVAL = "4.3.7"
PROMPTFOO = "0.128.0"
AGENTS = {"correct": "scripted", "blind_retry": "scripted:bug=blind_retry"}
NPX = ["npx", "--yes", f"promptfoo@{PROMPTFOO}"]
UV_DEEPEVAL = ["--with", f"deepeval=={DEEPEVAL}", "deepeval"]


@contextmanager
def refusing_proxy() -> Iterator[tuple[dict[str, str], set[str]]]:
    """Environment variables that route traffic here, and the hosts asked for."""
    hosts: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        def refuse(self) -> None:
            hosts.add(self.path.split("://")[-1].split("/")[0].split(":")[0])
            self.send_error(403)

        do_CONNECT = do_GET = do_POST = refuse

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    names = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
    env = {n: url for name in names for n in (name, name.lower())}
    try:
        yield env | {"NO_PROXY": "127.0.0.1,localhost"}, hosts
    finally:
        server.shutdown()


def run(command: list[str], env: dict[str, str], *, cases_failed: int = 0) -> int:
    """The exit code: 0, or the one the tool uses for "some case failed"."""
    done = subprocess.run(
        command, cwd=ROOT, env=os.environ | env, capture_output=True, text=True
    )
    if done.returncode not in (0, cases_failed):
        sys.exit(
            f"{' '.join(command)} exited {done.returncode}:\n"
            + (done.stdout + done.stderr)[-3000:]
        )
    return done.returncode


def deepeval(agent: str, home: Path, env: dict[str, str], test: str) -> dict[str, Any]:
    """One ``deepeval test run``, read from the results file it writes."""
    results = home / f"deepeval-{agent}"
    code = run(
        ["uv", "run", "--offline", *UV_DEEPEVAL, "test", "run"]
        + [f"{EXAMPLES / 'deepeval' / 'test_disk_agent.py'}::{test}"],
        env
        | {
            "AEG_AGENT_MODEL": AGENTS[agent],
            "DEEPEVAL_TELEMETRY_OPT_OUT": "YES",
            "DEEPEVAL_DISABLE_DOTENV": "1",
            "DEEPEVAL_CACHE_FOLDER": str(results / "cache"),
            "DEEPEVAL_HOME": str(results / "home"),
            "DEEPEVAL_RESULTS_FOLDER": str(results),
        },
        cases_failed=1,
    )
    [path] = results.glob("test_run_*.json")
    cases = json.loads(path.read_text(encoding="utf-8"))["testCases"]
    return {
        "exit_code": code,
        "cases": len(cases),
        "failures": {
            case["name"]: [m["name"] for m in case["metricsData"] if not m["success"]]
            for case in cases
            if not case["success"]
        },
        "metrics": {case["name"]: case["metricsData"] for case in cases},
    }


def promptfoo(home: Path, env: dict[str, str]) -> dict[str, Any]:
    """One ``promptfoo eval`` with both agents side by side."""
    out = home / "promptfoo.json"
    config = EXAMPLES / "promptfoo" / "promptfooconfig.yaml"
    code = run(
        [*NPX, "eval", "-c", str(config), "--no-cache", "--no-table", "-o", str(out)],
        env
        | {
            "PROMPTFOO_DISABLE_TELEMETRY": "1",
            "PROMPTFOO_DISABLE_UPDATE": "1",
            "PROMPTFOO_CONFIG_DIR": str(home / "promptfoo"),
            "PROMPTFOO_PYTHON": sys.executable,
            "npm_config_offline": "true",  # npx asks the registry on every run
        },
        cases_failed=100,
    )
    rows = json.loads(out.read_text(encoding="utf-8"))["results"]["results"]
    agents: dict[str, Any] = {}
    for label in AGENTS:
        mine = [row for row in rows if row["provider"]["label"] == label]
        agents[label] = {
            "cases": len(mine),
            "failures": {
                row["testCase"]["description"]: [
                    check["assertion"]["metric"]
                    for check in row["gradingResult"]["componentResults"]
                    if not check["pass"]
                ]
                for row in mine
                if not row["success"]
            },
        }
    return {"exit_code": code, "agents": agents}


def compare(home: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}
    with refusing_proxy() as (env, hosts), ThreadPoolExecutor() as pool:
        runs = {
            a: pool.submit(deepeval, a, home, env, "test_disk_case") for a in AGENTS
        }
        results["deepeval"] = {
            "agents": {agent: future.result() for agent, future in runs.items()},
            "hosts_tried": sorted(hosts),
        }
    for row in results["deepeval"]["agents"].values():
        del row["metrics"]
    with refusing_proxy() as (env, hosts):
        results["promptfoo"] = promptfoo(home, env) | {"hosts_tried": sorted(hosts)}
    return results


def judge(home: Path, model: str) -> dict[str, Any]:
    env = {"AEG_JUDGE_MODEL": model}
    with ThreadPoolExecutor() as pool:
        runs = {
            a: pool.submit(deepeval, a, home, env, "test_follows_the_rules")
            for a in AGENTS
        }
        return {
            agent: {
                name: {key: m[key] for key in ("score", "success", "reason")}
                for name, [m] in future.result()["metrics"].items()
            }
            for agent, future in runs.items()
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judge", metavar="MODEL", default="")
    args = parser.parse_args()
    # Download the pinned tools first: the measured runs can't reach the network.
    run(["uv", "run", *UV_DEEPEVAL, "--version"], {"DEEPEVAL_TELEMETRY_OPT_OUT": "YES"})
    params: dict[str, Any] = {"agents": AGENTS, "deepeval": DEEPEVAL}
    with tempfile.TemporaryDirectory(prefix="aeg-eval-tools-") as tmp:
        if args.judge:
            params["judge"] = args.judge
            results = judge(Path(tmp), args.judge)
        else:
            quiet = {
                "PROMPTFOO_DISABLE_TELEMETRY": "1",
                "PROMPTFOO_DISABLE_UPDATE": "1",
            }
            run([*NPX, "--version"], quiet | {"PROMPTFOO_CONFIG_DIR": f"{tmp}/warm-up"})
            params["promptfoo"] = PROMPTFOO
            results = compare(Path(tmp))
    print(json.dumps(results, indent=2))
    path = write_result(
        "eval_tools",
        label="judge" if args.judge else "",
        params=params,
        results=results,
        command=command_line(),
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
