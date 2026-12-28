"""`aeg review`: which cases a person labels, and what their labels say about
the judge. No model: verdicts are written down here or come from a fake."""

from __future__ import annotations

import csv
import json
import statistics

import pytest
import yaml
from typer.testing import CliRunner

from agent_eval_gates.cli import app
from agent_eval_gates.evals import cli as eval_cli
from agent_eval_gates.evals.models import (
    AgentRun,
    Attempt,
    Case,
    CaseResult,
    Dataset,
    Expected,
    RunReport,
    Score,
)
from agent_eval_gates.evals.review import (
    COLUMNS,
    HumanLabel,
    build_review,
    read_labels,
    score_review,
    write_review,
)
from agent_eval_gates.evals.scorers import LLMJudge
from agent_eval_gates.evals.stats import cohens_kappa
from agent_eval_gates.llm import FakeProvider

RUBRIC = "Gives the order status."


def attempt(case_id: str, score: int | None, *, line: int = 4, **run) -> Attempt:
    """An attempt the judge scored 1-5, or couldn't judge (``None``)."""
    run = {"output": f"answer {case_id}", "trace_id": f"trace-{case_id}", **run}
    verdict = (
        Score(name="judge", value=0, passed=False, detail="judge error: LLMError: x")
        if score is None
        else Score(
            name="judge",
            value=(score - 1) / 4,
            passed=score >= line,
            detail=f"{score}/5: SECRET reasoning",
        )
    )
    return Attempt(
        run=AgentRun(case_id=case_id, **run),
        scores=[Score(name="no_error", value=1, passed=True), verdict],
    )


def make(scores: dict[str, int | None]) -> tuple[RunReport, Dataset]:
    """A run with these judge scores, and the dataset it used."""
    report = RunReport(
        run_id="run-1",
        dataset="orders",
        agent="support",
        cases=[CaseResult.from_attempts(i, [attempt(i, s)]) for i, s in scores.items()],
    )
    dataset = Dataset(
        name="orders",
        cases=[
            Case(id=i, input=f"where is {i}?", expected=Expected(rubric=RUBRIC))
            for i in scores
        ],
    )
    return report, dataset


def labels(**by_id: str) -> dict[str, HumanLabel]:
    return {case_id: HumanLabel(label, "") for case_id, label in by_id.items()}


# --- export -------------------------------------------------------------------- #


def test_failures_and_borderline_passes_are_all_picked_clear_passes_sampled():
    scores = {f"c{n}": [1, 3, 4, 5, 5, 5, 5, 5, 5, 5][n % 10] for n in range(100)}
    report, dataset = make(scores)
    rows, key = build_review(report, dataset, sample=12, seed=0)

    assert key.population == {"judge_fail": 20, "borderline_pass": 10, "clear_pass": 70}
    by_reason = {
        r: {i for i, x in key.picked.items() if x == r} for r in key.population
    }
    assert by_reason["judge_fail"] == {i for i, s in scores.items() if s < 4}
    assert by_reason["borderline_pass"] == {i for i, s in scores.items() if s == 4}
    assert len(by_reason["clear_pass"]) == 12
    # In the run's order, which says nothing about why a case is there.
    ids = [row["case_id"] for row in rows]
    assert ids == [i for i in scores if i in key.picked]

    # The draw depends on the seed alone.
    assert build_review(report, dataset, sample=12, seed=0) == (rows, key)
    assert build_review(report, dataset, sample=12, seed=1)[1].picked != key.picked
    everything = build_review(report, dataset, sample=1000, seed=0)[1]
    assert everything.picked.keys() == scores.keys()


def test_the_pass_line_is_the_cases_own():
    case = Case(id="a", input="", expected=Expected(rubric=RUBRIC, judge_pass_score=3))
    report, _ = make({"a": 3})
    report.cases = [CaseResult.from_attempts("a", [attempt("a", 3, line=3)])]
    dataset = Dataset(name="orders", cases=[case])
    assert build_review(report, dataset, sample=0, seed=0)[1].picked == {
        "a": "borderline_pass"
    }
    # The same run against a dataset whose pass line moved since.
    case.expected.judge_pass_score = 4
    with pytest.raises(ValueError, match="the dataset changed since the run"):
        build_review(report, dataset, sample=0, seed=0)


def test_the_file_shows_what_the_judge_saw_but_not_its_verdict(tmp_path):
    report, dataset = make({"a": 2, "b": 5})
    run = report.cases[0].run
    run.error = "TimeoutError: too slow"
    run.output = {"status": "unknown"}
    rows, _ = build_review(report, dataset, sample=5, seed=0)
    write_review(tmp_path / "review.csv", rows)

    text = (tmp_path / "review.csv").read_text(encoding="utf-8-sig")
    assert "SECRET" not in text and "/5" not in text and "judge" not in text
    with (tmp_path / "review.csv").open(encoding="utf-8-sig", newline="") as file:
        first, second = csv.DictReader(file)
    assert tuple(first) == COLUMNS
    assert first["input"] == "where is a?" and first["rubric"] == RUBRIC
    assert '"status": "unknown"' in first["output"]
    assert "ended with an error: TimeoutError: too slow" in first["output"]
    assert first["tool_calls"] == "(no tool calls)"
    assert first["label"] == second["label"] == first["note"] == ""


async def test_only_real_verdicts_are_reviewed():
    """The judge scorer's own output, so a change to its wording shows up here."""
    replies = [{"reasoning": "", "score": 1}, RuntimeError("overloaded")]
    judge = LLMJudge(FakeProvider(replies))
    _, dataset = make({"judged": 1, "judge-down": 1, "agent-down": 1})
    results = []
    for case in dataset.cases:
        failed = case.id == "agent-down"
        run = AgentRun(
            case_id=case.id,
            output=None if failed else "shipped",
            error="ToolError: no database" if failed else None,
        )
        score = await judge.score(case, run)
        assert not score.passed and score.value == 0
        results.append(CaseResult(case_id=case.id, run=run, scores=[score]))
    report = RunReport(run_id="r", dataset="orders", agent="support", cases=results)
    _, key = build_review(report, dataset, sample=5, seed=0)
    assert key.picked == {"judged": "judge_fail"}


def test_a_repeated_case_is_reviewed_by_its_first_judged_attempt():
    report, dataset = make({"a": 5})
    report.cases = [
        CaseResult.from_attempts(
            "a",
            [
                attempt("a", None, output="not judged"),
                attempt("a", 5, output="first judged", trace_id="second"),
                attempt("a", 1, output="first failing", trace_id="third"),
            ],
        )
    ]
    (row,), key = build_review(report, dataset, sample=5, seed=0)
    assert row["output"] == "first judged" and key.picked == {"a": "clear_pass"}
    (wrong,) = score_review(report, key, labels(a="fail"), min_kappa=0.6).disagreements
    assert (wrong.judge, wrong.trace_id) == ("pass", "second")


def test_export_needs_verdicts_and_the_runs_own_dataset():
    report, dataset = make({"a": 5})
    dataset.cases[0].expected.rubric = None
    with pytest.raises(ValueError, match="pass the dataset the run used"):
        build_review(report, dataset, sample=5, seed=0)
    report, dataset = make({"a": None})
    with pytest.raises(ValueError, match="no case with a judge verdict"):
        build_review(report, dataset, sample=5, seed=0)


# --- the CSV ------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    ['=HYPERLINK("http://x")', "+1", "-1", "@SUM(1)", "\t=1", "\r\n=1", " =1", "＝1"],
)
def test_no_cell_starts_a_formula(tmp_path, text):
    report, dataset = make({"=id": 2})
    report.cases[0].run.output = text
    dataset.cases[0].input = text
    dataset.cases[0].expected.rubric = f"{text} is fine"
    path = tmp_path / "review.csv"
    rows, key = build_review(report, dataset, sample=0, seed=0)
    write_review(path, rows)
    with path.open(encoding="utf-8-sig", newline="") as file:
        (row,) = csv.DictReader(file)
    guarded = [row[c] for c in ("case_id", "input", "output", "rubric")]
    assert all(cell.startswith("'") for cell in guarded)
    assert row["output"] == "'" + text  # nothing else is changed
    # The id still joins, whether or not the spreadsheet keeps the quote.
    for case_id in ("'=id", "=id"):
        path.write_text(f"case_id,label\n{case_id},fail\n")
        assert read_labels(path, key.picked) == {"=id": HumanLabel("fail", "")}


def test_ordinary_text_is_left_alone(tmp_path):
    text = 'Order 7, "shipped";\n- arrives नमस्ते ✓\n=2'
    report, dataset = make({"a": 2})
    report.cases[0].run.output = text
    write_review(tmp_path / "r.csv", build_review(report, dataset, sample=0, seed=0)[0])
    assert (tmp_path / "r.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    with (tmp_path / "r.csv").open(encoding="utf-8-sig", newline="") as file:
        assert next(csv.DictReader(file))["output"] == text


REVERSED = tuple(reversed(COLUMNS))
REWRITES = {
    "as exported": {},
    "everything quoted, CRLF, BOM": {
        "encoding": "utf-8-sig",
        "quoting": csv.QUOTE_ALL,
        "lineterminator": "\r\n",
    },
    "LF, no BOM, columns reordered": {"columns": REVERSED, "lineterminator": "\n"},
    "CR only": {"lineterminator": "\r"},
    "semicolons": {"delimiter": ";", "columns": REVERSED},
    "tabs": {"delimiter": "\t"},
    "only the columns that matter": {"columns": ("label", "case_id")},
    "Windows code page": {"encoding": "cp1252"},
}


@pytest.mark.parametrize("rewrite", REWRITES.values(), ids=REWRITES.keys())
def test_labels_survive_a_spreadsheet(tmp_path, rewrite):
    options = dict(rewrite)
    columns = options.pop("columns", COLUMNS)
    encoding = options.pop("encoding", "utf-8")
    report, dataset = make({"a": 1, "b": 4, "c": 5, "d": 5, "-e": 2})
    report.cases[0].run.output = 'She said "no, 5 €; sorry",\n\n\tthen left;'
    rows, key = build_review(report, dataset, sample=5, seed=0)
    path = tmp_path / "review.csv"
    write_review(path, rows)

    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    typed = [" Pass ", "FAIL", "", "unsure  ", "\tfail"]
    for row, label in zip(rows, typed, strict=True):
        row["label"] = label
        row["note"] = " wrong; not asked " if label == "FAIL" else ""
    with path.open("w", encoding=encoding, newline="") as file:
        writer = csv.writer(file, **options)
        writer.writerow([f" {c.upper()}" for c in columns])
        writer.writerows([[row[c] for c in columns] for row in rows])
        writer.writerow([])
        writer.writerow([""] * len(columns))

    note = "wrong; not asked" if "note" in columns else ""
    assert read_labels(path, key.picked) == {
        "a": HumanLabel("pass", ""),
        "b": HumanLabel("fail", note),
        "d": HumanLabel("unsure", ""),
        "-e": HumanLabel("fail", ""),
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("case_id,label\na,pass\nb,ok\n", "row 3: 'ok' is not pass, fail or unsure"),
        ("case_id,label\n7,pass\n", "row 2: '7' is not an exported case"),
        ("case_id,label\na,pass\na,fail\n", "row 3: 'a' is labelled twice"),
        ("label,case_id\npass\n", "row 2: '' is not an exported case"),
        ("case_id,verdict\na,pass\n", "no column named label"),
        ("", "not a CSV file"),
        ("case_id,label\n" + "a,x\n" * 7, r"row 6: .* \(and 2 more\)"),
    ],
)
def test_labels_that_cant_be_placed_are_errors(tmp_path, text, message):
    path = tmp_path / "review.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_labels(path, ["a", "b"])


# --- score --------------------------------------------------------------------- #


def _population() -> tuple[dict[str, int | None], dict[str, str]]:
    """1,000 cases with known labels: the judge misses 6 % of clear passes and
    15 % of borderline ones, and wrongly fails 1 in 5 of what it fails."""
    scores: dict[str, int | None] = {}
    truth: dict[str, str] = {}
    groups = [(100, 2, 0.8), (100, 4, 0.15), (800, 5, 0.06)]
    for size, score, fail_share in groups:
        for n in range(size):
            case_id = f"s{score}-{n:03d}"
            scores[case_id] = score
            truth[case_id] = "fail" if n < fail_share * size else "pass"
    return scores, truth


def _judge(scores):
    return {i: "pass" if s >= 4 else "fail" for i, s in scores.items()}


def test_labelling_everything_gives_the_plain_numbers():
    scores, truth = _population()
    report, dataset = make(scores)
    _, key = build_review(report, dataset, sample=1000, seed=0)
    result = score_review(report, key, labels(**truth), min_kappa=0.6)
    judge = _judge(scores)
    same = sum(judge[i] == truth[i] for i in scores)
    assert result.confusion == {
        "pass": {"pass": 837, "fail": 20},
        "fail": {"pass": 63, "fail": 80},
    }
    assert result.agreement == pytest.approx(same / 1000) == pytest.approx(0.917)
    plain = cohens_kappa(list(truth.values()), [judge[i] for i in truth])
    assert result.kappa == pytest.approx(plain, abs=1e-6)
    assert result.false_passes.rate == pytest.approx(63 / 900, abs=1e-6)
    assert result.false_passes.judge_passes == 900
    assert (result.outcome, result.inconclusive) == ("pass", [])


def test_a_sample_estimates_the_whole_run_not_the_file():
    """The file over-samples failures, so counting it is wrong; weights fix it."""
    scores, truth = _population()
    report, dataset = make(scores)
    agreement, kappa, false_passes, in_the_file, covered = [], [], [], [], 0
    for seed in range(60):
        _, key = build_review(report, dataset, sample=100, seed=seed)
        human = labels(**{i: truth[i] for i in key.picked})
        result = score_review(report, key, human, min_kappa=0.6)
        table = result.confusion
        assert result.labelled == 300
        in_the_file.append((table["pass"]["pass"] + table["fail"]["fail"]) / 300)
        agreement.append(result.agreement)
        kappa.append(result.kappa)
        false_passes.append(result.false_passes.rate)
        covered += result.false_passes.low <= 63 / 900 <= result.false_passes.high
    assert statistics.fmean(agreement) == pytest.approx(0.917, abs=0.01)
    assert statistics.fmean(kappa) == pytest.approx(0.612, abs=0.03)
    assert statistics.fmean(false_passes) == pytest.approx(0.07, abs=0.01)
    assert statistics.fmean(in_the_file) < 0.87
    assert covered >= 54  # the 95 % interval holds the truth


def test_weights_by_hand():
    # 10 judge failures all labelled; 40 clear passes of which 10 are, so each
    # stands for 4: 1 false pass counts 4 of 50 cases, 1 false failure 1 of 50.
    scores = {f"f{n}": 1 for n in range(10)} | {f"p{n}": 5 for n in range(40)}
    report, dataset = make(scores)
    _, key = build_review(report, dataset, sample=10, seed=3)
    clear = [i for i, reason in key.picked.items() if reason == "clear_pass"]
    human = {f"f{n}": "fail" for n in range(9)} | {"f9": "pass"}
    human |= dict.fromkeys(clear, "pass") | {clear[0]: "fail"}
    result = score_review(report, key, labels(**human), min_kappa=0.6)
    assert result.agreement == 0.9  # 45 of 50, where the file says 18 of 20
    # p_e: person fail 13/50, judge fail 10/50.
    expected = 0.26 * 0.2 + 0.74 * 0.8
    assert result.kappa == pytest.approx((0.9 - expected) / (1 - expected), abs=1e-6)
    assert result.false_passes.rate == 0.1
    assert result.false_passes.low == pytest.approx(0.0179, abs=1e-4)
    assert result.false_passes.high == pytest.approx(0.4042, abs=1e-4)
    # The dangerous direction comes first.
    assert [(d.case_id, d.judge) for d in result.disagreements] == [
        (clear[0], "pass"),
        ("f9", "fail"),
    ]
    # Fewer labels on the same cases weigh more: 5 of the 10 failures.
    fewer = {i: x for i, x in human.items() if i not in {"f0", "f1", "f2", "f3", "f4"}}
    fewer["f5"] = "unsure"
    result = score_review(report, key, labels(**fewer), min_kappa=0.6)
    assert (result.labelled, result.unsure, result.unlabelled) == (14, 1, 5)
    assert result.coverage["judge_fail"].model_dump() == {
        "run": 10,
        "exported": 10,
        "labelled": 4,
    }
    assert result.agreement == pytest.approx((0.75 * 10 + 0.9 * 40) / 50)


def test_the_limit_decides_when_there_are_enough_labels():
    scores = {f"f{n}": 1 for n in range(12)} | {f"p{n}": 5 for n in range(12)}
    report, dataset = make(scores)
    _, key = build_review(report, dataset, sample=99, seed=0)
    human = {i: "fail" if i[0] == "f" else "pass" for i in scores}
    human |= {"f0": "pass", "p0": "fail"}  # p_o = 22/24, p_e = 1/2
    kappa = 0.833333
    for limit, outcome in [(0.6, "pass"), (kappa, "pass"), (0.84, "fail")]:
        result = score_review(report, key, labels(**human), min_kappa=limit)
        assert (result.kappa, result.outcome) == (kappa, outcome)


@pytest.mark.parametrize(
    ("human", "why", "kappa"),
    [
        # 9 failures labelled is one short.
        (
            {f"f{n}": "fail" for n in range(9)} | {f"p{n}": "pass" for n in range(12)},
            ["too few labels: 9 fail, at least 10 needed"],
            1.0,
        ),
        # A person who passes everything can't show that the judge finds failures.
        (
            dict.fromkeys([*(f"f{n}" for n in range(12)), "p0"], "pass"),
            [
                "too few labels: 0 fail, at least 10 needed",
                "too few of the 12 cases the judge passed are labelled: 1, at least "
                "10 needed",
            ],
            0.0,
        ),
        # Enough labels of both kinds, but nearly all on the judge's failures.
        (
            {f"f{n}": "fail" for n in range(10)}
            | dict.fromkeys(["f10", "f11", *(f"p{n}" for n in range(9))], "pass"),
            [
                "too few of the 12 cases the judge passed are labelled: 9, at least "
                "10 needed"
            ],
            0.833333,
        ),
        # A whole group unlabelled: nobody looked for false passes.
        (
            {f"f{n}": "fail" for n in range(12)} | {"p0": "unsure"},
            [
                "none of the 12 clear passes is labelled, so the whole run can't be "
                "estimated",
                "too few labels: 0 pass, at least 10 needed",
            ],
            None,
        ),
    ],
)
def test_too_little_evidence_is_no_conclusion(human, why, kappa):
    scores = {f"f{n}": 1 for n in range(12)} | {f"p{n}": 5 for n in range(12)}
    report, dataset = make(scores)
    _, key = build_review(report, dataset, sample=99, seed=0)
    result = score_review(report, key, labels(**human), min_kappa=0.0)
    assert (result.outcome, result.inconclusive) == ("inconclusive", why)
    assert result.kappa == kappa
    assert (result.false_passes is None) == (kappa is None)


def test_kappa_is_undefined_when_everything_passed():
    scores = {f"p{n}": 5 for n in range(20)}
    report, dataset = make(scores)
    _, key = build_review(report, dataset, sample=99, seed=0)
    result = score_review(
        report, key, labels(**dict.fromkeys(scores, "pass")), min_kappa=0.6
    )
    assert result.kappa is None and result.agreement == 1.0
    assert result.outcome == "inconclusive"
    assert "both said pass every time" in result.inconclusive[0]

    # No label at all is no conclusion either, not a crash.
    empty = score_review(report, key, {}, min_kappa=0.6)
    assert empty.outcome == "inconclusive" and empty.unlabelled == 20


def test_labels_belong_to_one_run():
    report, dataset = make({"a": 5})
    _, key = build_review(report, dataset, sample=5, seed=0)
    report.run_id = "run-2"
    with pytest.raises(ValueError, match="exported from run run-1"):
        score_review(report, key, labels(a="pass"), min_kappa=0.6)


# --- the commands -------------------------------------------------------------- #


def invoke(*args: str):
    return CliRunner().invoke(app, ["review", *args], env={"COLUMNS": "200"})


@pytest.fixture
def judged_run(tmp_path, monkeypatch):
    """`aeg eval run` with a fake judge: 40 cases, every third one bad, and a
    judge that is wrong about case 0 (a false pass) and case 1."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "review_agent.py").write_text(
        "def orders(n):\n    return f'=order {n} is ' + ('lost' if n % 3 == 0 else 'ok')\n"
    )
    cases = [
        {"id": f"order-{n}", "input": n, "expected": {"rubric": "Finds the order."}}
        for n in range(40)
    ]
    (tmp_path / "orders.yaml").write_text(
        yaml.safe_dump({"name": "orders", "cases": cases})
    )

    def judge(system, prompt, schema):
        if "=order 0 " in prompt:
            return {"reasoning": "Found [it].", "score": 5}
        bad = "lost" in prompt or "=order 1 " in prompt
        return {"reasoning": "Looked at it.", "score": 2 if bad else 5}

    monkeypatch.setattr(eval_cli, "get_provider", lambda model: FakeProvider(judge))
    args = ["-d", "orders.yaml", "-a", "review_agent.py:orders", "--store", ""]
    result = CliRunner().invoke(app, ["eval", "run", *args, "-o", "run.json"])
    assert result.exit_code == 0, result.output
    return tmp_path


def fill_in(path, label):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row | {"label": label(row), "note": "[read] it"})


def test_export_label_score(judged_run):
    export = ["export", "--report", "run.json", "-d", "orders.yaml"]
    result = invoke(*export, "--out", "to-label/review.csv")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "to-label/review.csv: 40 of 40 judged cases to label" in out
    assert "14 of 14 judge failures (all)" in out
    assert "26 of 26 clear passes (drawn at random, seed 0)" in out
    assert "The judge's verdict is not in the file" in out
    command = "aeg review score --labels to-label/review.csv --report run.json"
    assert command in out
    csv_path = judged_run / "to-label" / "review.csv"
    assert "Looked at it" not in csv_path.read_text()

    # Exporting again would wipe the labels.
    again = invoke(*export, "--out", "to-label/review.csv")
    assert again.exit_code == 2 and "may hold labels" in again.output

    score = command.split()[2:]
    nothing = invoke(*score)
    assert nothing.exit_code == 1
    assert "no conclusion: too few labels: 0 pass" in nothing.output

    fill_in(csv_path, lambda row: "Fail" if "lost" in row["output"] else "pass")
    result = invoke(*score, "--json", "out/score.json")
    assert result.exit_code == 0, result.output
    out = result.output
    assert "40 labels: 14 of 14 judge failures, 26 of 26 clear passes" in out
    assert "agreement      95.0% (in the file: 38 of 40)" in out
    assert "Cohen's kappa  0.890" in out
    assert "3.8% of the 26 cases the judge passed, 95% CI 0.7% to 18.9%" in out
    assert "pass, 5/5: Found [it]." in out and "[read] it" in out
    assert "The judge agrees with the person" in out
    saved = json.loads((judged_run / "out" / "score.json").read_text())
    assert saved["outcome"] == "pass" and saved["kappa"] == 0.89011
    assert [d["case_id"] for d in saved["disagreements"]] == ["order-0", "order-1"]
    report = RunReport.load(judged_run / "run.json")
    trace_id = report.case("order-0").run.trace_id
    assert saved["disagreements"][0]["trace_id"] == trace_id and trace_id in out

    strict = invoke(*score, "--min-kappa", "0.95")
    assert strict.exit_code == 1
    assert "kappa 0.890 is below 0.95" in strict.output


def test_usage_errors_exit_2(judged_run):
    export = ["export", "--report", "run.json", "-d", "orders.yaml"]
    assert invoke(*export[:3], "-d", "no.yaml").exit_code == 2
    assert invoke(*export, "--sample", "-1").exit_code == 2
    assert invoke(*export).exit_code == 0
    score = ["score", "--report", "run.json", "--labels"]

    (judged_run / "review.csv").rename(judged_run / "done.csv")
    result = invoke(*score, "done.csv")
    assert result.exit_code == 2 and "no key file at done.key.json" in result.output
    key = ["--key", "review.key.json"]
    assert invoke(*score, "done.csv", *key).exit_code == 1  # found, but no labels
    assert invoke(*score, "gone.csv", *key).exit_code == 2
    assert invoke(*score, "done.csv", "--key", "done.csv").exit_code == 2

    fill_in(judged_run / "done.csv", lambda row: "good")
    result = invoke(*score, "done.csv", *key)
    assert result.exit_code == 2
    assert "row 2: 'good' is not pass, fail or unsure" in result.output
