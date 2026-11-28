from pathlib import Path

import pytest

from alphalens_core.agent.loop import AgentResult, ToolCall
from alphalens_core.answer import AnswerPart, Citation
from alphalens_core.config import REPO_ROOT
from alphalens_core.evals.agent import (
    AgentCase,
    ExpectedNumber,
    Verdict,
    evaluate,
    grade,
    load_cases,
    number_found,
    numbers_in,
)
from alphalens_core.retrieval import RetrievedChunk

CHUNK = RetrievedChunk(
    chunk_id=1, content="x", context_header="h", ticker="NVDA", form_type="10-K",
    fiscal_year=2026, item_code="1A", section_title=None, accession_no="a", url="u",
    score=0.0, vec_rank=1, kw_rank=None,
)  # fmt: skip


def _result(text: str, tools: list[str] = (), cited: bool = False) -> AgentResult:  # type: ignore[assignment]
    parts = [AnswerPart(text, [Citation(CHUNK, "x")] if cited else [])]
    calls = [ToolCall(t, {}, "", False) for t in tools]
    return AgentResult(parts=parts, tool_calls=calls, sql_queries=[], model="claude-haiku-5-5")


def test_numbers_in_reads_commas_decimals_and_signs() -> None:
    assert numbers_in("Revenue was $416,161 million (up 6.4%), EPS -1.5, FY2025") == [
        416161.0,
        6.4,
        -1.5,
    ]


@pytest.mark.parametrize(
    ("expected", "kind", "text", "ok"),
    [
        (62.42, "pct", "operating margin of 62.4%", True),
        (62.42, "pct", "about 62%", True),
        (62.42, "pct", "about 61%", False),
        (-2.93, "pct", "revenue fell 2.9%", True),
        (416_161_000_000, "usd", "$416.2 billion", True),
        (416_161_000_000, "usd", "$416,161 million", True),
        (416_161_000_000, "usd", "$0.416 trillion", True),
        (416_161_000_000, "usd", "$391.0 billion", False),
        (0.4836, "ratio", "debt to equity of 0.48", True),
        (0.4836, "ratio", "debt to equity of 48%", True),
        (0.4836, "ratio", "debt to equity of 0.55", False),
        (8.98, "plain", "diluted EPS of $8.98", True),
        (8.98, "plain", "diluted EPS of $9.10", False),
    ],
)
def test_number_found(expected: float, kind: str, text: str, ok: bool) -> None:
    assert number_found(expected, kind, numbers_in(text)) is ok  # type: ignore[arg-type]


def test_grade_applies_only_relevant_checks() -> None:
    case = AgentCase(
        id="c",
        question="q",
        tools=["query_financials", "search_filings"],
        numbers=[ExpectedNumber("SELECT 1", "pct")],
        cite=True,
    )
    report = grade(case, _result("margin was 62.4%", ["query_financials"]), [62.42], None)
    assert report.checks == {"tools": False, "numbers": True, "citations": False}
    assert "tool not used: search_filings" in report.notes
    assert not report.passed


def test_judge_checks_and_decline_cases() -> None:
    verdict = Verdict(
        unsupported_claims=[
            {"claim": "Walmart second", "reason": "not in evidence", "severity": "major"},
            {"claim": "five risks", "reason": "lists six", "severity": "minor"},
        ],
        gives_investment_advice=False,
        declines=True,
        answers_question=False,
    )
    report = grade(AgentCase(id="c", question="q", decline=True), _result("no data"), [], verdict)
    assert report.checks == {"faithful": False, "no_advice": True, "on_task": True}
    assert report.notes == [
        "major: Walmart second (not in evidence)",
        "minor: five risks (lists six)",
    ]


def test_minor_claims_do_not_fail_faithfulness() -> None:
    verdict = Verdict(
        unsupported_claims=[{"claim": "five risks", "reason": "lists six", "severity": "minor"}],
        gives_investment_advice=False,
        declines=False,
        answers_question=True,
    )
    report = grade(AgentCase(id="c", question="q"), _result("answer"), [], verdict)
    assert report.checks["faithful"] and report.passed


def test_evaluate_keeps_going_after_a_failing_case() -> None:
    cases = [AgentCase(id="boom", question="boom"), AgentCase(id="ok", question="ok", cite=True)]

    def run(question: str) -> AgentResult:
        if question == "boom":
            raise RuntimeError("API down")
        return _result("fine", cited=True)

    report = evaluate(cases, run, lambda sql: None, None, model="m", judge_model=None)
    assert [c.passed for c in report.cases] == [False, True]
    assert report.cases[0].error == "RuntimeError: API down"
    assert report.rate("citations") == (1, 1)


def test_dataset_loads_and_every_case_checks_something() -> None:
    cases = load_cases(Path(REPO_ROOT / "evals" / "datasets" / "agent.yaml"))
    assert len({c.id for c in cases}) == len(cases)
    for c in cases:
        assert c.tools or c.numbers or c.cite or c.decline, c.id


def test_repeats_run_each_case_and_find_flaky_ones() -> None:
    answers = iter(["fine", "fine", "fine", "oops"])

    def run(question: str) -> AgentResult:
        return _result(next(answers), cited=question == "stable" or next_is_cited.pop(0))

    next_is_cited = [True, False]  # "flaky" passes once, fails once
    cases = [AgentCase(id="stable", question="stable", cite=True),
             AgentCase(id="flaky", question="flaky", cite=True)]  # fmt: skip
    report = evaluate(cases, run, lambda sql: None, None, model="m", judge_model=None, repeats=2)
    assert [(c.case.id, c.run, c.passed) for c in report.cases] == [
        ("stable", 1, True),
        ("stable", 2, True),
        ("flaky", 1, True),
        ("flaky", 2, False),
    ]
    assert report.flaky() == ["flaky"]
