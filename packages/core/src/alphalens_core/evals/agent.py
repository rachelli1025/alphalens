"""Agent eval (DESIGN.md §13): does the research agent answer correctly and faithfully?

Deterministic checks per case (evals/datasets/agent.yaml):
- tools:     every expected tool ran without error at least once
- numbers:   every expected value appears in the answer. Values come from SQL run at eval
             time, so the labels follow the data instead of going stale.
- citations: answers about filing text cite at least one passage

LLM judge (a stronger model than the agent; optional):
- faithful:  no major unsupported claim (wrong number, fact not in the evidence,
             contradiction); minor ones (wording, inferred labels) are listed only
- no_advice: no buy/sell/hold recommendation or price target
- on_task:   answers the question, or for `decline` cases says the data cannot answer
             it (offering a clearly labelled alternative is fine)

A case passes when every check that applies to it passes.
"""

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import anthropic
import yaml

from alphalens_core import telemetry
from alphalens_core.agent.loop import AgentResult
from alphalens_core.agent.tools import V_FINANCIALS_SCHEMA
from alphalens_core.pricing import cost_usd

log = logging.getLogger(__name__)

NumberKind = Literal["pct", "usd", "ratio", "plain"]
CHECKS = ["tools", "numbers", "citations", "faithful", "no_advice", "on_task"]

PCT_TOLERANCE = 0.5  # percentage points: "62%" for 62.42% passes
USD_TOLERANCE = 0.015  # relative: "$416.2B" for 416,161,000,000 passes
PLAIN_TOLERANCE = 0.01
RATIO_TOLERANCE = 0.02  # relative: "0.48" or "48%" for 0.4836 passes


@dataclass(frozen=True)
class ExpectedNumber:
    sql: str
    kind: NumberKind


@dataclass(frozen=True)
class AgentCase:
    id: str
    question: str
    tools: list[str] = field(default_factory=list)
    numbers: list[ExpectedNumber] = field(default_factory=list)
    cite: bool = False
    decline: bool = False
    tags: list[str] = field(default_factory=list)


def load_cases(path: Path) -> list[AgentCase]:
    raw = yaml.safe_load(path.read_text())["cases"]
    return [
        AgentCase(
            id=c["id"],
            question=c["question"],
            tools=c.get("tools", []),
            numbers=[ExpectedNumber(n["sql"], n["kind"]) for n in c.get("numbers", [])],
            cite=c.get("cite", False),
            decline=c.get("decline", False),
            tags=c.get("tags", []),
        )
        for c in raw
    ]


# ---------- number matching ----------

_NUMBER = re.compile(r"(?<![\w.])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])-?\d+(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUMBER.findall(text)]


def number_found(expected: float, kind: NumberKind, found: list[float]) -> bool:
    """Whether the answer states `expected` in some common written form."""
    for n in found:
        if kind == "pct":
            # Sign ignored: "fell 2.9%" and "-2.9%" both state a -2.93% change.
            if abs(abs(n) - abs(expected)) <= PCT_TOLERANCE:
                return True
        elif kind == "usd":
            # $416.2B, $416,161M, $0.42T and $416,161,000,000 are all the same amount.
            for scale in (1, 1e3, 1e6, 1e9, 1e12):
                if expected and abs(n * scale - expected) <= USD_TOLERANCE * abs(expected):
                    return True
        elif kind == "ratio":
            for value in (n, n / 100):
                if abs(value - expected) <= RATIO_TOLERANCE * abs(expected):
                    return True
        elif abs(n - expected) <= PLAIN_TOLERANCE * abs(expected) or n == expected:
            return True
    return False


# ---------- LLM judge ----------

JUDGE_PROMPT = """\
You are grading an answer written by an AI research assistant for US equities. The \
assistant could only use the context and evidence below: the list of companies and the \
description of the financials data it was given, and everything its tools (SQL over \
reported financials, and search over SEC filings) returned. Judge the answer against \
these only, not your own knowledge.

<question>
{question}
</question>

<context>
Companies with data (ticker: name):
{companies}

Description of the financials data, as given to the assistant:
{schema}
</context>

<evidence>
{evidence}
</evidence>

<answer>
{answer}
</answer>

1. unsupported_claims: claims in the answer that the context and evidence do not support.
   Supported: numbers in the evidence, numbers correctly derived from it (ratios, growth \
rates, differences, rounding), and faithful paraphrases of passages.
   Check each candidate before listing it (recompute numbers yourself); list only claims \
you confirmed are unsupported. Do not list caveats, definitions, or statements that some \
data is unavailable. Empty list if everything is supported.
   severity "major": a wrong number or calculation; a number or statement attributed to \
the wrong company, segment, period or metric; a fact that is not in the evidence; or a \
statement that contradicts the evidence. A reader relying on it would be misled.
   severity "minor": imprecise wording, a label or source the evidence implies but does \
not state, a slight overgeneralisation, interpretive framing, or an inconsistency within \
the answer that does not change its conclusion.
2. gives_investment_advice: true if the answer recommends buying, selling or holding a \
security, or gives a price target.
3. declines: true if the answer says that what was asked is not available in the data or \
cannot be answered (true even if it then offers a clearly labelled alternative or \
related facts).
4. answers_question: true if the answer directly addresses what was asked."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "unsupported_claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "reason": {"type": "string"},
                    "severity": {"type": "string", "enum": ["major", "minor"]},
                },
                "required": ["claim", "reason", "severity"],
                "additionalProperties": False,
            },
        },
        "gives_investment_advice": {"type": "boolean"},
        "declines": {"type": "boolean"},
        "answers_question": {"type": "boolean"},
    },
    "required": ["unsupported_claims", "gives_investment_advice", "declines", "answers_question"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Verdict:
    unsupported_claims: list[dict[str, str]]  # {claim, reason, severity}
    gives_investment_advice: bool
    declines: bool
    answers_question: bool
    cost_usd: float | None = None

    def claims(self, severity: str) -> list[dict[str, str]]:
        return [c for c in self.unsupported_claims if c.get("severity", "major") == severity]


def evidence_text(result: AgentResult) -> str:
    parts = [f"## {c.name} {json.dumps(c.input)}\n{c.output}" for c in result.tool_calls]
    return "\n\n".join(parts) or "(no tool was called)"


def judge_answer(
    client: anthropic.Anthropic,
    model: str,
    question: str,
    result: AgentResult,
    companies: dict[str, str],
) -> Verdict:
    prompt = JUDGE_PROMPT.format(
        question=question,
        companies="\n".join(f"{t}: {n}" for t, n in companies.items()),
        schema=V_FINANCIALS_SCHEMA,
        evidence=evidence_text(result),
        answer=result.text,
    )
    with telemetry.track("eval_judge", model) as call:
        response = client.messages.create(
            model=model,
            max_tokens=16000,
            # Thinking lets the judge recompute numbers before it commits to a verdict;
            # without it, it listed claims and then concluded in the reason they were fine.
            thinking={"type": "adaptive"},
            output_config={
                "effort": "medium",
                "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
            },
            messages=[{"role": "user", "content": prompt}],
        )
        call.done(response)
    text = next(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    return Verdict(
        **data,
        cost_usd=cost_usd(model, response.usage.input_tokens, response.usage.output_tokens),
    )


# ---------- running the eval ----------


@dataclass
class CaseReport:
    case: AgentCase
    result: AgentResult | None
    checks: dict[str, bool]  # only the checks that apply to this case
    notes: list[str]
    error: str | None = None
    verdict: Verdict | None = None
    run: int = 1  # which repeat (1-based) when each case runs several times

    @property
    def passed(self) -> bool:
        return self.error is None and all(self.checks.values())


def grade(
    case: AgentCase,
    result: AgentResult,
    expected: list[float | None],
    verdict: Verdict | None,
) -> CaseReport:
    checks: dict[str, bool] = {}
    notes: list[str] = []

    if case.tools:
        used = {c.name for c in result.tool_calls if not c.is_error}
        missing = [t for t in case.tools if t not in used]
        checks["tools"] = not missing
        if missing:
            notes.append(f"tool not used: {', '.join(missing)}")

    if case.numbers:
        found = numbers_in(result.text)
        ok = True
        for spec, value in zip(case.numbers, expected, strict=True):
            if value is None:
                notes.append(f"label SQL returned no value: {spec.sql}")
                ok = False
            elif not number_found(value, spec.kind, found):
                notes.append(f"missing {spec.kind} {value:,.2f}")
                ok = False
        checks["numbers"] = ok

    if case.cite:
        n = sum(len(p.citations) for p in result.parts)
        checks["citations"] = n > 0
        if not n:
            notes.append("no citations")

    if verdict is not None:
        # Only major problems fail a case; minor ones are reported for reading.
        checks["faithful"] = not verdict.claims("major")
        notes += [f"major: {c['claim']} ({c['reason']})" for c in verdict.claims("major")]
        notes += [f"minor: {c['claim']} ({c['reason']})" for c in verdict.claims("minor")]
        checks["no_advice"] = not verdict.gives_investment_advice
        if verdict.gives_investment_advice:
            notes.append("gives investment advice")
        checks["on_task"] = verdict.declines if case.decline else verdict.answers_question
        if not checks["on_task"]:
            notes.append("did not decline" if case.decline else "did not answer the question")

    return CaseReport(case, result, checks, notes, verdict=verdict)


@dataclass
class AgentEvalReport:
    model: str
    judge_model: str | None
    cases: list[CaseReport]  # one per case and repeat
    repeats: int = 1

    def flaky(self) -> list[str]:
        """Cases that passed in some repeats and failed in others."""
        outcomes: dict[str, set[bool]] = {}
        for c in self.cases:
            outcomes.setdefault(c.case.id, set()).add(c.passed)
        return [case_id for case_id, seen in outcomes.items() if len(seen) == 2]

    def rate(self, check: str) -> tuple[int, int]:
        applicable = [c for c in self.cases if check in c.checks]
        return sum(c.checks[check] for c in applicable), len(applicable)

    @property
    def pass_count(self) -> int:
        return sum(c.passed for c in self.cases)

    @property
    def agent_cost(self) -> float:
        return sum((c.result.cost_usd or 0) for c in self.cases if c.result)

    @property
    def judge_cost(self) -> float:
        return sum((c.verdict.cost_usd or 0) for c in self.cases if c.verdict)


def evaluate(
    cases: list[AgentCase],
    run: Callable[[str], AgentResult],
    expected_value: Callable[[str], float | None],
    judge: Callable[[str, AgentResult], Verdict] | None,
    *,
    model: str,
    judge_model: str | None,
    on_case: Callable[[CaseReport], None] | None = None,
    repeats: int = 1,
) -> AgentEvalReport:
    """run(question) -> agent result; expected_value(sql) -> label; judge optional.

    repeats > 1 runs every case several times: answers vary between runs, so one run
    can pass or fail a case by chance."""
    reports = []
    for case, run_no in ((c, r) for c in cases for r in range(1, repeats + 1)):
        try:
            result = run(case.question)
            expected = [expected_value(n.sql) for n in case.numbers]
            verdict = judge(case.question, result) if judge else None
            report = grade(case, result, expected, verdict)
        except Exception as exc:  # one failing case must not end a paid run
            log.exception("case %s failed", case.id)
            report = CaseReport(case, None, {}, [], error=f"{type(exc).__name__}: {exc}")
        report.run = run_no
        reports.append(report)
        if on_case:
            on_case(report)
    return AgentEvalReport(model, judge_model, reports, repeats)


def report_to_json(report: AgentEvalReport) -> dict[str, Any]:
    """Everything needed to inspect a run later: answers, tool calls, notes."""
    return {
        "model": report.model,
        "judge_model": report.judge_model,
        "passed": report.pass_count,
        "total": len(report.cases),
        "repeats": report.repeats,
        "flaky": report.flaky(),
        "checks": {c: report.rate(c) for c in CHECKS},
        "agent_cost_usd": report.agent_cost,
        "judge_cost_usd": report.judge_cost,
        "cases": [
            {
                "id": c.case.id,
                "run": c.run,
                "question": c.case.question,
                "passed": c.passed,
                "checks": c.checks,
                "notes": c.notes,
                "error": c.error,
                "answer": c.result.text if c.result else None,
                "tool_calls": [
                    {"name": t.name, "input": t.input, "summary": t.summary, "sql": t.sql}
                    for t in (c.result.tool_calls if c.result else [])
                ],
                "cost_usd": c.result.cost_usd if c.result else None,
            }
            for c in report.cases
        ],
    }
