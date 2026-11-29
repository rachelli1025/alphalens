"""Extraction eval (DESIGN.md §13): does the news extractor label events correctly?

Golden set: evals/datasets/extraction.yaml, built in two steps.
1. `alphalens eval-extraction --build`: sample clusters stratified by the event type the
   production extractor gave them (so rare types are represented), and pre-fill labels
   with a different, stronger model. The production extractor's own answers are not
   written to the file, so reviewers are not anchored on the system under test.
2. A person reviews each case, corrects the label and sets `reviewed: true`.

`alphalens eval-extraction` then runs the current extractor on the reviewed cases and
reports event_type accuracy and macro-F1 (target >= 0.75, §1.3), is_new_information
accuracy, and sentiment sign agreement per labelled company.
"""

import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from alphalens_core.db.models import NewsEvent
from alphalens_core.news.extraction import (
    EVENT_TYPES,
    NEW_YORK,
    ClusterInput,
    Extraction,
    pending_clusters,
)

SENTIMENT_DEADBAND = 0.15  # |sentiment| below this counts as neutral (sign 0)


def sign(value: float) -> int:
    return 0 if abs(value) < SENTIMENT_DEADBAND else (1 if value > 0 else -1)


@dataclass(frozen=True)
class Label:
    event_type: str
    is_new_information: bool
    sentiment: dict[str, int]  # ticker -> -1 / 0 / 1


@dataclass(frozen=True)
class ExtractionCase:
    cluster_id: int
    label: Label
    reviewed: bool


# ---------- building the dataset ----------


def sample_cluster_ids(
    session: Session, *, per_type: int = 8, other: int = 16, seed: int = 0
) -> list[int]:
    """Up to `per_type` clusters for each event type the production extractor assigned
    (`other` for the catch-all type), drawn at random."""
    rows = session.execute(select(NewsEvent.cluster_id, NewsEvent.event_type).distinct()).all()
    by_type: dict[str, list[int]] = defaultdict(list)
    for cluster_id, event_type in rows:
        by_type[event_type].append(cluster_id)
    rng = random.Random(seed)
    chosen: list[int] = []
    for event_type in EVENT_TYPES:
        ids = sorted(set(by_type.get(event_type, [])))
        n = other if event_type == "other" else per_type
        chosen += rng.sample(ids, min(n, len(ids)))
    return sorted(set(chosen))


def case_to_yaml(cluster: ClusterInput, suggestion: Extraction, model: str) -> dict[str, Any]:
    return {
        "cluster_id": cluster.cluster_id,
        "published": cluster.published_at.astimezone(NEW_YORK).strftime("%Y-%m-%d %H:%M ET"),
        "source": cluster.source,
        "title": cluster.title,
        "summary": cluster.summary or "",
        "other_titles": cluster.other_titles,
        "label": {
            "event_type": suggestion.event_type,
            "is_new_information": suggestion.is_new_information,
            "sentiment": {c.ticker: sign(c.sentiment) for c in suggestion.companies},
            "suggested_by": model,
            "reviewed": False,
        },
    }


HEADER = """\
# Extraction eval golden set. Built by `alphalens eval-extraction --build`; labels were
# pre-filled by {model} (not the production extractor) and must be reviewed.
#
# For each case, check `label` against the article and fix it:
#   event_type: {types}
#   is_new_information: true only for a new fact or event (not opinion, "is it a buy",
#                       recaps, stock lists, or pieces that only describe a price move)
#   sentiment: tracked companies the story is about -> -1 negative, 0 neutral/unclear,
#              1 positive (effect on the stock). Remove companies that are not involved.
# then set reviewed: true. Only reviewed cases are scored.

"""


def write_dataset(path: Path, cases: list[dict[str, Any]], model: str) -> None:
    body = yaml.safe_dump({"cases": cases}, sort_keys=False, allow_unicode=True, width=100)
    path.write_text(HEADER.format(model=model, types=" | ".join(EVENT_TYPES)) + body)


def load_cases(path: Path) -> list[ExtractionCase]:
    out = []
    for c in yaml.safe_load(path.read_text())["cases"]:
        lab = c["label"]
        if lab["event_type"] not in EVENT_TYPES:
            raise ValueError(f"cluster {c['cluster_id']}: unknown event_type {lab['event_type']}")
        out.append(
            ExtractionCase(
                cluster_id=c["cluster_id"],
                label=Label(
                    event_type=lab["event_type"],
                    is_new_information=bool(lab["is_new_information"]),
                    sentiment={t: int(v) for t, v in (lab.get("sentiment") or {}).items()},
                ),
                reviewed=bool(lab.get("reviewed")),
            )
        )
    return out


# ---------- scoring ----------


@dataclass
class ClassScore:
    precision: float
    recall: float
    f1: float
    support: int  # cases whose label is this class


def per_class(pairs: list[tuple[str, str]]) -> dict[str, ClassScore]:
    """(label, prediction) pairs -> precision / recall / F1 per labelled class."""
    scores = {}
    for cls in sorted({label for label, _ in pairs}):
        tp = sum(1 for lab, pred in pairs if lab == cls and pred == cls)
        fp = sum(1 for lab, pred in pairs if lab != cls and pred == cls)
        fn = sum(1 for lab, pred in pairs if lab == cls and pred != cls)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        scores[cls] = ClassScore(p, r, f1, tp + fn)
    return scores


@dataclass
class ExtractionReport:
    model: str
    cases: int
    event_type_pairs: list[tuple[str, str]] = field(default_factory=list)
    new_info_pairs: list[tuple[bool, bool]] = field(default_factory=list)
    sentiment_pairs: list[tuple[int, int]] = field(default_factory=list)  # labelled companies
    missed_companies: int = 0  # labelled company the extractor left out
    cost_usd: float = 0.0
    failures: list[str] = field(default_factory=list)

    @property
    def event_type_accuracy(self) -> float:
        pairs = self.event_type_pairs
        return sum(a == b for a, b in pairs) / len(pairs) if pairs else 0.0

    @property
    def macro_f1(self) -> float:
        scores = per_class(self.event_type_pairs)
        return sum(s.f1 for s in scores.values()) / len(scores) if scores else 0.0

    @property
    def new_info_accuracy(self) -> float:
        pairs = self.new_info_pairs
        return sum(a == b for a, b in pairs) / len(pairs) if pairs else 0.0

    @property
    def sentiment_sign_agreement(self) -> float:
        pairs = self.sentiment_pairs
        return sum(a == b for a, b in pairs) / len(pairs) if pairs else 0.0

    def confusions(self, top: int = 8) -> list[tuple[tuple[str, str], int]]:
        wrong = Counter((lab, pred) for lab, pred in self.event_type_pairs if lab != pred)
        return wrong.most_common(top)


def evaluate(
    session: Session,
    cases: list[ExtractionCase],
    extract: Callable[[ClusterInput], Extraction],
    model: str,
) -> ExtractionReport:
    reviewed = {c.cluster_id: c for c in cases if c.reviewed}
    inputs = pending_clusters(session, cluster_ids=list(reviewed), include_extracted=True)
    report = ExtractionReport(model=model, cases=len(inputs))
    for cluster in inputs:
        case = reviewed[cluster.cluster_id]
        try:
            ex = extract(cluster)
        except Exception as exc:  # one failure must not end a paid run
            report.failures.append(f"{cluster.cluster_id}: {type(exc).__name__}: {exc}")
            continue
        report.cost_usd += ex.cost_usd or 0
        report.event_type_pairs.append((case.label.event_type, ex.event_type))
        report.new_info_pairs.append((case.label.is_new_information, ex.is_new_information))
        predicted = {c.ticker: sign(c.sentiment) for c in ex.companies}
        for ticker, labelled in case.label.sentiment.items():
            if ticker not in predicted:
                report.missed_companies += 1
            report.sentiment_pairs.append((labelled, predicted.get(ticker, 0)))
    return report
