import json
from collections.abc import Iterator
from datetime import UTC, date, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from alphalens_core.db.models import Chunk, Company, Filing, FilingSection, GraphEdge, GraphEntity
from alphalens_core.graph.resolution import (
    Node,
    alias_pairs,
    candidate_pairs,
    judge_pairs,
    resolve_entities,
    survivor,
)


def node(id_: int, key: str, type_: str = "company", **kw: Any) -> Node:
    return Node(id_, type_, key, kw.pop("name", key), kw.pop("company_id", None), **kw)


def test_alias_pairs_link_an_alias_to_the_entity_with_that_name() -> None:
    gov = node(1, "u s government", "regulator", aliases=("usg",))
    usg = node(2, "usg", "regulator")
    other_type = node(3, "usg", "company")
    assert alias_pairs([gov, usg, other_type]) == [(gov, usg)]


def test_candidates_are_word_subsets_or_near_equal_names_of_one_type() -> None:
    nodes = [
        node(1, "samsung"),
        node(2, "samsung electronics"),
        node(3, "korea", "geography"),
        node(4, "south korea", "geography"),
        node(5, "geforce rtx", "product"),
        node(6, "geforce rtx gpus", "product"),
        node(7, "micron technology"),
        node(8, "microsoft", company_id=10),
        node(9, "microsoft azure", company_id=11),  # two tracked companies: never
        node(10, "nvidia cuda x", "product"),
        node(11, "nvidia cuda", "product"),
        node(12, "usg", "regulator"),
        node(13, "u s government", "regulator"),
        node(14, "irs", "regulator"),
    ]
    got = {(a.id, b.id) for a, b in candidate_pairs(nodes)}
    assert got == {(1, 2), (3, 4), (5, 6), (10, 11), (12, 13)}


def test_survivor_prefers_tracked_company_then_degree() -> None:
    a, b = node(1, "nvidia", company_id=5, degree=1), node(2, "nvidia", degree=90)
    assert survivor(a, b) == (a, b)
    assert survivor(b, a) == (a, b)
    c, d = node(3, "x", degree=2), node(4, "y", degree=7)
    assert survivor(c, d) == (d, c)


class FakeJudge:
    def __init__(self, same: set[int]) -> None:
        self.same = same
        self.prompts: list[str] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        prompt = kwargs["messages"][0]["content"]
        self.prompts.append(prompt)
        numbers = [int(line.split(".")[0]) for line in prompt.splitlines() if line[:1].isdigit()]
        out = {"decisions": [{"pair": n, "same": n in self.same} for n in numbers]}
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=json.dumps(out))],
            model="claude-haiku-5-5",
            usage=SimpleNamespace(input_tokens=500, output_tokens=100),
        )


def test_judge_batches_pairs_and_keeps_order() -> None:
    pairs = [(node(i, f"a{i}"), node(100 + i, f"b{i}")) for i in range(45)]
    judge = FakeJudge(same={0, 44})
    got = judge_pairs(judge, "claude-haiku-5-5", pairs)  # type: ignore[arg-type]
    assert len(judge.prompts) == 2  # 40 + 5
    assert [i for i, same in enumerate(got) if same] == [0, 44]
    assert '0. (company) "a0" | "b0"' in judge.prompts[0]


# ---------- database ----------

CIK = "0000009911"
NAMES = ["u s government", "usg", "samsung", "samsung electronics", "groq"]


def _cleanup(s: Session) -> None:
    ids = select(Company.id).where(Company.cik == CIK)
    s.execute(delete(Filing).where(Filing.company_id.in_(ids)))
    s.execute(delete(GraphEntity).where(GraphEntity.company_id.in_(ids)))
    s.execute(delete(GraphEntity).where(GraphEntity.normalized_name.in_(NAMES)))
    s.execute(delete(Company).where(Company.cik == CIK))
    s.commit()


@pytest.fixture
def session(pg_engine: Engine) -> Iterator[Session]:
    with Session(pg_engine) as s:
        _cleanup(s)
        company = Company(ticker="GRFR", cik=CIK, name="Resolve Corp")
        filing = Filing(
            company=company,
            accession_no=f"{CIK}-25-000001",
            form_type="10-K",
            filed_at=date(2025, 10, 31),
            fiscal_year=2025,
            url="https://example.com/r.htm",
        )
        section = FilingSection(filing=filing, item_code="1A", title="Risk", text="...")
        s.add(section)
        s.flush()
        chunks = [
            Chunk(
                section_id=section.id,
                company_id=company.id,
                chunk_idx=i,
                content="...",
                form_type="10-K",
                fiscal_year=2025,
                filed_at=date(2025, 10, 31),
            )
            for i in range(2)
        ]
        s.add_all(chunks)
        filer = GraphEntity(
            name="Resolve", normalized_name="resolve", type="company", company_id=company.id
        )
        ents = {
            "gov": GraphEntity(
                name="U.S. government",
                normalized_name="u s government",
                type="regulator",
                aliases=["usg"],
            ),
            "usg": GraphEntity(name="USG", normalized_name="usg", type="regulator"),
            "sam": GraphEntity(name="Samsung", normalized_name="samsung", type="company"),
            "samel": GraphEntity(
                name="Samsung Electronics", normalized_name="samsung electronics", type="company"
            ),
        }
        s.add_all([filer, *ents.values()])
        s.flush()
        now = datetime.now(UTC)

        def edge(src: GraphEntity, kind: str, dst: GraphEntity, chunk: Chunk) -> GraphEdge:
            return GraphEdge(
                source_id=src.id,
                target_id=dst.id,
                relation=kind,
                chunk_id=chunk.id,
                evidence="...",
                confidence=0.9,
                model="m",
                prompt_version="v3",
                extracted_at=now,
            )

        s.add_all(
            [
                edge(filer, "regulated_by", ents["gov"], chunks[0]),
                edge(filer, "regulated_by", ents["usg"], chunks[0]),  # duplicate after merge
                edge(filer, "regulated_by", ents["usg"], chunks[1]),
                edge(ents["sam"], "competitor_of", filer, chunks[0]),
                edge(ents["samel"], "supplier_of", filer, chunks[1]),
                edge(ents["sam"], "partner_of", ents["samel"], chunks[1]),  # becomes a self-edge
            ]
        )
        s.commit()
        yield s
        s.rollback()
        _cleanup(s)


def test_resolve_merges_aliases_and_judged_pairs(session: Session) -> None:
    class SameAll(FakeJudge):
        def __init__(self) -> None:
            super().__init__(same=set(range(1000)))

    preview = resolve_entities(session, SameAll(), "claude-haiku-5-5", dry_run=True)  # type: ignore[arg-type]
    assert preview.alias_merges == 1
    assert session.scalar(select(GraphEntity.id).where(GraphEntity.normalized_name == "usg"))

    run = resolve_entities(session, SameAll(), "claude-haiku-5-5")  # type: ignore[arg-type]
    assert run.alias_merges == 1 and run.model_merges >= 1
    names = set(
        session.scalars(
            select(GraphEntity.normalized_name).where(GraphEntity.normalized_name.in_(NAMES))
        )
    )
    # Survivors are the better connected ones; they show the fuller name.
    assert names == {"usg", "samsung"}
    gov = session.scalars(select(GraphEntity).where(GraphEntity.normalized_name == "usg")).one()
    assert (gov.name, gov.aliases) == ("U.S. government", ["u s government"])
    edges = session.execute(
        select(GraphEdge.relation, GraphEdge.chunk_id).where(GraphEdge.target_id == gov.id)
    ).all()
    assert len(edges) == 2  # chunk 0 once (deduplicated), chunk 1
    samsung = session.scalars(
        select(GraphEntity).where(GraphEntity.normalized_name == "samsung")
    ).one()
    assert (samsung.name, samsung.aliases) == ("Samsung Electronics", ["samsung electronics"])
    relations = set(
        session.scalars(select(GraphEdge.relation).where(GraphEdge.source_id == samsung.id))
    )
    assert relations == {"competitor_of", "supplier_of"}  # the self-edge is gone
