import json
from collections.abc import Iterator
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import Engine, delete, func, select
from sqlalchemy.orm import Session

from alphalens_core.db.models import (
    Chunk,
    Company,
    Filing,
    FilingSection,
    GraphEdge,
    GraphEntity,
    GraphExtraction,
)
from alphalens_core.graph.extraction import (
    ChunkInput,
    extract_graph,
    parse_message,
    quote_in_text,
    request_params,
)
from alphalens_core.graph.names import normalize_name, product_key

COMPANIES = {"GRFA": "Graphco Inc.", "GRFB": "Buyer Corp"}
TEXT = (
    "We rely on Taiwan Semiconductor Manufacturing Company Limited to manufacture our "
    "chips.  Buyer Corp accounted for 12% of our revenue. We sell the Widget X platform."
)
CHUNK = ChunkInput(1, "GRFA", "[GRFA | 10-K | FY2025 | Item 1 Business]", TEXT)


def message(output: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=json.dumps(output))],
        model="claude-haiku-5-5",
        usage=SimpleNamespace(input_tokens=1500, output_tokens=300),
    )


def ent(
    name: str, type_: str = "company", ticker: str = "none", aliases: tuple[str, ...] = ()
) -> dict[str, Any]:
    return {"name": name, "type": type_, "ticker": ticker, "aliases": list(aliases)}


def rel(src: str, kind: str, dst: str, evidence: str, conf: float = 0.9) -> dict[str, Any]:
    return {
        "source": src,
        "relation": kind,
        "target": dst,
        "evidence": evidence,
        "confidence": conf,
    }


OUTPUT = {
    "entities": [
        ent("Graphco", ticker="GRFA", aliases=("the Company",)),  # generic: ignored
        ent("Taiwan Semiconductor Manufacturing Company Limited", aliases=("TSMC", "T")),
        ent("Buyer Corp", ticker="GRFB"),
        ent("Widget X", "product"),
        ent("Unused Co"),
    ],
    "relations": [
        rel(
            "Taiwan Semiconductor Manufacturing Company Limited",
            "supplier_of",
            "Graphco",
            "We rely on Taiwan Semiconductor Manufacturing Company Limited to manufacture "
            "our chips.",
        ),
        rel("Buyer Corp", "customer_of", "Graphco", "Buyer Corp accounted for 12% of our revenue"),
        rel("Graphco", "produces", "Widget X", "We sell the Widget X platform."),
    ],
}


# ---------- pure functions ----------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("NVIDIA Corporation", "nvidia"),
        (
            "Taiwan Semiconductor Manufacturing Company Limited",
            "taiwan semiconductor manufacturing",
        ),
        ("AMAZON COM INC", "amazon"),
        ("Johnson & Johnson", "johnson johnson"),
        ("The Walt Disney Company", "walt disney"),
        ("Alibaba Group Holding Ltd.", "alibaba"),
        ("Company", "company"),  # never emptied
        ("U.S.", "u s"),
        ("China's antitrust regulators", "china antitrust regulators"),
    ],
)
def test_normalize_name(name: str, expected: str) -> None:
    assert normalize_name(name) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("NVIDIA Blackwell architecture", "blackwell"),
        ("CUDA development platform", "cuda"),
        ("NVIDIA CUDA", "cuda"),
        ("NVIDIA", "nvidia"),  # the brand alone is kept
        ("Data Center platform", "data center"),
        ("GeForce RTX GPUs", "geforce rtx gpus"),
    ],
)
def test_product_key_drops_brand_and_generic_words(name: str, expected: str) -> None:
    assert product_key(name, "nvidia") == expected


def test_quote_matching_ignores_case_whitespace_and_ellipsis() -> None:
    assert quote_in_text("we rely on taiwan semiconductor manufacturing company", TEXT)
    assert quote_in_text("our  chips. Buyer   Corp…", TEXT)
    assert not quote_in_text("Samsung manufactures our chips", TEXT)
    assert not quote_in_text("  ", TEXT)


def test_prompt_wraps_filing_text_and_lists_tickers() -> None:
    params = request_params("claude-haiku-5-5", CHUNK, COMPANIES)
    prompt = params["messages"][0]["content"]
    assert f"<filing>\n{CHUNK.header}\n{TEXT}\n</filing>" in prompt
    assert "The filer of this text is GRFA: Graphco Inc." in prompt
    schema = params["output_config"]["format"]["schema"]
    ticker_enum = schema["properties"]["entities"]["items"]["properties"]["ticker"]["enum"]
    assert ticker_enum == ["GRFA", "GRFB", "none"]


def test_parse_keeps_valid_relations_and_reverses_customer_of() -> None:
    result = parse_message(message(OUTPUT), CHUNK, COMPANIES)
    got = [(r.source.name, r.relation, r.target.name) for r in result.relations]
    assert got == [
        ("Taiwan Semiconductor Manufacturing Company Limited", "supplier_of", "Graphco"),
        ("Graphco", "supplier_of", "Buyer Corp"),  # customer_of stored as supplier_of
        ("Graphco", "produces", "Widget X"),
    ]
    assert result.dropped == []
    by_name = {e.name: e for e in result.entities}
    assert by_name["Taiwan Semiconductor Manufacturing Company Limited"].aliases == ("tsmc",)
    assert by_name["Graphco"].aliases == ()
    assert "Unused Co" not in {e.name for e in result.entities}  # only entities in edges
    assert result.cost_usd == pytest.approx((1500 * 0.10 + 300 * 0.50) / 1e6)


def test_parse_drops_unsupported_relations() -> None:
    output = {
        "entities": [
            ent("Graphco", ticker="GRFA"),
            ent("Graphco Inc", ticker="GRFA"),
            ent("Samsung"),
            ent("Widget X", "product"),
            ent("Buyer Corp", "product", ticker="GRFB"),  # tracked -> forced to company
        ],
        "relations": [
            rel("Samsung", "supplier_of", "Graphco", "Samsung manufactures our chips"),
            rel("Graphco", "produces", "Samsung", "We sell the Widget X platform."),
            rel("Nobody", "partner_of", "Graphco", "We sell the Widget X platform."),
            rel("Graphco", "competitor_of", "Graphco Inc", "We sell the Widget X platform."),
            rel("Buyer Corp", "competitor_of", "Graphco", "Buyer Corp accounted", conf=7),
        ],
    }
    result = parse_message(message(output), CHUNK, COMPANIES)
    reasons = [d.split(": ", 1)[1] for d in result.dropped]
    assert reasons == [
        "evidence not found in the chunk",
        "company -> company does not fit",
        "entity not in list",
        "source and target are the same entity",
    ]
    (kept,) = result.relations
    assert kept.source.type == "company" and kept.confidence == 1.0


# ---------- database ----------


class FakeClaude:
    def __init__(self, output: dict[str, Any]) -> None:
        self.calls = 0
        self.output = output
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls += 1
        return message(self.output)


CIKS = {"GRFA": "0000009901", "GRFB": "0000009902"}
OTHER_NAMES = ["taiwan semiconductor manufacturing", "widget x", "widget x old"]


def _cleanup(s: Session) -> None:
    ids = select(Company.id).where(Company.cik.in_(CIKS.values()))
    s.execute(delete(Filing).where(Filing.company_id.in_(ids)))  # cascades to chunks, edges
    s.execute(delete(GraphEntity).where(GraphEntity.company_id.in_(ids)))
    s.execute(delete(GraphEntity).where(GraphEntity.normalized_name.in_(OTHER_NAMES)))
    s.execute(delete(Company).where(Company.cik.in_(CIKS.values())))
    s.commit()


@pytest.fixture
def session(pg_engine: Engine) -> Iterator[Session]:
    with Session(pg_engine) as s:
        _cleanup(s)
        companies = {t: Company(ticker=t, cik=c, name=COMPANIES[t]) for t, c in CIKS.items()}
        filing = Filing(
            company=companies["GRFA"],
            accession_no="0000009901-25-000001",
            form_type="10-K",
            filed_at=date(2025, 10, 31),
            fiscal_year=2025,
            url="https://example.com/grfa.htm",
        )
        sections = {
            code: FilingSection(filing=filing, item_code=code, title=code, text="...")
            for code in ("1", "8")
        }
        s.add_all([companies["GRFB"], *sections.values()])
        s.flush()
        for idx, (code, is_table) in enumerate([("1", False), ("1", True), ("8", False)]):
            s.add(
                Chunk(
                    section_id=sections[code].id,
                    company_id=companies["GRFA"].id,
                    chunk_idx=idx,
                    content=TEXT,
                    context_header=f"[GRFA | 10-K | FY2025 | Item {code}]",
                    is_table=is_table,
                    form_type="10-K",
                    fiscal_year=2025,
                    filed_at=date(2025, 10, 31),
                )
            )
        s.commit()
        yield s
        s.rollback()
        _cleanup(s)


def _edges(s: Session) -> list[tuple[str, str, str]]:
    src, dst = GraphEntity.__table__.alias("src"), GraphEntity.__table__.alias("dst")
    rows = s.execute(
        select(src.c.normalized_name, GraphEdge.relation, dst.c.normalized_name)
        .join(src, src.c.id == GraphEdge.source_id)
        .join(dst, dst.c.id == GraphEdge.target_id)
        .join(Chunk, Chunk.id == GraphEdge.chunk_id)
        .join(Company, Company.id == Chunk.company_id)
        .where(Company.ticker == "GRFA")
        .order_by(GraphEdge.relation, src.c.normalized_name)
    ).all()
    return [tuple(r) for r in rows]


def test_extract_graph_stores_edges_once_and_links_tracked_companies(session: Session) -> None:
    claude = FakeClaude(OUTPUT)
    run = extract_graph(session, claude, "claude-haiku-5-5", tickers=["GRFA"])  # type: ignore[arg-type]
    assert claude.calls == 1  # only the Item 1 text chunk: not the table, not Item 8
    assert (run.chunks, run.edges, run.failed) == (1, 3, 0)
    assert _edges(session) == [
        ("graphco", "produces", "widget x"),  # product key: brand and generic words go
        ("graphco", "supplier_of", "buyer"),
        ("taiwan semiconductor manufacturing", "supplier_of", "graphco"),
    ]
    linked = session.execute(
        select(GraphEntity.normalized_name, Company.ticker).join(
            Company, Company.id == GraphEntity.company_id
        )
    ).all()
    assert {("graphco", "GRFA"), ("buyer", "GRFB")} <= set(linked)
    tsmc_aliases = session.scalar(
        select(GraphEntity.aliases).where(
            GraphEntity.normalized_name == "taiwan semiconductor manufacturing"
        )
    )
    assert tsmc_aliases == ["tsmc"]

    # Processed chunks are skipped; --redo replaces the chunk's edges instead of adding.
    assert extract_graph(session, claude, "claude-haiku-5-5", tickers=["GRFA"]).chunks == 0  # type: ignore[arg-type]
    extract_graph(session, claude, "claude-haiku-5-5", tickers=["GRFA"], redo=True)  # type: ignore[arg-type]
    assert len(_edges(session)) == 3

    # An entity no edge uses any more is pruned; tracked companies stay.
    session.add(GraphEntity(name="Old Widget", normalized_name="widget x old", type="product"))
    session.commit()
    run = extract_graph(session, claude, "claude-haiku-5-5", tickers=["GRFA"], redo=True)  # type: ignore[arg-type]
    assert run.pruned >= 1
    assert (
        session.scalar(select(GraphEntity.id).where(GraphEntity.normalized_name == "widget x old"))
        is None
    )
    marker = session.scalar(select(func.count()).select_from(GraphExtraction))
    assert marker is not None and marker >= 1
