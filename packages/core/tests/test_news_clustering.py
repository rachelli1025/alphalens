from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from alphalens_core.db.models import EventCluster, NewsArticle
from alphalens_core.news.clustering import (
    Item,
    article_text,
    assign_clusters,
    cluster_articles,
)

T0 = datetime(2025, 11, 1, 12, tzinfo=UTC)


def _vec(angle_deg: float) -> np.ndarray:
    """Unit vectors in 2-d: cosine similarity = cos(angle difference)."""
    a = np.radians(angle_deg)
    return np.array([np.cos(a), np.sin(a)])


def _item(id_: int, hours: float, angle: float, tickers=("AAPL",), cluster=None) -> Item:  # type: ignore[no-untyped-def]
    return Item(id_, list(tickers), T0 + timedelta(hours=hours), _vec(angle), cluster)


def test_article_text() -> None:
    assert article_text("Title", None) == "Title"
    assert article_text("Title", "Summary") == "Title\n\nSummary"


def test_similar_articles_join_and_different_ones_start_clusters() -> None:
    # cos(10 deg) = 0.985 joins; cos(40 deg) = 0.77 does not.
    out = assign_clusters([], [_item(2, 1, 10), _item(1, 0, 0), _item(3, 2, 40)], threshold=0.9)
    by_id = {a.article_id: a for a in out}
    assert by_id[1].new_key == 1 and by_id[1].similarity is None  # oldest starts cluster 1
    assert by_id[2].new_key == 1 and by_id[2].similarity == pytest.approx(0.985, abs=1e-3)
    assert by_id[3].new_key == 3 and by_id[3].similarity is None
    assert by_id[3].nearest_id == 2  # closest earlier article, even though it did not join
    assert by_id[3].nearest_similarity == pytest.approx(np.cos(np.radians(30)))


def test_tickers_window_and_existing_clusters() -> None:
    existing = [_item(10, 0, 0, cluster=99)]
    new = [
        _item(11, 5, 5),  # joins existing cluster 99
        _item(12, 5, 0, tickers=("MSFT",)),  # same story, other company: not compared
        _item(13, 80, 0),  # 80 h after its closest match: outside the 72 h window
    ]
    by_id = {a.article_id: a for a in assign_clusters(existing, new, threshold=0.9)}
    assert by_id[11].cluster == 99
    assert by_id[12].cluster is None and by_id[12].new_key == 12
    assert by_id[13].new_key == 13


def test_only_earlier_articles_are_candidates() -> None:
    # The existing article is newer than the new one: the new one starts its own cluster.
    out = assign_clusters([_item(10, 10, 0, cluster=99)], [_item(11, 0, 0)], threshold=0.9)
    assert out[0].cluster is None


# ---- against a real Postgres (CI) ----

PREFIX = "https://test.alphalens/cluster/"


@pytest.fixture
def session(pg_engine: Engine) -> Iterator[Session]:
    with Session(pg_engine) as s:
        yield s
        ids = select(NewsArticle.cluster_id).where(NewsArticle.url.like(f"{PREFIX}%"))
        clusters = [c for c in s.scalars(ids) if c is not None]
        s.execute(delete(NewsArticle).where(NewsArticle.url.like(f"{PREFIX}%")))
        s.execute(delete(EventCluster).where(EventCluster.id.in_(clusters)))
        s.commit()


def _row(n: int, hours: float, angle: float) -> NewsArticle:
    vec = np.zeros(1024)
    vec[:2] = _vec(angle)
    return NewsArticle(
        provider="test",
        source="test",
        url=f"{PREFIX}{n}",
        url_hash=f"cluster-test-{n}",
        title=f"t{n}",
        tickers=["ZZZZ"],
        published_at=T0 + timedelta(hours=hours),
        embedding=vec.tolist(),
    )


def test_cluster_articles_is_incremental(session: Session) -> None:
    session.add_all([_row(1, 0, 0), _row(2, 1, 5), _row(3, 2, 60)])
    session.commit()
    first = cluster_articles(session)
    assert (first.articles, first.new_clusters, first.joined) == (3, 2, 1)

    session.add(_row(4, 3, 3))  # arrives later, same story as 1 and 2
    session.commit()
    second = cluster_articles(session)
    assert (second.articles, second.new_clusters, second.joined) == (1, 0, 1)

    rows = session.execute(
        select(NewsArticle.url, NewsArticle.cluster_id).where(NewsArticle.url.like(f"{PREFIX}%"))
    ).all()
    cid = {url[-1]: c for url, c in rows}
    assert cid["1"] == cid["2"] == cid["4"] != cid["3"]
    count = session.scalar(select(EventCluster.article_count).where(EventCluster.id == cid["1"]))
    assert count == 3
