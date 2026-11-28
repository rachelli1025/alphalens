"""Group articles that report the same story into event_clusters (DESIGN.md §7.3).

    embed(title + summary)
    for each new article, oldest first:
        compare with articles that share a ticker, published in the 72 hours before it
        most similar >= threshold -> join that article's cluster
        otherwise                 -> start a new cluster

Clustering runs before LLM extraction so each story is extracted once, not once per
outlet, and counted once in the daily sentiment score.

The comparison runs in memory with numpy: the candidates for one article are a few
hundred vectors, so one batch query and matrix products beat thousands of round trips
to the database.
"""

import bisect
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import bindparam, insert, select, text, update
from sqlalchemy.orm import Session

from alphalens_core.db.models import EventCluster, NewsArticle
from alphalens_core.embeddings import Embedder

log = logging.getLogger(__name__)

# Chosen from 30 days of data (14.6k articles, `cluster-news --dry-run --show-pairs`):
# same-story pairs with different headlines score 0.82-0.90, so the design's 0.90
# clustered only 2% of articles. At 0.85, 6% join and the largest cluster (13 articles)
# is one story (JPMorgan's new CFO): chaining through loosely related stories did not
# happen, so comparing with any member (not only the first) is kept. Known misses:
# templated items (an ETF's trades on two different days, daily market wraps) score
# 0.90+ and merge; extraction can still tell them apart.
SIMILARITY_THRESHOLD = 0.85
WINDOW = timedelta(hours=72)
EMBED_BATCH = 512
MAX_CHARS = 2000  # title + summary; summaries are short, this only guards outliers


def article_text(title: str, summary: str | None) -> str:
    return (f"{title}\n\n{summary}" if summary else title)[:MAX_CHARS]


def embed_articles(session: Session, embedder: Embedder) -> int:
    """Embed every article that has no embedding yet. Returns how many were embedded."""
    done = 0
    while True:
        rows = session.execute(
            select(NewsArticle.id, NewsArticle.title, NewsArticle.summary)
            .where(NewsArticle.embedding.is_(None))
            .order_by(NewsArticle.id)
            .limit(EMBED_BATCH)
        ).all()
        if not rows:
            return done
        vectors = embedder.embed([article_text(r.title, r.summary) for r in rows], "document")
        session.execute(
            update(NewsArticle),  # ORM bulk UPDATE by primary key
            [{"id": r.id, "embedding": v} for r, v in zip(rows, vectors, strict=True)],
        )
        session.commit()
        done += len(rows)
        log.info("embedded %d articles", done)


@dataclass(frozen=True)
class Item:
    id: int
    tickers: Sequence[str]
    published_at: datetime
    vector: np.ndarray
    cluster: int | None  # existing cluster id; None for articles still to cluster


@dataclass(frozen=True)
class Assignment:
    article_id: int
    cluster: int | None  # existing cluster id, or None with new_key set
    new_key: int | None  # articles with the same new_key form one new cluster
    similarity: float | None  # to the article it joined; None when it starts a cluster
    nearest_id: int | None = None  # most similar earlier candidate, joined or not
    nearest_similarity: float | None = None  # for choosing the threshold from data


def assign_clusters(
    existing: list[Item],
    new: list[Item],
    *,
    threshold: float = SIMILARITY_THRESHOLD,
    window: timedelta = WINDOW,
) -> list[Assignment]:
    """Pure function: decide a cluster for each new item (no database)."""
    items = existing + sorted(new, key=lambda i: (i.published_at, i.id))
    matrix = np.stack([i.vector / np.linalg.norm(i.vector) for i in items]) if items else None
    # Per ticker, assigned items as (published_at, index), kept sorted by time.
    by_ticker: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
    for idx, item in enumerate(existing):
        for t in item.tickers:
            bisect.insort(by_ticker[t], (item.published_at, idx))

    keys: dict[int, tuple[int | None, int | None]] = {}  # index -> (cluster, new_key)
    for idx, item in enumerate(existing):
        keys[idx] = (item.cluster, None)

    out = []
    for idx in range(len(existing), len(items)):
        item = items[idx]
        lo = item.published_at - window
        candidates: set[int] = set()
        for t in item.tickers:
            entries = by_ticker[t]
            start = bisect.bisect_left(entries, (lo, -1))
            stop = bisect.bisect_right(entries, (item.published_at, len(items)))
            candidates.update(i for _, i in entries[start:stop])

        nearest: tuple[int, float] | None = None  # (index, similarity)
        if candidates:
            assert matrix is not None
            cand = np.fromiter(candidates, dtype=int)
            sims = matrix[cand] @ matrix[idx]
            best = int(np.argmax(sims))
            nearest = (int(cand[best]), float(sims[best]))
        near_id = items[nearest[0]].id if nearest else None
        near_sim = nearest[1] if nearest else None

        if nearest and nearest[1] >= threshold:
            keys[idx] = keys[nearest[0]]
            cluster, new_key = keys[idx]
            out.append(Assignment(item.id, cluster, new_key, nearest[1], near_id, near_sim))
        else:
            keys[idx] = (None, item.id)  # the first article's id names the new cluster
            out.append(Assignment(item.id, None, item.id, None, near_id, near_sim))
        for t in item.tickers:
            bisect.insort(by_ticker[t], (item.published_at, idx))
    return out


@dataclass(frozen=True)
class ClusterResult:
    articles: int  # articles clustered in this run
    new_clusters: int
    joined: int  # articles that joined an existing or new cluster instead of starting one
    assignments: tuple[Assignment, ...] = ()


def _vector(value: object) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def cluster_articles(
    session: Session, *, threshold: float = SIMILARITY_THRESHOLD, dry_run: bool = False
) -> ClusterResult:
    """Cluster every embedded article without a cluster. Idempotent and incremental."""
    new_rows = session.execute(
        select(
            NewsArticle.id, NewsArticle.tickers, NewsArticle.published_at, NewsArticle.embedding
        ).where(NewsArticle.cluster_id.is_(None), NewsArticle.embedding.is_not(None))
    ).all()
    if not new_rows:
        return ClusterResult(0, 0, 0)
    earliest = min(r.published_at for r in new_rows)
    old_rows = session.execute(
        select(
            NewsArticle.id,
            NewsArticle.tickers,
            NewsArticle.published_at,
            NewsArticle.embedding,
            NewsArticle.cluster_id,
        ).where(NewsArticle.cluster_id.is_not(None), NewsArticle.published_at >= earliest - WINDOW)
    ).all()

    existing = [
        Item(r.id, r.tickers, r.published_at, _vector(r.embedding), r.cluster_id) for r in old_rows
    ]
    new = [Item(r.id, r.tickers, r.published_at, _vector(r.embedding), None) for r in new_rows]
    assignments = assign_clusters(existing, new, threshold=threshold)

    starters = [a for a in assignments if a.cluster is None and a.similarity is None]
    result = ClusterResult(
        articles=len(assignments),
        new_clusters=len(starters),
        joined=len(assignments) - len(starters),
        assignments=tuple(assignments),
    )
    if dry_run:
        return result

    # One cluster row per new key; the starting article is canonical and first seen.
    published = {i.id: i.published_at for i in new}
    cluster_ids: dict[int, int] = {}
    if starters:
        created = session.execute(
            insert(EventCluster).returning(EventCluster.id, sort_by_parameter_order=True),
            [
                {
                    "first_seen_at": published[a.article_id],
                    "canonical_article_id": a.article_id,
                    "article_count": 1,
                }
                for a in starters
            ],
        ).scalars()
        cluster_ids = {a.new_key: cid for a, cid in zip(starters, created, strict=True)}  # type: ignore[misc]

    updates = [
        {
            "article_id": a.article_id,
            "cid": a.cluster if a.cluster is not None else cluster_ids[a.new_key],
        }  # type: ignore[index]
        for a in assignments
    ]
    session.connection().execute(
        update(NewsArticle.__table__)
        .where(NewsArticle.__table__.c.id == bindparam("article_id"))
        .values(cluster_id=bindparam("cid")),
        updates,
    )
    touched = sorted({u["cid"] for u in updates})
    session.execute(
        text(
            "UPDATE event_clusters c SET article_count ="
            " (SELECT count(*) FROM news_articles a WHERE a.cluster_id = c.id)"
            " WHERE c.id = ANY(:ids)"
        ),
        {"ids": touched},
    )
    session.commit()
    log.info("clustered %d articles: %d new clusters", result.articles, result.new_clusters)
    return result
