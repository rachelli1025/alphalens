"""Merge duplicate graph entities (DESIGN.md §8.2).

Extraction already merges spellings with the same normalized name, and names the text
itself gives as aliases ("Taiwan Semiconductor ..., or TSMC"). What is left are pairs
from different chunks such as "USG" / "U.S. government" or "Samsung" / "Samsung
Electronics". Resolution runs after extraction:

1. Alias matches: one entity's alias is another's normalized name -> merge, no model.
2. Candidates: same type, and one name's words contain the other's, one is the
   other's initials ("usg" / "u s government"), or the names are very similar. The
   model decides each candidate pair (most are not duplicates: "California" /
   "Santa Clara California").
3. Merge: edges move to the surviving entity, the other's names become its aliases,
   so later extractions resolve to the survivor directly.

Two tracked companies are never merged.
"""

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import anthropic
from sqlalchemy import delete, func, or_, select, text, update
from sqlalchemy.orm import Session

from alphalens_core import telemetry
from alphalens_core.db.models import GraphEdge, GraphEntity

log = logging.getLogger(__name__)

SIMILARITY = 0.85  # SequenceMatcher ratio for names that are not word subsets
PAIRS_PER_CALL = 40


@dataclass(frozen=True)
class Node:
    id: int
    type: str
    key: str  # normalized_name
    name: str
    company_id: int | None
    aliases: tuple[str, ...] = ()
    degree: int = 0  # edges touching it, to pick the survivor


def _distinct_companies(a: Node, b: Node) -> bool:
    return a.company_id is not None and b.company_id is not None


def alias_pairs(nodes: list[Node]) -> list[tuple[Node, Node]]:
    """(owner of the alias, entity whose name it is) for the same type."""
    by_key = {(n.type, n.key): n for n in nodes}
    out = []
    for n in nodes:
        for alias in n.aliases:
            other = by_key.get((n.type, alias))
            if other and other.id != n.id and not _distinct_companies(n, other):
                out.append((n, other))
    return out


def initials(key: str) -> str:
    return "".join(w[0] for w in key.split())


def candidate_pairs(nodes: list[Node]) -> list[tuple[Node, Node]]:
    """Pairs of the same type that might be one entity: one name's words are a subset
    of the other's ("samsung" / "samsung electronics"), one name is the other's
    initials ("usg" / "u s government"), or the names are near-equal."""
    by_type: dict[str, list[Node]] = defaultdict(list)
    for n in nodes:
        by_type[n.type].append(n)
    out = []
    for group in by_type.values():
        words = [set(n.key.split()) for n in group]
        for i, a in enumerate(group):
            for j in range(i + 1, len(group)):
                b = group[j]
                if _distinct_companies(a, b):
                    continue
                subset = words[i] <= words[j] or words[j] <= words[i]
                acronym = (len(words[i]) == 1 and a.key == initials(b.key)) or (
                    len(words[j]) == 1 and b.key == initials(a.key)
                )
                similar = SequenceMatcher(None, a.key, b.key).ratio() >= SIMILARITY
                if subset or acronym or similar:
                    out.append((a, b))
    return out


JUDGE_PROMPT = """\
These entity names come from the knowledge graph of US company 10-K filings. For each \
numbered pair, decide whether both names refer to the same real-world entity (the same \
company, the same product, the same regulator or the same place). Answer same only \
when you are sure.
- Same: a name with and without a generic word ("GeForce RTX" vs "GeForce RTX GPUs"), \
an abbreviation and its full name ("USG" vs "U.S. government").
- Different: a part and the whole ("California" vs "Santa Clara, California"); two \
products that share a brand word ("NVLink" vs "NVLink Fusion", "Chrome" browser vs \
"Chrome operating system", "GeForce" vs "GeForce NOW", "H20" vs "H200"); a company and \
its segment or product line.

{pairs}
"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"pair": {"type": "integer"}, "same": {"type": "boolean"}},
                "required": ["pair", "same"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["decisions"],
    "additionalProperties": False,
}


def judge_pairs(
    client: anthropic.Anthropic, model: str, pairs: list[tuple[Node, Node]]
) -> list[bool]:
    """The model's same/different decision per pair (False when it gives none)."""
    decisions: dict[int, bool] = {}
    for start in range(0, len(pairs), PAIRS_PER_CALL):
        batch = pairs[start : start + PAIRS_PER_CALL]
        lines = "\n".join(
            f'{start + i}. ({a.type}) "{a.name}" | "{b.name}"' for i, (a, b) in enumerate(batch)
        )
        with telemetry.track("graph_resolution", model) as call:
            message = client.messages.create(
                model=model,
                max_tokens=4096,
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": JUDGE_SCHEMA},
                },
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(pairs=lines)}],
            )
            call.done(message)
        data: dict[str, Any] = json.loads(next(b.text for b in message.content if b.type == "text"))
        for d in data["decisions"]:
            decisions[int(d["pair"])] = bool(d["same"])
    return [decisions.get(i, False) for i in range(len(pairs))]


def survivor(a: Node, b: Node) -> tuple[Node, Node]:
    """(kept, merged away): a tracked company wins, then the better connected one."""
    if (b.company_id is not None, b.degree) > (a.company_id is not None, a.degree):
        return b, a
    return a, b


def merge(session: Session, keep_id: int, gone_id: int) -> None:
    """Move gone's edges to keep, add gone's names to keep's aliases, delete gone."""
    edges = GraphEdge.__table__
    # Edges between the two would become self-edges.
    session.execute(
        delete(GraphEdge).where(
            or_(
                (GraphEdge.source_id == keep_id) & (GraphEdge.target_id == gone_id),
                (GraphEdge.source_id == gone_id) & (GraphEdge.target_id == keep_id),
            )
        )
    )
    for end, other in (("source_id", "target_id"), ("target_id", "source_id")):
        # Drop gone's edges that keep already has (same other end, relation and chunk).
        session.execute(
            text(
                f"DELETE FROM graph_edges g USING graph_edges k"
                f" WHERE g.{end} = :gone AND k.{end} = :keep AND k.{other} = g.{other}"
                f" AND k.relation = g.relation AND k.chunk_id = g.chunk_id"
            ),
            {"gone": gone_id, "keep": keep_id},
        )
        session.execute(update(edges).where(edges.c[end] == gone_id).values({end: keep_id}))
    gone = session.get(GraphEntity, gone_id)
    keep = session.get(GraphEntity, keep_id)
    assert gone is not None and keep is not None
    names = [gone.normalized_name, *gone.aliases, *keep.aliases]
    keep.aliases = sorted(set(names) - {keep.normalized_name})
    if keep.company_id is None and len(gone.name) > len(keep.name):
        keep.name = gone.name  # show the fuller name: "U.S. government", not "USG"
    session.delete(gone)
    session.flush()


def load_nodes(session: Session) -> list[Node]:
    degree = (
        select(GraphEdge.source_id.label("id"))
        .union_all(select(GraphEdge.target_id.label("id")))
        .subquery()
    )
    counts = select(degree.c.id, func.count().label("n")).group_by(degree.c.id).subquery()
    rows = session.execute(
        select(
            GraphEntity.id,
            GraphEntity.type,
            GraphEntity.normalized_name,
            GraphEntity.name,
            GraphEntity.company_id,
            GraphEntity.aliases,
            func.coalesce(counts.c.n, 0),
        ).outerjoin(counts, counts.c.id == GraphEntity.id)
    ).all()
    return [Node(r[0], r[1], r[2], r[3], r[4], tuple(r[5]), r[6]) for r in rows]


@dataclass
class ResolutionRun:
    alias_merges: int = 0
    candidates: int = 0
    model_merges: int = 0
    merged: list[tuple[str, str, str]] | None = None  # (type, kept name, merged name)


def resolve_entities(
    session: Session, client: anthropic.Anthropic | None, model: str, *, dry_run: bool = False
) -> ResolutionRun:
    """Merge duplicates. With dry_run, decide but write nothing. Without a client, only
    alias matches are merged."""
    run = ResolutionRun(merged=[])
    gone: set[int] = set()

    def do_merge(a: Node, b: Node) -> bool:
        if a.id in gone or b.id in gone:
            return False  # one side was already merged into something else this run
        keep, away = survivor(a, b)
        run.merged.append((keep.type, keep.name, away.name))  # type: ignore[union-attr]
        if not dry_run:
            merge(session, keep.id, away.id)
        gone.add(away.id)
        return True

    for a, b in alias_pairs(load_nodes(session)):
        run.alias_merges += do_merge(a, b)

    if client is not None:
        nodes = [n for n in load_nodes(session) if n.id not in gone]
        pairs = candidate_pairs(nodes)
        run.candidates = len(pairs)
        if pairs:
            for (a, b), same in zip(pairs, judge_pairs(client, model, pairs), strict=True):
                if same:
                    run.model_merges += do_merge(a, b)
    if dry_run:
        session.rollback()
    else:
        session.commit()
    log.info(
        "resolved: %d alias merges, %d/%d candidate merges",
        run.alias_merges,
        run.model_merges,
        run.candidates,
    )
    return run
