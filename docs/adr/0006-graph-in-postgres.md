# ADR-0006: Store the knowledge graph in Postgres tables

- **Status:** Accepted
- **Date:** 2026-11-29

## Context
Graph RAG (DESIGN.md §8.2) needs entities, typed edges between them, and 1–2 hop traversal. At S&P 100 scale the graph is small: tens of thousands of entities and about 100k edges. Every edge must point back to the filing chunk that states it, so answers stay cited.

## Decision
Store the graph in Postgres as `graph_entities` and `graph_edges`, next to `chunks`. Traverse with recursive CTEs. Resolve entity names with normalization, an alias array and `pg_trgm` similarity.

## Consequences
- No new service to deploy, back up or keep in sync. Edges join directly to `chunks` and `companies`.
- Re-extraction is an upsert on `(source_id, target_id, relation, chunk_id)`, like every other pipeline (§3.1 principle 5).
- Recursive CTEs get slow past 3–4 hops on large graphs. The agent is capped at 2 hops.

## Alternatives considered
- **Neo4j:** Cypher is easier for deep traversals and it has graph algorithms built in. It adds a service and a sync path from Postgres, and our queries are shallow.
- **Microsoft GraphRAG (community summaries):** answers corpus-wide "global" questions, but needs an LLM pass to summarize every community and rebuilds when the graph changes. Deferred until the eval shows a need.
- **Apache AGE (Cypher inside Postgres):** not available on Neon.
