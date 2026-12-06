# AlphaLens — System Design

| | |
|---|---|
| **Status** | Draft v1.2 |
| **Last updated** | 2026-12-06 (v1.2: relationship data plan, event impact analysis §8.3, delivery status) |
| **Scope** | MVP (v1) |
| **Decision records** | [docs/adr/](adr/) |

---

## 1. Overview

AlphaLens is an AI research platform for US equities. It combines two capabilities:

1. **Research Copilot**: users ask questions in natural language. The system retrieves from SEC filings, structured financials, and news events, and answers with citations that link back to the source passage.
2. **Sentiment Signal**: news is continuously converted into structured sentiment events. These events are aggregated into a daily signal and evaluated with event studies, information coefficient (IC), and a cost-aware long-short backtest.

### 1.1 Goals
- Grounded answers: every factual claim links to a source chunk or event.
- Production engineering: idempotent pipelines, observability, evals in CI, cost controls, auth, and multi-tenancy.
- Rigorous signal methodology: point-in-time data, transaction costs, and significance testing.

### 1.2 Non-goals (v1)
- Trade execution or brokerage integration.
- Intraday or tick-level data.
- Earnings call transcripts (paid data; planned for v2).
- Investment advice. The UI states "Not investment advice".

### 1.3 Success metrics
| Area | Metric | v1 target |
|---|---|---|
| Retrieval | Recall@8 on golden set | ≥ 0.80 |
| Answers | Faithfulness (LLM judge) | ≥ 0.90 |
| Text-to-SQL | Execution accuracy | ≥ 0.85 |
| Extraction | `event_type` macro-F1 | ≥ 0.75 |
| Latency | Chat time-to-first-token p50 | < 2.5 s |
| Pipelines | Daily DAG success rate | ≥ 99% |

Targets are initial guesses and will be re-set after the first baseline eval.

---

## 2. Scope

### 2.1 MVP features
| ID | Feature | Description |
|---|---|---|
| F1 | Research Chat | Streaming Q&A with citations; a side panel shows the cited passage |
| F2 | Company Page | XBRL financial charts, filing timeline, candlestick chart with event markers, sentiment series |
| F3 | Event Feed | Live news events with ticker, type, sentiment, and confidence; duplicate stories are clustered |
| F4 | Signal Lab | Event-study CAR curves, IC time series, long-short backtest PnL, with adjustable parameters |
| F5 | Watchlist | Followed companies; the home page shows their latest events |
| F6 | Auth & tenancy | Per-user conversations and watchlists |
| F7 | Admin | Eval trends, LLM cost, pipeline status |
| F8 | Impact Analysis (v1.2 extension, §8.3) | For a news or macro event, the companies it may affect through supply-chain, competitor and ownership links, with the path, the filing evidence for each link, and how similar past events moved prices |

### 2.2 Universe
v1 covers the S&P 100 and five years of 10-K, 10-Q, and 8-K filings. Expansion to the S&P 500 comes after the pipelines are stable. As of 2026-12-06, 11 companies are loaded (10-K only).

The knowledge graph reaches beyond the universe: every SEC registrant is a known company (§5), and foreign suppliers such as TSMC and ASML enter through their 20-F. Companies outside the universe appear as graph nodes and in impact paths, without news or signal coverage.

### 2.3 Future (v2+)
Daily email brief, alerts (sentiment shock or new 8-K), year-over-year 10-K diff, earnings call transcripts.

---

## 3. Architecture

```
                    ┌────────────────────────────────────┐
                    │  Next.js 15 (React + TypeScript)   │
                    │ Research · Company · Feed · Signals│
                    └─────────────────┬──────────────────┘
                                      │ REST + SSE
                    ┌─────────────────▼──────────────────┐
                    │           FastAPI (API)            │
                    │   auth · rate limit · quotas       │
                    │  ┌──────────────────────────────┐  │
                    │  │ Research Agent (Claude tools)│  │
                    │  └──────────────────────────────┘  │
                    └───┬─────────────────────┬──────────┘
                        │                     │ enqueue
          ┌─────────────▼─────────┐    ┌──────▼───────┐    ┌──────────────┐
          │ PostgreSQL 16         │    │   Redis 7    │◄───│ arq workers  │
          │  app DB:              │    │ cache · queue│    │ on-demand    │
          │   relational          │    │ rate limits  │    │ backtests    │
          │   + pgvector (HNSW)   │    └──────────────┘    └──────────────┘
          │   + tsvector (BM25)   │
          │  airflow DB (metadata)│
          └─────────────▲─────────┘
                        │
     ┌──────────────────┴────────────────────────────────────────┐
     │                        Airflow 3                          │
     │ api-server · scheduler · dag-processor · triggerer        │
     └──────────────────────────┬────────────────────────────────┘
                                │ imports
                  ┌─────────────▼──────────────┐
                  │  alphalens_core (package)  │  ◄── also imported by FastAPI
                  │ ingestion · rag · extraction│
                  │ signals · sql_guard · llm   │
                  └────────────────────────────┘

  Observability: Langfuse (LLM traces, cost) · OpenTelemetry → Grafana · Sentry
```

### 3.1 Principles
1. **One Postgres instance** holds relational data, vectors (pgvector), and full-text search (tsvector). A single query can combine metadata filters, vector search, and BM25. See [ADR-0001](adr/0001-pgvector-as-vector-store.md).
2. **Separate workloads**: the API serves low-latency requests, Airflow runs scheduled and batch DAGs, and arq runs user-triggered async jobs. See [ADR-0002](adr/0002-airflow-for-orchestration.md).
3. **Thin DAGs and a shared core**: business logic lives in `alphalens_core`, which FastAPI and Airflow both import. DAGs only orchestrate. See [ADR-0004](adr/0004-monorepo-shared-core.md).
4. **The agent orchestrates tools**: the model decides which tools to call; the pipeline is not hard-coded. See [ADR-0003](adr/0003-self-hosted-agent-loop.md).
5. **Everything is idempotent**: every write is an upsert on a natural key, so any job can be re-run safely.

---

## 4. Tech stack

### 4.1 Frontend
| Concern | Choice |
|---|---|
| Framework | Next.js 15 (App Router), React 19, TypeScript |
| UI | Tailwind CSS, shadcn/ui |
| Market charts | TradingView Lightweight Charts |
| Other charts | Recharts |
| Data fetching | TanStack Query; SSE for chat streaming |
| API types | `openapi-typescript`, generated from the FastAPI OpenAPI schema |
| E2E tests | Playwright |

### 4.2 Backend
| Concern | Choice |
|---|---|
| Runtime | Python 3.12, FastAPI, Pydantic v2 |
| ORM / migrations | SQLAlchemy 2.0 (async), Alembic |
| On-demand jobs | arq (Redis-backed, asyncio) |
| SQL guard | `sqlglot` AST allow-list and a read-only DB role |
| Parsing | `sec-parser`, BeautifulSoup, custom Item splitter |
| Numerics | pandas, numpy, scipy, statsmodels |
| Tests | pytest, pytest-asyncio, testcontainers |
| Quality | ruff, mypy, pre-commit |

### 4.3 AI
| Concern | Choice |
|---|---|
| LLM SDK | Anthropic Python SDK |
| Agent / chat model | `claude-opus-5-5` with adaptive thinking and streaming |
| Extraction model | `claude-haiku-5-5`, chosen for cost because extraction is the highest-volume LLM workload. The extraction eval must meet the §1.3 target; if it falls short, escalate low-confidence cases to `claude-opus-5-5` |
| Structured extraction | Structured Outputs (strict JSON schema) |
| Historical backfill | Message Batches API |
| Cost | Prompt caching on the system prompt and tool definitions; Redis answer cache (§8.1) |
| Safety | Handle `refusal` stop reasons; server-side fallback enabled |
| Embeddings | Voyage `voyage-finance-2` (1024-d) |
| Reranker | Voyage rerank (swappable for `bge-reranker`) |

### 4.4 Data and orchestration
| Concern | Choice |
|---|---|
| OLTP + vectors + FTS | PostgreSQL 16, pgvector (HNSW), tsvector (GIN) |
| Cache / queue / rate limits | Redis 7 |
| Orchestration | Apache Airflow 3 (TaskFlow, Assets, dynamic task mapping, deferrable operators) |

### 4.5 Infrastructure and operations
| Concern | Choice |
|---|---|
| Local | Docker Compose |
| Deploy, stage 1 | Vercel (web), Railway/Fly.io (API, arq, Airflow on LocalExecutor), Neon (Postgres + pgvector), Upstash Redis |
| Deploy, stage 2 | AWS: ECS Fargate, RDS Postgres, ElastiCache, MWAA; Terraform |
| CI/CD | GitHub Actions |
| Auth | Clerk |
| LLM observability | Langfuse |
| General observability | OpenTelemetry, Prometheus, Grafana, Sentry |
| Secrets | `.env` locally; AWS Secrets Manager in production (also used as the Airflow secrets backend) |

---

## 5. Data sources

| Data | Source | Notes |
|---|---|---|
| Company reference (ticker, CIK) | SEC `company_tickers.json` | Free. The whole file is loaded into `companies` (about 10k registrants, `in_universe = false` except the tracked set), so graph entity resolution can map any US-listed name to a ticker and CIK. Today it is read only to look up tracked tickers |
| 10-K / 10-Q / 8-K | SEC EDGAR (submissions API, Archives) | Free; 10 req/s limit; a descriptive User-Agent is required. Only 10-K is ingested so far |
| 20-F | SEC EDGAR | Annual reports of foreign private issuers (TSMC, ASML, …). Source of graph edges for non-US suppliers (§8.2) |
| 13F-HR | SEC EDGAR | Quarterly US-listed equity holdings of managers with over $100M in 13(f) securities (e.g. Berkshire Hathaway). Which universe companies file one is checked per company. Structured data (no LLM); source of `owns` edges. Holdings are listed by CUSIP, mapped to tickers with OpenFIGI (free). Private holdings (venture arms such as GV) are not covered |
| Financials | SEC XBRL `companyfacts` API | Free |
| News | Finnhub company news | In use. Free tier; ticker-tagged. Massive news can be added later |
| Macro and geopolitical events | GDELT 2.0 events and GKG | Free, no key, 15-minute updates, global, with locations and themes. Covers events company news misses: earthquakes, sanctions, strikes, export controls (§8.3) |
| Material events | 8-K filings | Free; the highest-quality company event source. Also adds contract and partnership edges between 10-Ks |
| Social (v2) | Reddit API | Deferred |
| Prices | Tiingo EOD | In use (`prices_eod`). Decided: stays on Tiingo; yfinance is not used (unofficial, unstable) |
| Benchmark | SPY daily | Used for abnormal returns |
| Graph eval ground truth | Third-party supplier/customer data extracted from 10-Ks, with sec.gov links | Used only to measure extraction precision and recall (§13), never as graph input |

**Why build the relationship data rather than buy it:** commercial supply-chain data (Bloomberg SPLC, FactSet Revere) has wider coverage and revenue weights for most links, but it is paid, not available to this project, and its licences forbid use in a public product. The portfolio value of this project is building that data with LLM extraction and proving its quality. The gaps of free data and how each is covered:

| Commercial data has | Gap in SEC data | Mitigation |
|---|---|---|
| Revenue share on most links | Only customers above ~10% of revenue are disclosed | Store `revenue_pct` when stated; otherwise a default weight by relation type (§8.3) |
| Plant locations | 10-Ks give regions, not sites | Extract Item 2 (Properties) into `has_facility_in` edges |
| Non-US companies (Samsung, SK Hynix) | Not SEC filers | Edges stated about them in US filers' and 20-F filers' reports (reverse links) |
| Ownership | Not in 10-K | 13F holdings |

---

## 6. Pipelines (Airflow)

### 6.1 DAG dependencies
```
 sec_filings_daily ──────────────► Asset(chunks) ──────────────┐
 xbrl_financials_daily ──────────► Asset(financial_facts) ─────┤
 prices_eod ─────────────────────► Asset(prices_daily) ──┐     │
 news_ingest (every 5 min) ──────► Asset(news_events) ───┤     │
 news_backfill (manual) ─────────► Asset(news_events)    │     │
                                                         ▼     │
                     sentiment_signals (triggered by prices_daily)
                                     │                         │
                                     ▼                         ▼
                              Asset(signal_results)      nightly_eval
```

### 6.2 DAG catalogue
| DAG | Schedule (America/New_York) | Tasks |
|---|---|---|
| `sec_filings_daily` | Weekdays 18:00 | `fetch_submissions` → `download_filing` (mapped per filing) → `parse_sections` → `chunk_and_embed` → `validate` |
| `xbrl_financials_daily` | Weekdays 18:30 | `fetch_companyfacts` → `upsert_facts` → `refresh_views` → `validate` |
| `prices_eod` | Weekdays 17:30 | `fetch_ohlcv` → `validate` → `upsert` |
| `news_ingest` | Every 5 min; `max_active_runs=1`; `catchup=False` | `fetch_news` → `dedup_cluster` → `llm_extract` |
| `sentiment_signals` | Asset-scheduled on `prices_daily` | `aggregate_sentiment` → [`event_study`, `compute_ic`, `backtest`] |
| `sec_reference_weekly` | Sundays 06:00 | `fetch_company_tickers` → `upsert_companies` (all registrants, `in_universe` untouched) |
| `graph_build` | Asset-scheduled on `chunks` | `extract_graph` (new 10-K/20-F/8-K chunks, Batch API) → `resolve_graph` → `validate` |
| `sec_13f_quarterly` | 15 Feb/May/Aug/Nov | `fetch_13f` (filers in the universe) → `map_cusips` → `upsert_owns_edges` |
| `gdelt_ingest` | Every 15 min; `catchup=False` | `fetch_events` → `filter_themes_and_places` → `link_entities` (§8.3) |
| `nightly_eval` | Daily 02:00 | [`retrieval_eval`, `sql_eval`, `extraction_eval`] → `write_eval_run` → `alert_on_regression` |
| `news_backfill` | Manual; params `start`, `end` | `fetch_history` → `submit_batch` → deferrable wait → `ingest_results` |

### 6.3 Conventions
- **Idempotency**: tasks process their `data_interval` and upsert on natural keys.
- **Backfill**: historical loads reuse the daily DAGs through `airflow backfill`.
- **Pools**: `edgar_pool` keeps SEC traffic under its rate limit; `llm_pool` caps concurrent Claude calls.
- **Deferrable waits**: Batch API polling runs on the triggerer and does not hold a worker slot.
- **XCom carries IDs only**. Bulk data moves through Postgres.
- **Retries**: `retries=3` with exponential backoff.
- **Alerting**: an `on_failure_callback` posts to Slack or email.
- **Data quality**: each DAG ends with a `validate` task (row counts, nulls, date continuity). A failure blocks downstream assets.
- **Tests**: CI runs a DagBag import test and DAG structure tests.

---

## 7. Processing logic

### 7.1 Filings to chunks
1. Split each filing by Item (1, 1A, 7, 7A, 8, …). Chunks never cross a section boundary.
2. Inside a section, use a recursive splitter: about 800 tokens per chunk, with 15% overlap.
3. Tables become standalone markdown chunks with `is_table = true`.
4. Before embedding, add a contextual header to each chunk, for example `[NVDA | 10-K | FY2025 | Item 7 MD&A | Data Center]`.
5. Natural key: `(accession_no, item_code, chunk_idx)`.

### 7.2 XBRL to financials
Map 25 core metrics (revenue, net income, EPS diluted, gross profit, operating cash flow, balance-sheet totals, …) from SEC `companyfacts` into the long table `financial_facts` (`alphalens_core.xbrl.METRICS`). A wide view, `v_financials` (one row per company and fiscal period: FY, Q1, Q2, Q3), is exposed to text-to-SQL.

Rules learned from the data:
- Each metric lists candidate us-gaap concepts in priority order; per period and filing, the first one that filing reports wins (companies switch concepts, e.g. Apple's revenue tag changed in 2018).
- A fact's `fy`/`fp` describe the filing that reported it, not its own period (FY2024 revenue reappears in the FY2026 10-K tagged fy=2026). A period is labelled from the filing in which it is the current period. Six- and nine-month year-to-date amounts stay unlabelled.
- Every (period, filing) is stored; the view takes the latest filed, so restatements win.
- Known gaps: Q4 is not reported separately and is not derived yet; banks have no gross profit or inventory; JPM's quarterly revenue uses a concept outside the list.

### 7.3 News to events
```
fetch → url_hash dedup → embed(title + summary)
  → cosine vs same-ticker articles from the last 72h
       ≥ 0.85 → attach to the existing event_cluster   (0.90 in the first draft;
                 measured on 30 days of news, see news/clustering.py)
       else   → create a new cluster
  → structured extraction (one call per new cluster) → news_events
```

Extraction schema:
```json
{
  "tickers": [{"symbol": "NVDA", "relevance": 0.95}],
  "event_type": "earnings_beat | earnings_miss | guidance_raise | guidance_cut | m_and_a | lawsuit | regulatory | product_launch | exec_change | analyst_rating | macro | other",
  "sentiment": -1.0,
  "confidence": 0.0,
  "magnitude": "low | medium | high",
  "is_new_information": true,
  "summary": "string",
  "rationale": "string"
}
```
Article text is untrusted input. The prompt treats it as data, and the strict output schema limits what an injected instruction can change.

### 7.4 Signal computation
1. **Point-in-time alignment**: an event published after 16:00 ET maps to the next trading day (`effective_trade_date`).
2. **Daily score**: `Σ sentiment × confidence × relevance × w(magnitude)`, counted once per cluster. The event count is stored alongside the score.
3. **Event study**: abnormal returns from a market model against SPY (estimation window [-250, -30]). Report CAR[-1,+1], CAR[0,+5], and CAR[0,+20], grouped by event type and sentiment sign, with t-stats.
4. **IC**: daily cross-sectional Spearman correlation of the score with N-day forward returns. Report mean IC, IC IR, and t-stat.
5. **Backtest**: quintile long-short with 1-day and 5-day rebalancing and 10 bps per side. Report Sharpe, max drawdown, and turnover.

> Expectation: a signal built from free news may be weak after costs. The aim is a methodology that is correct and honestly reported, not an impressive equity curve.

---

## 8. Retrieval (RAG)

```
query
 → query understanding (LLM): tickers, period, form types, sections
                               → metadata filter + 1–3 rewritten queries
 → hybrid retrieval (single SQL statement)
      pgvector top-50 (filtered)  +  tsvector BM25 top-50 (filtered)
      → Reciprocal Rank Fusion (k = 60)
 → rerank → top-8
 → chunks passed to Claude as document blocks with citations enabled
 → answer + cited_text → UI highlights the source span
```

Reference query:
```sql
WITH vec AS (
  SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> :qvec) AS r
  FROM chunks
  WHERE company_id = ANY(:companies) AND fiscal_year >= :from_year
  ORDER BY embedding <=> :qvec LIMIT 50
),
bm25 AS (
  SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank(tsv, q) DESC) AS r
  FROM chunks, plainto_tsquery('english', :qtext) q
  WHERE company_id = ANY(:companies) AND fiscal_year >= :from_year AND tsv @@ q
  ORDER BY ts_rank(tsv, q) DESC LIMIT 50
)
SELECT id, SUM(1.0 / (60 + r)) AS score
FROM (SELECT * FROM vec UNION ALL SELECT * FROM bm25) t
GROUP BY id ORDER BY score DESC LIMIT 50;
```

**Why hybrid:** filings are dense with exact tokens (product names, Item numbers, figures) that pure vector search tends to miss. BM25 covers them.

### 8.1 Answer cache (Redis)
Repeated questions are common (example prompts, popular tickers, retries), and one cited answer costs about $0.08 on `claude-opus-5-5`. Exact repeats are served from Redis instead of re-running retrieval and generation.

| Aspect | Choice |
|---|---|
| Key | `answer:{tickers}:v{prompt_version}:{model}:{effort}:{k}:{sha256(normalized question)}`. `{tickers}` is the sorted ticker list joined by `,`, or `_all` when none is given. Normalization: trim, collapse whitespace, lowercase |
| Value | The full JSON answer (parts, citations, sources) plus `cached_at` |
| TTL | 24 hours |
| Invalidation | Any change to the key's inputs (prompt, model, effort, k) produces a new key. After a successful filing ingest for ticker T, delete keys whose `{tickers}` contains T, and all `answer:_all:*` keys |
| Not cached | Refusals and errors |
| Hosting | Local docker-compose Redis; Upstash in stage 1; ElastiCache in stage 2 |

Semantic caching (embedding similarity between questions) is deferred: a near-match can return an answer to a subtly different question, and the retrieval eval should first show where it is safe.

### 8.2 Graph RAG (company knowledge graph)
Vector and BM25 retrieval answer questions about one passage. They miss questions whose answer is a set of relationships spread across filings: "which of our companies depend on TSMC?", "who does NVIDIA name as competitors, and which of them are in the universe?", "what links Microsoft and OpenAI?". These need entities and the edges between them. See [ADR-0006](adr/0006-graph-in-postgres.md).

**Build (offline, per filing):**
```
10-K chunks from Items 1, 1A, 7 (business, risk factors, MD&A)      [built]
 + 10-K Item 2 (properties)                                          [planned]
 + 20-F chunks from Items 3.D, 4, 5 (risk factors, the company,
   operating review)                                                 [planned]
 + 8-K Items 1.01 and 8.01 (material agreements, other events)       [planned]
 → LLM extraction (Haiku 5.5, structured output), one call per chunk:
     entities  {name, type}
     relations {source, relation, target, evidence quote,
                revenue_pct?}                                        [revenue_pct planned]
 → entity resolution at write time: tracked companies by ticker; any other SEC
   registrant by name or ticker against the full companies table [planned]; others by normalized
   name (case, punctuation, legal suffixes; products also drop the maker's brand and
   words such as "platform") or by an alias the text gives ("..., or TSMC")
 → upsert graph_entities, graph_edges (one edge row per chunk that states it)
 → resolve-graph, after extraction: merge entities whose alias is another's name;
   pairs of one type whose names contain each other or are near-equal go to the
   model in batches ("USG" / "U.S. government": same; "California" / "Santa Clara,
   California": different). Merged names become aliases of the survivor.
```

| Entity type | Examples |
|---|---|
| `company` | Taiwan Semiconductor, OpenAI, AMD |
| `product` | iPhone, H100, Azure |
| `regulator` | FTC, European Commission |
| `geography` | China, Taiwan |

| Relation | Meaning (source → target) |
|---|---|
| `supplier_of` | source supplies target |
| `customer_of` | source buys from target. Stored reversed as `supplier_of`, so one edge answers both directions |
| `competitor_of` | source names target as a competitor |
| `partner_of` | alliance, joint venture, investment |
| `produces` | company makes or sells a product |
| `depends_on` | a material dependency that is not a plain supply contract (a platform, a license, a single region) |
| `regulated_by` | subject to a regulator or a proceeding by it |
| `operates_in` | material operations or revenue in a geography |
| `has_facility_in` | planned: a plant, fab or data center in a geography, from Item 2 (Properties). Finer than `operates_in`; what a regional disruption hits first (§8.3) |
| `owns` | planned: holds shares of target. From 13F, not the LLM; the edge cites the 13F accession number and stores shares, value and the 13F period |

**Edge attributes (planned):**
- `revenue_pct`: on `supplier_of`, the share of the supplier's revenue that comes from the customer, only when the text states it ("Apple accounted for 25% of our net revenue"). Extracted with the relation; the number must appear in the evidence quote. NULL otherwise, which is most edges.
- `filed_at`: the filing date of the source, denormalized from the chunk, so queries can prefer the newest statement of an edge and drop ones no longer repeated.

Relations are checked before they are stored: the evidence quote must appear in the chunk, and the entity types must fit the relation (`produces` needs a product target). Relations come only from the filer's own text: a 10-K states its filer's view, so every edge keeps `chunk_id` and the quoted evidence. No edge exists without a source passage, which keeps the §1.1 citation goal; `owns` edges cite their 13F filing instead of a chunk. Symmetric relations (`competitor_of`, `partner_of`) are stored as stated and read in both directions.

**Status (2026-12-06):** tables, 10-K extraction and entity resolution are built (branch `feat/graph-rag`). `search_graph` is not built yet.

**Query (agent tool `search_graph`):**
1. Resolve the entity names in the call to `graph_entities` (normalized name, then aliases, then trigram similarity).
2. Expand up to 2 hops with a recursive CTE, filtered by relation types if given.
3. Return edges grouped by relation, each with its evidence passage as a `search_result` block, so the answer cites the filing text that states the edge.

**Not in v1:** community detection and community summaries (the Microsoft GraphRAG "global search"). At 11–100 companies, traversal plus the agent's own synthesis covers the questions above. Revisit if the graph-question eval shows global questions failing.

**Cost:** Items 1, 1A and 7 of the current 11 10-Ks are about 690 chunks and 0.5M tokens, so one full build on Haiku 5.5 is about $0.30 (half that through the Batch API). A new filing re-extracts only its own chunks; `prompt_version` is stored so a prompt change can rebuild the graph.

### 8.3 Event impact analysis (v1.2 extension, planned)
Plain RAG answers "TSMC paused some fabs after an earthquake". This feature answers "which companies could that affect, through which links, and how did prices move after similar events", with a path for each company and a citation for every link.

**Example.** GDELT reports an earthquake in Taiwan; Finnhub reports TSMC pausing fabs.
```
(event: Taiwan earthquake) ─affects─► (geography: Taiwan)
  Taiwan ◄─has_facility_in─ TSMC                         link: GDELT location + TSMC 20-F Item 4
  TSMC ─supplier_of─► Apple, Nvidia, AMD                 hop 1: customers, negative
  TSMC ─competitor_of─ Samsung, Intel                    hop 1: competitors, possibly positive
  Nvidia ─supplier_of─► Microsoft, Meta                  hop 2: GPU supply, weaker
Analog: past "TSMC production disruption" events, CAR[0,+3] per company (§7.4)
```

**Pipeline:**
1. **Events in.** Company events from `news_events` (Finnhub) and 8-K; macro events from GDELT, kept only when the theme is on an allow-list (natural disaster, sanction, export control, strike, conflict, outage) and the location or actor matches a graph entity.
2. **Link the event to entities.** A company event is already linked by `company_id`. A macro event is linked to geography and company entities by location and actor names through the §8.2 resolver; an LLM call confirms each link and quotes the text that supports it. Links go to `event_links`.
3. **Propagate over the graph.** From each linked entity, expand up to 2 hops over `has_facility_in`, `operates_in`, `supplier_of`, `depends_on`, `competitor_of` and `owns`. Each relation has a fixed direction and sign of impact:

| Relation crossed | Impact flows | Sign |
|---|---|---|
| `has_facility_in`, `operates_in` | geography → company | same as the event |
| `supplier_of` | supplier → customer (supply shock); customer → supplier (demand shock) | same |
| `depends_on` | dependency → dependent | same |
| `competitor_of` | company → competitor | opposite, low weight (substitution is uncertain) |
| `owns` | held company → owner, scaled by the stake's share of the owner's assets | same. Never owner → held company: a drop in the owner's share price does not change the held company's business |

   Weight of a link = `revenue_pct` when stated, otherwise a default per relation (to be calibrated on the impact eval). Path weight = product along the path; paths below a threshold are dropped. Only companies with a ticker are scored.
4. **Historical analogs.** For each scored company, the event study (§7.4) gives average CAR[0,+3] and CAR[0,+20] after past events of the same type for that company, and for companies reached through the same relation. Requires W5.
5. **Answer.** The agent tool `analyze_event_impact` returns the paths with each link's evidence, and the analog statistics. The answer separates three things and labels them: documented links (cited), inferred impact (direction and path weight, not a forecast), and historical averages (with sample size).

**Scope rules:**
- No documented path, no answer. "Google fell x% today; how does that affect the sushi industry?" finds no link in the graph and gets that answer, with the reason; the agent does not build a speculative chain through general macro effects.
- No price forecasts. Analog figures are labelled historical averages, with sample size and t-stat.
- The direction rules above are applied in code, not left to the model.

**Not in scope:** intraday reaction, private-company links beyond what filers state, and impact paths longer than 2 hops.

---

## 9. Research agent

### 9.1 Tools
| Tool | Purpose |
|---|---|
| `search_filings(query, tickers?, form_types?, date_range?, sections?)` | Qualitative questions, through hybrid RAG |
| `query_financials(sql)` | Quantitative questions, through guarded text-to-SQL. The agent writes the SQL itself from the view schema in the tool description (no second model call); guard errors go back to it as error results to fix |
| `search_news_events(tickers, date_range, event_types?, min_abs_sentiment?)` | News and events |
| `search_graph(entities, relations?, hops?)` | Relationships between companies, products, regulators and regions, with the filing passage that states each one (§8.2) |
| `get_sentiment_series(ticker, date_range)` | Sentiment trend |
| `get_price_series(ticker, date_range)` | Prices |
| `get_signal_stats(ticker?, event_type?)` | Historical reaction to similar events |
| `analyze_event_impact(event_id? \| description?)` | Planned (§8.3): companies reachable from an event through the graph, with paths, link evidence and historical analogs |

Built so far: `search_filings`, `query_financials`, `search_news_events`.

### 9.2 Text-to-SQL guard
1. The model sees only the schemas of allow-listed views.
2. `sqlglot` parses the generated SQL. Only a single `SELECT` that references allow-listed views is accepted.
3. `LIMIT 500` is injected when it is missing.
4. The query runs under a read-only role with `statement_timeout = 3s`.
5. On error, the message is returned to the model as an error tool result; repairs count toward the 8-call cap.
6. Table functions in FROM (`generate_series`, …) and server functions (`pg_*`, `dblink`, `current_setting`, …) are rejected. A dedicated read-only database role is still to do; `SET TRANSACTION READ ONLY` covers writes until then.

### 9.3 Loop
- A self-hosted tool-use loop on the Messages API inside FastAPI ([ADR-0003](adr/0003-self-hosted-agent-loop.md)).
- Tool status events and tokens stream to the client over SSE.
- At most 8 tool calls per turn.
- Prompt caching on the system prompt and tool definitions.
- Every call is traced in Langfuse and recorded in `llm_calls`.
- `refusal` stop reasons are handled, with server-side fallback enabled.

---

## 10. Data model

```sql
-- reference
companies(id, ticker UNIQUE, cik UNIQUE, name, sector, industry, in_universe)
          -- planned: all SEC registrants, in_universe = true only for the tracked set

-- filings
filings(id, company_id, accession_no UNIQUE, form_type, filed_at,
        period_of_report, fiscal_year, fiscal_period, url, status)
filing_sections(id, filing_id, item_code, title, text, token_count)
chunks(id, section_id, company_id, chunk_idx, content, context_header,
       is_table, token_count,
       embedding vector(1024),          -- HNSW (vector_cosine_ops)
       tsv tsvector,                    -- GIN
       form_type, fiscal_year, filed_at)  -- denormalized for filtering

-- financials
financial_facts(id, company_id, concept, source_tag, value, unit, period_start, period_end,
                fiscal_year, fiscal_period, form_type, filed_at, accession_no,
                UNIQUE NULLS NOT DISTINCT(company_id, concept, period_start, period_end, accession_no))
                -- period_start is NULL for balance-sheet (point-in-time) values
VIEW v_financials  -- one row per company and fiscal period (FY, Q1-Q3); latest filed value wins

-- prices
prices_daily(symbol, date, open, high, low, close, adj_close, volume,
             div_cash, split_factor, PRIMARY KEY (symbol, date))
             -- keyed by symbol so the SPY benchmark fits; join companies on ticker

-- news and signals
news_articles(id, source, url, url_hash UNIQUE, title, summary, body,
              published_at, fetched_at, embedding vector(1024), cluster_id)
event_clusters(id, first_seen_at, canonical_article_id, article_count)
-- one row per (cluster, company): sentiment and relevance are per company
news_events(id, cluster_id, company_id, event_type, sentiment, confidence,
            magnitude, is_new_information, relevance, summary, rationale,
            model, prompt_version, extracted_at, effective_trade_date)
-- knowledge graph (§8.2)
graph_entities(id, name, normalized_name, type, company_id NULL, aliases TEXT[],
               UNIQUE(type, normalized_name))
graph_edges(id, source_id, target_id, relation, chunk_id, evidence, confidence,
            model, prompt_version, extracted_at,
            UNIQUE(source_id, target_id, relation, chunk_id))
graph_extractions(chunk_id PRIMARY KEY, model, prompt_version, extracted_at)
            -- which chunks were processed, including those with no relations
-- planned (v1.2):
--   graph_edges + revenue_pct NUMERIC NULL, filed_at DATE,
--                 source_accession_no NULL, attributes JSONB  -- 13F: shares, value_usd, period
--   graph_edges.chunk_id becomes NULL-able; CHECK (chunk_id IS NOT NULL OR source_accession_no IS NOT NULL)
macro_events(id, source, source_event_id UNIQUE, occurred_at, theme, title,
             locations TEXT[], actors TEXT[], tone, url, fetched_at)   -- GDELT (§8.3)
event_links(id, event_kind, event_id, entity_id, link_type, evidence,
            model, prompt_version, created_at,
            UNIQUE(event_kind, event_id, entity_id))
            -- event_kind: news_event | macro_event | filing (8-K)

sentiment_daily(company_id, trade_date, score, event_count,
                PRIMARY KEY (company_id, trade_date))
signal_results(id, run_id, signal_name, params jsonb, metric, value, computed_at)
backtest_jobs(id, user_id, params jsonb, status, result jsonb, created_at)

-- users and chat
users(id, auth_provider_id UNIQUE, email, created_at)
watchlists(user_id, company_id, added_at, PRIMARY KEY (user_id, company_id))
conversations(id, user_id, title, created_at)
messages(id, conversation_id, role, content jsonb, created_at)
message_citations(id, message_id, chunk_id NULL, news_event_id NULL,
                  cited_text, position)

-- operations
llm_calls(id, purpose, model, input_tokens, output_tokens, cache_read_tokens,
          latency_ms, cost_usd, trace_id, created_at)
eval_runs(id, suite, git_sha, metrics jsonb, created_at)
```
Pipeline run history comes from the Airflow metadata DB and is not duplicated in the app DB.

---

## 11. API

```
POST   /api/chat/conversations
POST   /api/chat/conversations/{id}/messages          → text/event-stream
GET    /api/chat/conversations/{id}

GET    /api/companies?q=
GET    /api/companies/{ticker}
GET    /api/companies/{ticker}/financials
GET    /api/companies/{ticker}/filings
GET    /api/companies/{ticker}/prices?from&to
GET    /api/companies/{ticker}/sentiment?from&to

GET    /api/events?tickers&types&from&to&min_sentiment&cursor
GET    /api/signals/event-study?event_type&horizon
GET    /api/signals/ic?horizon
POST   /api/signals/backtest                         → 202 { job_id }
GET    /api/signals/backtest/{job_id}

GET    /api/watchlist     POST /api/watchlist     DELETE /api/watchlist/{ticker}

GET    /api/admin/evals   /api/admin/costs   /api/admin/pipelines
GET    /healthz   /readyz   /metrics
```

Built so far (W3): `POST /api/agent {question}` streams one stateless agent run as SSE events
`tool_start`, `tool_end`, `text`, `done` (answer, citations, tool calls, cost) and `error`.
The conversation endpoints stream the same events and add `GET /api/chat/conversations`
(recent list). Earlier turns go to the model as plain question/answer text only (last 10),
not their tool calls or search results: follow-ups stay understandable and each turn
costs about the same; the agent re-runs tools when it needs the data again. Messages
store the full `done` payload so the UI can redraw past answers with citations.
No accounts yet, so `user_id` is NULL and everyone with the access key shares the list.

---

## 12. Frontend

| Route | Content |
|---|---|
| `/research` | Conversation list · streaming chat with tool status · citation panel |
| `/company/[ticker]` | Candlestick chart with event markers · sentiment series · financials · filings · news |
| `/feed` | Live events, filterable by watchlist, type, and sentiment |
| `/signals` | CAR curves · IC series · backtest PnL with parameters |
| `/admin` | Eval trends · LLM cost · DAG status |

---

## 13. Evaluation

| Suite | Dataset | Metrics |
|---|---|---|
| Retrieval | ~100 hand-labelled (question → relevant chunks) | Recall@8, MRR; ablation: vector, BM25, hybrid, hybrid + rerank |
| Answer | Same set, with reference answers | Faithfulness (LLM judge), citation precision |
| Text-to-SQL | ~50 (question → expected result) | Execution accuracy |
| Extraction | ~200 hand-labelled articles | `event_type` macro-F1; sentiment correlation with labels |
| Graph | Sampled edges; relationship questions in the agent set (tag `graph`); external supplier/customer data for the same companies (§5) | Edge precision (does the evidence state the edge, LLM judge); **edge recall and precision against the external set**, per relation; `revenue_pct` exact match; agent pass rate on `graph` cases with and without `search_graph`. |
| Impact (§8.3) | ~20 past events with the companies they hit, labelled from news after the fact (e.g. a fab outage, an export-control rule) | Recall of affected companies in the top 10; precision of the sign; path validity (every link cited). Plus `scope` cases with no documented path, which must be declined |
| Signal | — | IC, t-stat, net Sharpe (reported, not gated) |

- **CI gate**: a small eval subset runs on every PR. A retrieval Recall@8 drop of more than 5 points fails the build.
- **Nightly**: the full suites run in `nightly_eval`. Results go to `eval_runs` and are charted in Admin.

---

## 14. Non-functional requirements

| Area | Approach |
|---|---|
| Reliability | Idempotent upserts; Airflow retries and backfill; validation gates on assets |
| Rate limiting | Airflow pools for external APIs; Redis token bucket per user |
| Cost | Prompt caching; Redis answer cache (§8.1); Batch API for backfills; per-user daily token quota; `llm_calls` dashboard |
| Security | SQL guard; JWT verification; per-user row scoping; secrets in a manager; CORS allow-list |
| Prompt injection | Retrieved and ingested text is treated as data; strict output schemas |
| Reproducibility | `model` and `prompt_version` stored with every extracted event |
| Observability | One trace per request across API → agent → tools → DB; Langfuse for LLM calls; Sentry for errors |
| Compliance | "Not investment advice" disclaimer; SEC fair-access User-Agent |

---

## 15. Repository layout

```
alphalens/
├── apps/
│   ├── web/                    # Next.js + React + TypeScript
│   └── api/                    # FastAPI
│       ├── app/{routers,agent,auth}/
│       └── alembic/
├── packages/
│   └── core/                   # alphalens_core
│       ├── ingestion/          # sec, xbrl, news, prices
│       ├── rag/                # chunking, retrieval, rerank
│       ├── extraction/
│       ├── signals/
│       ├── sql_guard/
│       ├── db/                 # SQLAlchemy models
│       └── llm/                # Claude client wrapper, cost accounting
├── airflow/{dags,plugins,tests}/
├── tasks/                      # arq jobs
├── evals/{datasets,suites}/
├── infra/
│   ├── docker-compose.yml
│   └── terraform/
├── .github/workflows/
└── docs/{DESIGN.md,adr/}
```

---

## 16. Delivery plan

The approach is a walking skeleton first: one thin end-to-end slice, deployed in week 1, followed by one vertical slice per week.

| Week | Deliverable | Status (2026-12-06) |
|---|---|---|
| W1 | **Walking skeleton, deployed.** Monorepo, docker-compose (with Airflow), CI/CD, first migration. One company and one 10-K go through ingest → chunk → embed → retrieve → Claude answer → UI. | Done |
| W2 | Retrieval quality: section-aware chunking, hybrid search, rerank, retrieval eval baseline. S&P 100 filings and XBRL ingestion. | Done for 11 companies (rerank Recall@8 1.00, MRR 0.90). S&P 100 and 10-Q/8-K not loaded |
| W3 | Agent: tools, guarded text-to-SQL, SSE streaming, citations panel. | Done; conversations with history added |
| W4 | News: `news_ingest`, `prices_eod`, `news_backfill`; extraction eval. | Done (macro-F1 0.80); Airflow deployed on Railway |
| W5 | Signals: `sentiment_signals`, arq on-demand backtests; Company and Signals pages. | Not started |
| W6 | LLM telemetry; **Graph RAG (§8.2), added 2026-11-29**; auth, watchlist, feed, admin; `nightly_eval`; CI eval gate. | Telemetry and eval history done. Graph: extraction and resolution done, `search_graph` to do. Auth, watchlist, feed, admin, `nightly_eval`, CI eval gate to do |
| W7 | Hardening: observability, quotas, load test, Terraform (stage 2), README and demo. | Not started |
| W8 | **Graph completion.** `search_graph` tool; full `company_tickers.json` reference load (`sec_reference_weekly`) and resolver against it; `revenue_pct` and `filed_at` on edges; graph eval with external ground truth (recall, precision); universe to S&P 100; `graph_build` DAG. Added 2026-12-06. | Planned |
| W9 | **Graph sources.** 20-F parsing (Items 3.D, 4, 5) for foreign suppliers; 10-K Item 2 → `has_facility_in`; 8-K Items 1.01/8.01 ingestion and extraction; 13F → `owns` edges (`sec_13f_quarterly`, OpenFIGI CUSIP mapping). | Planned |
| W10 | **Events.** `gdelt_ingest` with theme and place filters; `macro_events`, `event_links`; LLM-confirmed event-to-entity linking. | Planned |
| W11 | **Impact analysis (F8, §8.3).** Propagation with direction rules and weights; historical analogs from the W5 event study; `analyze_event_impact` tool; impact eval and `scope` cases; Impact view in the UI. Depends on W5 and W8–W10. | Planned |

Order of the remaining work: W5 (signals) before W11, since analogs need the event study; W8 is the cheapest step with the largest gain (graph becomes queryable and links to tickers); W6 product features (auth, feed, admin) and W7 hardening can run alongside W8–W10.

---

## 17. Open decisions

Defaults are in bold and will be used unless changed.

| # | Decision | Options | Default |
|---|---|---|---|
| D1 | Extraction model | Opus 5.5 ($4 / $20 per MTok) · Haiku 5.5 ($0.10 / $0.50 per MTok) | **Decided: Haiku 5.5** (cost). Agent/chat stays on Opus 5.5 |
| D2 | Agent hosting | Self-hosted loop · Managed Agents (beta; billed per session runtime on top of tokens) | **Self-hosted loop** |
| D3 | Deployment | Stage 1 PaaS · Stage 2 AWS | **Stage 1 first, then Terraform in W7** |
| D4 | News sources | Finnhub · Polygon/Massive · GDELT · Reddit | **Finnhub + 8-K for company events; GDELT for macro events (§8.3); Reddit in v2** |
| D5 | Auth | Clerk · NextAuth | **Clerk** |
| D6 | Embeddings | Voyage (paid) · bge (local, free) | **Voyage `voyage-finance-2`** |
| D7 | Answer and agent model | Opus 5.5 ($4 / $20 per MTok, about $0.08 per answer) · Haiku 5.5 ($0.10 / $0.50, about $0.002) | **Decided for now: Haiku 5.5** (cost during development). Configurable via `ANSWER_MODEL` and `ANSWER_EFFORT`. Re-decide with the §13 answer eval: keep Haiku if it meets the faithfulness target, otherwise move to Sonnet 5.5 or Opus 5.5. The W3 agent also runs on Haiku 5.5 during development (`AGENT_MODEL`); the agent eval decides between Haiku, Sonnet 5.5 and Opus 5.5 |
| D8 | Relationship data | Self-extracted from SEC filings · Bloomberg SPLC / FactSet Revere | **Decided: self-extracted** (10-K, 20-F, 8-K, 13F). No commercial data is available; eval ground truth comes from free third-party 10-K extractions (§5, §13) |
| D9 | Prices | Tiingo · yfinance · Massive | **Decided: Tiingo** (in use). Massive only if intraday or wider coverage is needed |
| D10 | Default link weights when `revenue_pct` is unknown (§8.3) | Fixed per relation · learned from the impact eval | **Fixed per relation first**, then calibrated on the impact eval |

---

## 18. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| 10-K HTML is inconsistent across filers | Bad section splits hurt retrieval | Parser fallback to heading heuristics; validation task flags filings with missing Items |
| XBRL concept drift (companies use different tags) | Missing or wrong financials | Concept alias map; coverage report per company |
| Free news coverage is thin | Weak signal | Use 8-K as the primary event source; report coverage alongside results |
| Look-ahead bias | Inflated backtest | `effective_trade_date`; point-in-time tests in CI |
| LLM cost overrun during backfill | Budget | Batch API; per-DAG token budget; `llm_calls` alerts |
| Wrong or duplicated graph entities ("TSMC" vs "Taiwan Semiconductor") | Missed or false relationships | Normalization and aliases; edge evidence shown with every answer; edge-precision eval |
| Prompt injection via news | Corrupted events | Data-only prompting; strict schema; extraction eval includes adversarial samples |
| Spurious or overreaching impact chains | Confident but wrong answers | Every link cited; direction rules in code; 2-hop cap and weight threshold; decline when no documented path; impact eval with `scope` cases |
| Sparse `revenue_pct` (only >10% customers disclosed) | Weights mostly defaults | Label defaults as such in answers; calibrate on the impact eval |
| GDELT noise and duplicates | False event links | Theme and place allow-lists; LLM-confirmed links with quoted support; dedupe by event and day |
| 20-F layout differs from 10-K | Missed sections for foreign filers | Separate Item map for 20-F; validation flags missing Items |
