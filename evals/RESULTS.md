# Retrieval eval results

Run with `uv run alphalens eval-retrieval [options]`. k = 8 throughout. Until W6 stores
runs in `eval_runs`, record each run that changes a default here.

## Golden set v1: 15 Apple cases

| Date | Corpus | Search scope | hybrid | vector | keyword |
|---|---|---|---|---|---|
| 2026-11-28 | AAPL only (97 chunks) | AAPL | 1.00 / 0.84 | 1.00 / 0.87 | 0.87 / 0.58 |
| 2026-11-28 | 11 companies (1,914 chunks) | AAPL | 1.00 / 0.84 | 1.00 / 0.87 | 0.87 / 0.58 |
| 2026-11-28 | 11 companies | all companies (`--ignore-tickers`) | 0.87 / 0.63 | 1.00 / 0.87 | 0.40 / 0.24 |
| 2026-11-28 | 11 companies | resolved by Haiku (`--auto-tickers`) | 1.00 / 0.84 | 1.00 / 0.87 | 0.80 / 0.52 |

Cells are Recall@8 / MRR.

Takeaways: on one filing every mode saturates. Without a company filter the keyword
side cannot tell companies apart (filings say "the Company", and `ts_rank_cd` has no
IDF), which drags hybrid below vector; resolving tickers from the question fixes it.

## Golden set v2: 35 cases, 11 companies (`--auto-tickers`)

| Date | Change | hybrid | vector | keyword | rerank |
|---|---|---|---|---|---|
| 2026-11-28 | baseline (nvda-china labels completed) | 0.89 / 0.66 | 0.91 / 0.71 | 0.77 / 0.43 | |
| 2026-11-28 | + `rerank-2.5` over 50 hybrid candidates | 0.89 / 0.66 | 0.91 / 0.71 | 0.77 / 0.43 | **1.00 / 0.90** |

Takeaways: the right passage was usually among the 50 candidates but ranked low;
the cross-encoder fixes the order (all 4 hybrid misses recovered, 29/35 at rank 1).
Every relevant chunk is in the top 5 with rerank, so k = 5 is worth testing against
the answer eval. Rerank is weaker on cross-company questions (cross-china-trade at 5):
query decomposition per company is the next retrieval change.

# Agent eval results

Run with `uv run alphalens eval-agent [--model M]`. Cases: `evals/datasets/agent.yaml`
(12 sql, 4 filings, 3 mixed, 4 scope). Agent effort medium. Judge `claude-sonnet-5-5`.
Per-case answers and judge notes are written to `evals/runs/` (not committed).

Judge v1: one flat list of unsupported claims; any claim fails the case.
Judge v2: sees the company list from the system prompt, thinks before answering, and
grades claims major (wrong number, fact not in evidence, contradiction) or minor
(wording, inferred label, interpretation). Only major claims fail a case.

| Date | Agent | Judge | Passed | numbers | faithful | Agent cost (23 cases) |
|---|---|---|---|---|---|---|
| 2026-11-28 | Haiku 5.5 | v1 | 14/23 | 15/15 | 15/23 | $0.035 |
| 2026-11-28 | Sonnet 5.5 | v1 | 19/23 | 15/15 | 19/23 | $0.448 |
| 2026-11-28 | Haiku 5.5 | v2 | 23/23 | 15/15 | 23/23 | $0.032 |

Takeaways:
- Numbers are always right: they come from SQL and the model copies them. Errors appear
  where the model summarises or explains in its own words.
- With judge v1, 3 of Haiku's 9 failures were judge errors (no company list; listing a
  claim and then calling it correct; penalising a labelled proxy for a missing metric).
  Sonnet's v1 failures were all outside-knowledge caveats; Haiku's included real
  mistakes (a wrong quarterly margin range, narrowing "products" to "gaming products").
- 23/23 with v2 means the set no longer separates models: it is too easy and the
  major/minor line is too lenient (a figure attributed to the wrong segment was graded
  minor). Single runs also vary: the wrong quarterly range from run 1 did not recur.
  Next: harder cases, wrong attribution counted as major, and repeated runs.
- Haiku costs about 1/14 of Sonnet per question ($0.0014 vs $0.019). It stays the agent
  model until a harder eval shows a gap worth paying for.
