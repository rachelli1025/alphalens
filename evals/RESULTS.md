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
Judge v3: as v2, plus wrong attribution (company, segment, period, metric) counts as
major, and the judge also sees the v_financials description the agent was given
(fiscal year ends, units). Set v2 adds 11 `hard` cases (34 in total).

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

### Hard cases (set v2, `--tag hard --repeat 2`, judge v3)

| Date | Agent | Passed | numbers | faithful | citations | Agent cost (22 runs) |
|---|---|---|---|---|---|---|
| 2026-11-28 | Haiku 5.5 | 21/22 | 22/22 | 22/22 | 3/4 | $0.025 |
| 2026-11-28 | Sonnet 5.5 | 22/22 | 22/22 | 22/22 | 4/4 | $0.364 |

Takeaways:
- Multi-step SQL (Q4 = FY minus Q1-Q3, free cash flow, latest complete fiscal year,
  filtering by fiscal year end) is solved by both models in every run.
- Haiku's one failure: an answer that used filing passages without citing them (also
  seen once in the first smoke run). A single earlier run also had a major error: a
  correct Q4 figure followed by an extra comparison that used Q3 as last year's Q4. It
  did not recur in these runs, so it is occasional, not systematic.
- Sonnet costs about 15x more for no measurable gain on numbers or faithfulness here.
  Decision: keep Haiku as AGENT_MODEL; address missing citations in the system prompt
  and re-run this table to check it.

# Extraction eval results

Run with `uv run alphalens eval-extraction`. Golden set: `evals/datasets/extraction.yaml`,
104 clusters sampled from 30 days of news, stratified by the production extractor's
event type (up to 8 per type, 16 `other`). Labels were pre-filled by Sonnet 5.5 and
reviewed by Claude Opus 5.5, which changed 33 of them: **silver labels, not a person's**.
The extractor's own answers were never in the file. A person should spot-check a sample
before these numbers are quoted as final.

| Date | Extractor | event_type acc | macro-F1 | new info acc | sentiment sign | Cost |
|---|---|---|---|---|---|---|
| 2026-11-28 | Haiku 5.5, prompt v1 | 0.79 | **0.80** (target 0.75) | 0.77 | 0.79 (111 company labels) | $0.03 |

Takeaways:
- The §1.3 target is met, on small classes (4-9 cases each outside `other`): one case
  moves a class F1 by up to 0.2.
- `m_and_a` is over-predicted (precision 0.50): partnerships and supply deals have no
  type of their own. Adding `partnership` is the obvious next change to the type list.
- Commentary about earnings is labelled as the earnings event itself (`other` ->
  `earnings_beat` / `earnings_miss`), and some executive and macro news falls back to
  `other`. Both matter less for the signal, which keeps only `is_new_information`
  events, than for the agent's event filter.
- Stratifying by the extractor's predictions guarantees rare types are present but
  favours cases it already recognises; recall on types it never predicts is not tested.
