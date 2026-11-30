"""Command line entry point.

uv run alphalens ingest AAPL            # latest 10-K
uv run alphalens ingest AAPL --force    # rebuild sections and chunks
uv run alphalens ask "What are Apple's main supply chain risks?" --ticker AAPL
uv run alphalens ingest-financials AAPL MSFT    # XBRL facts -> financial_facts / v_financials
uv run alphalens ingest-news --days 7           # Finnhub news -> news_articles
uv run alphalens cluster-news --dry-run --show-pairs 5   # embed, then preview clusters
uv run alphalens extract-news --limit 20 --show # LLM events for the newest clusters
uv run alphalens extract-graph NVDA --limit 5 --show  # knowledge graph from 10-K text
uv run alphalens resolve-graph --dry-run        # duplicate entities the model would merge
uv run alphalens graph-stats                    # entities, relations, most connected
uv run alphalens ingest-prices                  # Tiingo daily bars for the universe + SPY
uv run alphalens eval-retrieval                 # Recall@8 / MRR for hybrid, vector, keyword
uv run alphalens eval-retrieval --check-labels  # verify golden-set phrases exist (no API calls)
uv run alphalens agent "Rank all companies by fiscal 2025 operating margin"
uv run alphalens eval-agent                     # agent eval with an LLM judge (costs ~$1)
uv run alphalens eval-extraction --build        # sample clusters, pre-fill labels to review
uv run alphalens eval-extraction                # score the extractor on reviewed labels
uv run alphalens costs --days 7                 # Claude spend by purpose (llm_calls)
"""

import argparse
import logging
import sys
from pathlib import Path

import anthropic

from alphalens_core import telemetry
from alphalens_core.answer import Answer, AnswerPart, answer_question
from alphalens_core.config import REPO_ROOT, get_settings
from alphalens_core.db.session import get_sync_sessionmaker
from alphalens_core.embeddings import VoyageEmbedder
from alphalens_core.ingest import ingest_latest_filing
from alphalens_core.query_understanding import list_companies, resolve_tickers
from alphalens_core.reranking import VoyageReranker
from alphalens_core.retrieval import RetrievedChunk, hybrid_search, rerank_search
from alphalens_core.sec import EdgarClient


def _ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    with (
        EdgarClient(settings.sec_user_agent) as edgar,
        VoyageEmbedder(settings.voyage_api_key, settings.embedding_model) as embedder,
        get_sync_sessionmaker()() as session,
    ):
        for ticker in args.tickers:
            result = ingest_latest_filing(
                session, edgar, embedder, ticker, form_type=args.form, force=args.force
            )
            if result.skipped:
                print(f"{result.ticker}: {result.accession_no} already ingested (skipped)")
            else:
                print(
                    f"{result.ticker}: {result.accession_no} -> "
                    f"{result.sections} sections, {result.chunks} chunks"
                )
        print(f"Voyage tokens used: {embedder.total_tokens}")
    return 0


def _ingest_financials(args: argparse.Namespace) -> int:
    from alphalens_core.ingest.financials import ingest_financials

    settings = get_settings()
    with EdgarClient(settings.sec_user_agent) as edgar, get_sync_sessionmaker()() as session:
        for ticker in args.tickers:
            r = ingest_financials(session, edgar, ticker)
            print(f"{r.ticker}: {r.facts} facts ({r.labelled} with fiscal year/period)")
    return 0


def _ingest_news(args: argparse.Namespace) -> int:
    import datetime as dt

    from alphalens_core.ingest.news import ingest_news
    from alphalens_core.news.finnhub import FinnhubClient
    from alphalens_core.pipelines import universe_tickers

    settings = get_settings()
    end = dt.datetime.now(dt.UTC).date()
    start = end - dt.timedelta(days=args.days - 1)
    with FinnhubClient(settings.finnhub_api_key) as finnhub, get_sync_sessionmaker()() as session:
        tickers = [t.upper() for t in args.tickers] or universe_tickers(session)
        total = 0
        for ticker in tickers:
            r = ingest_news(session, finnhub, ticker, start, end)
            total += r.inserted
            print(f"{r.ticker:<6} {r.fetched:>5} fetched  {r.inserted:>5} new")
    print(f"\n{total} new articles, {start} to {end}")
    return 0


def _cluster_news(args: argparse.Namespace) -> int:
    import random

    from sqlalchemy import select

    from alphalens_core.db.models import NewsArticle
    from alphalens_core.news.clustering import (
        SIMILARITY_THRESHOLD,
        cluster_articles,
        embed_articles,
    )

    settings = get_settings()
    with (
        VoyageEmbedder(settings.voyage_api_key, settings.embedding_model) as embedder,
        get_sync_sessionmaker()() as session,
    ):
        embedded = embed_articles(session, embedder)
        print(f"Embedded {embedded} articles ({embedder.total_tokens:,} Voyage tokens)")
        threshold = args.threshold or SIMILARITY_THRESHOLD
        r = cluster_articles(session, threshold=threshold, dry_run=args.dry_run)
        mode = " (dry run, nothing saved)" if args.dry_run else ""
        print(
            f"Clustered {r.articles} articles at threshold {threshold}{mode}: "
            f"{r.new_clusters} new clusters, {r.joined} joined a cluster"
        )

        if args.show_pairs:
            # Nearest earlier article per similarity band: read them to pick the threshold.
            pairs = [a for a in r.assignments if a.nearest_similarity is not None]
            ids = {a.article_id for a in pairs} | {a.nearest_id for a in pairs}
            rows = session.execute(
                select(NewsArticle.id, NewsArticle.title).where(NewsArticle.id.in_(ids))
            )
            titles = {row.id: row.title for row in rows}
            rng = random.Random(0)
            for lo, hi in [
                (0.80, 0.85),
                (0.85, 0.88),
                (0.88, 0.90),
                (0.90, 0.92),
                (0.92, 0.95),
                (0.95, 1.01),
            ]:
                band = [a for a in pairs if lo <= a.nearest_similarity < hi]  # type: ignore[operator]
                print(f"\n== similarity {lo:.2f}-{min(hi, 1):.2f}: {len(band)} articles")
                for a in rng.sample(band, min(args.show_pairs, len(band))):
                    print(f"  {a.nearest_similarity:.3f}  {titles[a.article_id][:90]}")
                    print(f"         {titles[a.nearest_id][:90]}")  # type: ignore[index]
    return 0


def _extract_news(args: argparse.Namespace) -> int:
    from alphalens_core.news.extraction import ClusterInput, Extraction, extract_pending

    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    model = args.model or settings.extraction_model

    def show(cluster: ClusterInput, ex: Extraction) -> None:
        if not args.show:
            return
        new = "new" if ex.is_new_information else "not new"
        print(
            f"\n[{ex.event_type} · {new} · {ex.magnitude} · conf {ex.confidence:.2f}] "
            f"{cluster.title[:100]}"
        )
        for c in ex.companies:
            print(f"    {c.ticker:<6} relevance {c.relevance:.2f}  sentiment {c.sentiment:+.2f}")
        print(f"    why: {ex.rationale[:160]}")

    with get_sync_sessionmaker()() as session:
        run = extract_pending(
            session,
            client,
            model,
            limit=args.limit,
            workers=args.workers,
            random_order=args.random,
            on_result=show,
        )
    print(
        f"\nExtracted {run.clusters} clusters -> {run.events} company events "
        f"({run.failed} failed, will retry) · {model} · ${run.cost_usd:.4f}"
    )
    return 0


def _extract_graph(args: argparse.Namespace) -> int:
    from alphalens_core.graph.extraction import ChunkInput, GraphExtractionResult, extract_graph

    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    model = args.model or settings.extraction_model

    def show(chunk: ChunkInput, result: GraphExtractionResult) -> None:
        if not args.show:
            return
        print(f"\n{chunk.header}  (chunk {chunk.chunk_id})")
        for r in result.relations:
            print(f"  {r.source.name} -{r.relation}-> {r.target.name}  [{r.confidence:.2f}]")
            print(f'      "{r.evidence[:150]}"')
        for d in result.dropped:
            print(f"  dropped: {d}")

    with get_sync_sessionmaker()() as session:
        run = extract_graph(
            session,
            client,
            model,
            tickers=args.tickers or None,
            limit=args.limit,
            redo=args.redo,
            workers=args.workers,
            on_result=show,
        )
    print(
        f"\nProcessed {run.chunks} chunks -> {run.edges} edges, {run.dropped} relations "
        f"dropped, {run.pruned} unused entities removed ({run.failed} failed, will retry)"
        f" · {model} · ${run.cost_usd:.4f}"
    )
    return 0


def _resolve_graph(args: argparse.Namespace) -> int:
    from alphalens_core.graph.resolution import resolve_entities

    settings = get_settings()
    client = (
        None if args.no_model else anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    )
    model = args.model or settings.graph_resolution_model
    with get_sync_sessionmaker()() as session:
        run = resolve_entities(session, client, model, dry_run=args.dry_run)
    for kind, kept, merged in run.merged or []:
        print(f"  ({kind}) {merged!r} -> {kept!r}")
    verb = "would merge" if args.dry_run else "merged"
    print(
        f"\n{verb} {run.alias_merges} by alias, {run.model_merges} of {run.candidates} "
        f"candidate pairs by {model if client else 'no model'}"
    )
    return 0


def _graph_stats(args: argparse.Namespace) -> int:
    from sqlalchemy import text

    with get_sync_sessionmaker()() as session:
        q = lambda sql: session.execute(text(sql)).all()  # noqa: E731
        print("Entities by type")
        for r in q("SELECT type, count(*) n FROM graph_entities GROUP BY 1 ORDER BY 2 DESC"):
            print(f"  {r.type:<12} {r.n:>6}")
        print("\nEdges by relation")
        for r in q("SELECT relation, count(*) n FROM graph_edges GROUP BY 1 ORDER BY 2 DESC"):
            print(f"  {r.relation:<14} {r.n:>6}")
        print(f"\nMost connected (distinct neighbours, top {args.top})")
        rows = q(
            "SELECT e.name, e.type, count(DISTINCT n.other) AS degree FROM graph_entities e"
            " JOIN (SELECT source_id AS id, target_id AS other FROM graph_edges"
            "       UNION ALL SELECT target_id, source_id FROM graph_edges) n ON n.id = e.id"
            f" GROUP BY e.id ORDER BY degree DESC LIMIT {int(args.top)}"
        )
        for r in rows:
            print(f"  {r.degree:>4}  {r.name} ({r.type})")
    return 0


def _ingest_prices(args: argparse.Namespace) -> int:
    import datetime as dt

    from alphalens_core.ingest.prices import BENCHMARK, ingest_prices
    from alphalens_core.pipelines import universe_tickers
    from alphalens_core.prices.tiingo import TiingoClient

    settings = get_settings()
    start = dt.date.fromisoformat(args.start)
    end = dt.datetime.now(dt.UTC).date()
    with TiingoClient(settings.tiingo_api_key) as tiingo, get_sync_sessionmaker()() as session:
        symbols = [t.upper() for t in args.symbols] or [*universe_tickers(session), BENCHMARK]
        for symbol in symbols:
            r = ingest_prices(session, tiingo, symbol, start, end)
            print(f"{r.symbol:<6} {r.bars:>5} days  {r.first} .. {r.last}")
    return 0


def _costs(args: argparse.Namespace) -> int:
    """Claude spend from llm_calls, by purpose and model."""
    from sqlalchemy import text

    with get_sync_sessionmaker()() as session:
        rows = session.execute(
            text(
                "SELECT purpose, model, count(*) AS calls, sum(input_tokens) AS input,"
                " sum(output_tokens) AS output, sum(cache_read_tokens) AS cache_read,"
                " coalesce(sum(cost_usd), 0) AS cost,"
                " count(*) FILTER (WHERE NOT ok) AS failed"
                " FROM llm_calls WHERE created_at > now() - make_interval(days => :days)"
                " GROUP BY purpose, model ORDER BY cost DESC"
            ),
            {"days": args.days},
        ).all()
    print(f"Claude calls in the last {args.days} days (list prices)\n")
    head = ("purpose", "model", "calls", "in", "out", "failed", "cost")
    print("{:<20} {:<20} {:>7} {:>10} {:>9} {:>7} {:>9}".format(*head))
    for r in rows:
        print(
            f"{r.purpose:<20} {r.model:<20} {r.calls:>7} {r.input:>10,} {r.output:>9,} "
            f"{r.failed:>7} ${float(r.cost):>8.4f}"
        )
    print(f"\nTotal ${sum(float(r.cost) for r in rows):.4f}")
    return 0


def _agent(args: argparse.Namespace) -> int:
    from alphalens_core.agent.loop import Done, ToolEnd, ToolStart, stream_agent
    from alphalens_core.agent.tools import ToolContext

    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    with (
        VoyageEmbedder(settings.voyage_api_key, settings.embedding_model) as embedder,
        VoyageReranker(settings.voyage_api_key, settings.rerank_model) as reranker,
        get_sync_sessionmaker()() as session,
    ):
        ctx = ToolContext(session=session, embedder=embedder, reranker=reranker)
        events = stream_agent(
            client,
            args.model or settings.agent_model,
            args.question,
            ctx,
            list_companies(session),
            effort=args.effort or settings.agent_effort,
        )
        n = 0
        for event in events:  # tool status prints as it happens
            if isinstance(event, ToolStart):
                n += 1
                print(f"  {n}. {event.name} ...", flush=True)
            elif isinstance(event, ToolEnd):
                flag = " (error)" if event.call.is_error else ""
                print(f"     -> {event.call.summary}{flag}")
                if event.call.sql:
                    print(f"     SQL: {event.call.sql}")
            elif isinstance(event, Done):
                result = event.result

    print()
    _print_parts(result.parts)
    cost = f"${result.cost_usd:.4f}" if result.cost_usd is not None else "cost unknown"
    print(
        f"\n({result.model}, {len(result.tool_calls)} tool calls, "
        f"{result.input_tokens} in + {result.cache_read_tokens} cache read + "
        f"{result.cache_write_tokens} cache write / {result.output_tokens} out tokens, {cost})"
    )
    return 0


def _print_parts(parts: list[AnswerPart]) -> None:
    """Answer text with [n] markers, then the numbered sources they point to."""
    sources: dict[int, int] = {}  # chunk_id -> source number
    out = []
    for part in parts:
        out.append(part.text)
        marks = []
        for c in part.citations:
            n = sources.setdefault(c.chunk.chunk_id, len(sources) + 1)
            if f"[{n}]" not in marks:
                marks.append(f"[{n}]")
        out.append("".join(marks))
    print("".join(out).strip())

    if sources:
        print("\nSources:")
        by_id = {c.chunk.chunk_id: c.chunk for p in parts for c in p.citations}
        for chunk_id, n in sources.items():
            chunk = by_id[chunk_id]
            print(f"  [{n}] {chunk.context_header}  {chunk.url}")


def _print_answer(answer: Answer) -> None:
    _print_parts(answer.parts)
    cost = f"${answer.cost_usd:.4f}" if answer.cost_usd is not None else "cost unknown"
    print(
        f"\n({answer.model}, {answer.input_tokens} in / {answer.output_tokens} out tokens, {cost})"
    )


def _ask(args: argparse.Namespace) -> int:
    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    with (
        VoyageEmbedder(settings.voyage_api_key, settings.embedding_model) as embedder,
        get_sync_sessionmaker()() as session,
    ):
        tickers = args.ticker
        if not tickers:
            resolution = resolve_tickers(
                client, settings.query_model, args.question, list_companies(session)
            )
            tickers = resolution.tickers
            print(f"Companies detected: {', '.join(tickers) or 'none (searching all)'}\n")
        if settings.rerank_enabled:
            with VoyageReranker(settings.voyage_api_key, settings.rerank_model) as reranker:
                chunks = rerank_search(
                    session, embedder, reranker, args.question, tickers=tickers or None, k=args.k
                )
        else:
            chunks = hybrid_search(
                session, embedder, args.question, tickers=tickers or None, k=args.k
            )

    if args.show_chunks:
        for i, c in enumerate(chunks, 1):
            print(
                f"{i}. rerank={c.rerank_score} rrf={c.score:.4f} "
                f"vec_rank={c.vec_rank} kw_rank={c.kw_rank} "
                f"{c.context_header}\n   {c.content[:150]!r}"
            )
        print()

    model = args.model or settings.answer_model
    effort = args.effort or settings.answer_effort
    _print_answer(answer_question(client, model, args.question, chunks, effort=effort))
    return 0


DEFAULT_DATASET = REPO_ROOT / "evals" / "datasets" / "retrieval.yaml"


def _check_labels(cases: list, session) -> int:  # type: ignore[type-arg, no-untyped-def]
    """Count chunks matching each label; 0 means a typo or a phrase not in the filing."""
    from sqlalchemy import text

    from alphalens_core.evals.retrieval import normalize

    rows = session.execute(
        text(
            "SELECT s.item_code, c.content FROM chunks c "
            "JOIN filing_sections s ON s.id = c.section_id"
        )
    ).all()
    bad = 0
    for case in cases:
        for label in case.relevant:
            n = sum(
                item.upper() == label.item.upper()
                and normalize(label.contains) in normalize(content)
                for item, content in rows
            )
            flag = "OK " if n else "MISSING"
            bad += n == 0
            print(f"{flag} {case.id:28} item {label.item:3} {n:2} chunk(s)  {label.contains!r}")
    print(f"\n{bad} label(s) match no chunk." if bad else "\nAll labels match at least one chunk.")
    return 1 if bad else 0


DEFAULT_EXTRACTION_DATASET = REPO_ROOT / "evals" / "datasets" / "extraction.yaml"


def _eval_extraction(args: argparse.Namespace) -> int:
    from concurrent.futures import ThreadPoolExecutor

    from sqlalchemy import select

    from alphalens_core.db.models import Company
    from alphalens_core.evals.extraction import (
        case_to_yaml,
        evaluate,
        load_cases,
        per_class,
        sample_cluster_ids,
        write_dataset,
    )
    from alphalens_core.news.extraction import extract_cluster, pending_clusters

    settings = get_settings()
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    path = Path(args.dataset)
    with get_sync_sessionmaker()() as session:
        companies = dict(session.execute(select(Company.ticker, Company.name)).tuples().all())

        if args.build:
            if path.exists() and any(c.reviewed for c in load_cases(path)) and not args.force:
                print(f"{path} has reviewed cases; pass --force to overwrite them")
                return 1
            ids = sample_cluster_ids(session, per_type=args.per_type)
            inputs = pending_clusters(session, cluster_ids=ids, include_extracted=True)
            inputs.sort(key=lambda c: c.cluster_id)
            with ThreadPoolExecutor(max_workers=8) as pool:
                suggestions = list(
                    pool.map(
                        lambda c: extract_cluster(client, args.label_model, c, companies), inputs
                    )
                )
            cost = sum(s.cost_usd or 0 for s in suggestions)
            write_dataset(
                path,
                [
                    case_to_yaml(c, s, args.label_model)
                    for c, s in zip(inputs, suggestions, strict=True)
                ],
                args.label_model,
            )
            print(
                f"Wrote {len(inputs)} cases to {path} (labels by {args.label_model}, ${cost:.3f})"
            )
            print("Review each label, set reviewed: true, then run `alphalens eval-extraction`.")
            return 0

        cases = load_cases(path)
        model = args.model or settings.extraction_model
        n_reviewed = sum(c.reviewed for c in cases)
        print(f"{n_reviewed}/{len(cases)} cases reviewed · extractor {model}\n")
        if not n_reviewed:
            return 1
        report = evaluate(
            session, cases, lambda c: extract_cluster(client, model, c, companies), model
        )

    print(
        f"event_type   accuracy {report.event_type_accuracy:.2f}   "
        f"macro-F1 {report.macro_f1:.2f}  (target >= 0.75)"
    )
    print(f"new info     accuracy {report.new_info_accuracy:.2f}")
    print(
        f"sentiment    sign agreement {report.sentiment_sign_agreement:.2f} "
        f"over {len(report.sentiment_pairs)} labelled companies "
        f"({report.missed_companies} left out)"
    )
    print("\nPer event type (precision / recall / F1, support):")
    for cls, sc in per_class(report.event_type_pairs).items():
        print(f"  {cls:<16} {sc.precision:.2f} / {sc.recall:.2f} / {sc.f1:.2f}   n={sc.support}")
    if report.confusions():
        print("\nMost common mistakes (label -> predicted):")
        for (lab, pred), n in report.confusions():
            print(f"  {lab} -> {pred}: {n}")
    for f in report.failures:
        print(f"  failed: {f}")
    print(f"\n{report.cases} cases · ${report.cost_usd:.4f}")
    telemetry.record_eval_run(
        "extraction",
        path.name,
        {
            "cases": report.cases,
            "event_type_accuracy": round(report.event_type_accuracy, 4),
            "macro_f1": round(report.macro_f1, 4),
            "new_info_accuracy": round(report.new_info_accuracy, 4),
            "sentiment_sign_agreement": round(report.sentiment_sign_agreement, 4),
        },
        model=model,
        cost=report.cost_usd,
    )
    return 0


DEFAULT_AGENT_DATASET = REPO_ROOT / "evals" / "datasets" / "agent.yaml"


def _eval_agent(args: argparse.Namespace) -> int:
    import datetime as dt
    import json

    from alphalens_core.agent.loop import AgentResult, run_agent
    from alphalens_core.agent.sql_guard import run_query
    from alphalens_core.agent.tools import ToolContext
    from alphalens_core.evals.agent import (
        CHECKS,
        CaseReport,
        Verdict,
        evaluate,
        judge_answer,
        load_cases,
        report_to_json,
    )

    cases = load_cases(Path(args.dataset))
    if args.case:
        cases = [c for c in cases if c.id in args.case]
    if args.tag:
        cases = [c for c in cases if set(args.tag) & set(c.tags)]
    settings = get_settings()
    model = args.model or settings.agent_model
    judge_model = None if args.no_judge else args.judge_model
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
    runs = f" × {args.repeat} runs" if args.repeat > 1 else ""
    print(f"{len(cases)} cases{runs} · agent {model} · judge {judge_model or 'off'}\n")

    with (
        VoyageEmbedder(settings.voyage_api_key, settings.embedding_model) as embedder,
        VoyageReranker(settings.voyage_api_key, settings.rerank_model) as reranker,
        get_sync_sessionmaker()() as session,
    ):
        companies = list_companies(session)

        def run(question: str) -> AgentResult:
            ctx = ToolContext(session=session, embedder=embedder, reranker=reranker)
            return run_agent(client, model, question, ctx, companies, effort=args.effort)

        def expected_value(sql: str) -> float | None:
            rows = run_query(session, sql).rows
            return rows[0][0] if rows and rows[0] and rows[0][0] is not None else None

        def judge(question: str, result: AgentResult) -> Verdict:
            assert judge_model is not None
            return judge_answer(client, judge_model, question, result, companies)

        def show(r: CaseReport) -> None:
            mark = "PASS" if r.passed else "FAIL"
            cost = f"${r.result.cost_usd:.4f}" if r.result and r.result.cost_usd else ""
            calls = f"{len(r.result.tool_calls)} calls" if r.result else ""
            run = f"#{r.run}" if args.repeat > 1 else ""
            print(f"{mark}  {r.case.id:<34} {run:>3} {calls:>8} {cost:>9}")
            for note in [r.error] if r.error else r.notes:
                print(f"        - {note}")

        report = evaluate(
            cases,
            run,
            expected_value,
            judge if judge_model else None,
            model=model,
            judge_model=judge_model,
            on_case=show,
            repeats=args.repeat,
        )

    print(f"\nPassed {report.pass_count}/{len(report.cases)} case runs")
    if args.repeat > 1:
        flaky = report.flaky()
        print(f"Flaky (passed in some runs, failed in others): {', '.join(flaky) or 'none'}")
    for check in CHECKS:
        ok, n = report.rate(check)
        if n:
            print(f"  {check:<10} {ok}/{n}")
    print(f"Cost: agent ${report.agent_cost:.4f} + judge ${report.judge_cost:.4f}")

    out = (
        Path(args.out)
        if args.out
        else (
            REPO_ROOT / "evals" / "runs" / f"agent-{model}-{dt.datetime.now():%Y%m%d-%H%M%S}.json"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report_to_json(report), indent=2))
    print(f"Answers and notes: {out}")
    telemetry.record_eval_run(
        "agent",
        Path(args.dataset).name,
        {
            "cases": len({c.case.id for c in report.cases}),
            "repeats": report.repeats,
            "passed": report.pass_count,
            "runs": len(report.cases),
            "judge_model": judge_model,
            "tags": args.tag,
            **{check: list(report.rate(check)) for check in CHECKS},
        },
        model=model,
        cost=report.agent_cost + report.judge_cost,
    )
    return 0


def _eval_retrieval(args: argparse.Namespace) -> int:
    from alphalens_core.evals.retrieval import EvalMode, evaluate, load_cases

    cases = load_cases(Path(args.dataset))
    settings = get_settings()
    resolved: dict[str, list[str]] = {}  # question -> tickers from query understanding
    with get_sync_sessionmaker()() as session:
        if args.check_labels:
            return _check_labels(cases, session)

        if args.auto_tickers:
            client = anthropic.Anthropic(api_key=settings.anthropic_api_key or None)
            companies = list_companies(session)
            for case in cases:
                resolved[case.question] = resolve_tickers(
                    client, settings.query_model, case.question, companies
                ).tickers

        with (
            VoyageEmbedder(settings.voyage_api_key, settings.embedding_model) as embedder,
            VoyageReranker(settings.voyage_api_key, settings.rerank_model) as reranker,
        ):

            def search(
                question: str, tickers: list[str] | None, k: int, mode: EvalMode
            ) -> list[RetrievedChunk]:
                if args.ignore_tickers:
                    tickers = None  # search every company, as if the user named none
                elif args.auto_tickers:
                    tickers = resolved[question] or None  # what production would search
                if mode == "rerank":
                    return rerank_search(
                        session, embedder, reranker, question, tickers=tickers, k=k
                    )
                return hybrid_search(session, embedder, question, tickers=tickers, k=k, mode=mode)

            reports = [evaluate(cases, search, mode=m, k=args.k) for m in args.modes]

    scope = (
        "all companies"
        if args.ignore_tickers
        else "tickers resolved from the question"
        if args.auto_tickers
        else "case tickers"
    )
    print(f"{len(cases)} cases, k={args.k}, search scope: {scope}\n")
    if args.auto_tickers:
        right = sum(sorted(resolved[c.question]) == sorted(c.tickers or []) for c in cases)
        print(f"Ticker resolution: {right}/{len(cases)} match the labelled tickers")
        for c in cases:
            if sorted(resolved[c.question]) != sorted(c.tickers or []):
                print(f"  {c.id}: resolved {resolved[c.question]}, labelled {c.tickers}")
        print()
    print(f"{'mode':10} {'Recall@' + str(args.k):>10} {'MRR':>7}")
    for r in reports:
        print(f"{r.mode:10} {r.recall_at_k:>10.2f} {r.mrr:>7.2f}")

    print(f"\nRank of first relevant chunk (- = not in top {args.k}):")
    print(f"{'case':28} {'tags':12} " + " ".join(f"{r.mode:>8}" for r in reports))
    for i, case in enumerate(cases):
        ranks = [r.results[i].first_relevant_rank for r in reports]
        cells = " ".join(f"{(str(x) if x else '-'):>8}" for x in ranks)
        print(f"{case.id:28} {','.join(case.tags):12} {cells}")
    telemetry.record_eval_run(
        "retrieval",
        Path(args.dataset).name,
        {
            "k": args.k,
            "scope": scope,
            "cases": len(cases),
            **{f"{r.mode}_recall": round(r.recall_at_k, 4) for r in reports},
            **{f"{r.mode}_mrr": round(r.mrr, 4) for r in reports},
        },
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alphalens")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="ingest the latest filing for one or more tickers")
    ingest.add_argument("tickers", nargs="+")
    ingest.add_argument("--form", default="10-K")
    ingest.add_argument("--force", action="store_true", help="rebuild even if already embedded")
    ingest.set_defaults(func=_ingest)

    ag = sub.add_parser("agent", help="research agent: searches filings and queries financials")
    ag.add_argument("question")
    ag.add_argument("--model", help="override AGENT_MODEL")
    ag.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    ag.set_defaults(func=_agent)

    news = sub.add_parser("ingest-news", help="fetch company news from Finnhub")
    news.add_argument("tickers", nargs="*", help="default: every company in the universe")
    news.add_argument("--days", type=int, default=7, help="how many days back (default 7)")
    news.set_defaults(func=_ingest_news)

    cn = sub.add_parser("cluster-news", help="embed new articles and group same-story ones")
    cn.add_argument("--threshold", type=float, help="cosine similarity to join (default 0.85)")
    cn.add_argument("--dry-run", action="store_true", help="compute clusters but save nothing")
    cn.add_argument(
        "--show-pairs",
        type=int,
        default=0,
        metavar="N",
        help="print N sample nearest pairs per similarity band",
    )
    cn.set_defaults(func=_cluster_news)

    ex = sub.add_parser("extract-news", help="LLM extraction of events from news clusters")
    ex.add_argument("--limit", type=int, help="only the N newest pending clusters")
    ex.add_argument("--workers", type=int, default=8, help="parallel model calls")
    ex.add_argument("--model", help="default EXTRACTION_MODEL")
    ex.add_argument("--show", action="store_true", help="print each extraction")
    ex.add_argument("--random", action="store_true", help="random pending clusters (spot check)")
    ex.set_defaults(func=_extract_news)

    gx = sub.add_parser("extract-graph", help="knowledge graph from 10-K Items 1, 1A, 7")
    gx.add_argument("tickers", nargs="*", help="default: every company")
    gx.add_argument("--limit", type=int, help="only the first N pending chunks")
    gx.add_argument("--workers", type=int, default=8, help="parallel model calls")
    gx.add_argument("--model", help="default EXTRACTION_MODEL")
    gx.add_argument("--redo", action="store_true", help="re-extract processed chunks too")
    gx.add_argument("--show", action="store_true", help="print each chunk's relations")
    gx.set_defaults(func=_extract_graph)

    rg = sub.add_parser("resolve-graph", help="merge duplicate graph entities")
    rg.add_argument("--dry-run", action="store_true", help="show merges, write nothing")
    rg.add_argument("--no-model", action="store_true", help="alias matches only, no API calls")
    rg.add_argument("--model", help="default GRAPH_RESOLUTION_MODEL")
    rg.set_defaults(func=_resolve_graph)

    gs = sub.add_parser("graph-stats", help="knowledge graph counts and top entities")
    gs.add_argument("--top", type=int, default=20)
    gs.set_defaults(func=_graph_stats)

    pr = sub.add_parser("ingest-prices", help="daily prices from Tiingo (universe + SPY)")
    pr.add_argument("symbols", nargs="*", help="default: every company in the universe and SPY")
    pr.add_argument("--start", default="2023-01-01", help="first date (default 2023-01-01)")
    pr.set_defaults(func=_ingest_prices)

    co = sub.add_parser("costs", help="Claude spend by purpose and model (llm_calls)")
    co.add_argument("--days", type=int, default=7)
    co.set_defaults(func=_costs)

    fin = sub.add_parser("ingest-financials", help="load XBRL financial facts for tickers")
    fin.add_argument("tickers", nargs="+")
    fin.set_defaults(func=_ingest_financials)

    ask = sub.add_parser("ask", help="answer a question from ingested filings, with citations")
    ask.add_argument("question")
    ask.add_argument("--ticker", action="append", help="restrict to a company (repeatable)")
    ask.add_argument("-k", type=int, default=8, help="number of passages given to Claude")
    ask.add_argument("--show-chunks", action="store_true", help="print the retrieved passages")
    ask.add_argument("--model", help="override ANSWER_MODEL, e.g. claude-opus-5-5")
    ask.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    ask.set_defaults(func=_ask)

    ev = sub.add_parser("eval-retrieval", help="Recall@k and MRR on the retrieval golden set")
    ev.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ev.add_argument("-k", type=int, default=8)
    ev.add_argument(
        "--modes",
        nargs="+",
        choices=["hybrid", "vector", "keyword", "rerank"],
        default=["hybrid", "vector", "keyword", "rerank"],
    )
    ev.add_argument(
        "--check-labels", action="store_true", help="verify label phrases; no API calls"
    )
    ev.add_argument(
        "--auto-tickers",
        action="store_true",
        help="resolve tickers from each question with the query model, as production does",
    )
    ev.add_argument(
        "--ignore-tickers",
        action="store_true",
        help="search all companies instead of each case's tickers (no query understanding)",
    )
    ev.set_defaults(func=_eval_retrieval)

    ee = sub.add_parser("eval-extraction", help="news extraction eval against reviewed labels")
    ee.add_argument("--dataset", default=str(DEFAULT_EXTRACTION_DATASET))
    ee.add_argument("--model", help="extractor to evaluate (default EXTRACTION_MODEL)")
    ee.add_argument("--build", action="store_true", help="sample clusters and pre-fill labels")
    ee.add_argument("--label-model", default="claude-sonnet-5-5", help="pre-labelling model")
    ee.add_argument("--per-type", type=int, default=8, help="clusters per event type (--build)")
    ee.add_argument("--force", action="store_true", help="overwrite reviewed labels (--build)")
    ee.set_defaults(func=_eval_extraction)

    ea = sub.add_parser("eval-agent", help="agent eval: tools, numbers, citations, LLM judge")
    ea.add_argument("--dataset", default=str(DEFAULT_AGENT_DATASET))
    ea.add_argument("--model", help="agent model (default AGENT_MODEL)")
    ea.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ea.add_argument("--judge-model", default="claude-sonnet-5-5")
    ea.add_argument("--no-judge", action="store_true", help="deterministic checks only")
    ea.add_argument("--repeat", type=int, default=1, help="run every case N times")
    ea.add_argument("--tag", action="append", help="run only cases with this tag (repeatable)")
    ea.add_argument("--case", action="append", help="run only this case id (repeatable)")
    ea.add_argument("--out", help="where to write the JSON report (default evals/runs/)")
    ea.set_defaults(func=_eval_agent)

    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        result: int = args.func(args)
    finally:
        telemetry.flush()
    return result


if __name__ == "__main__":
    sys.exit(main())
