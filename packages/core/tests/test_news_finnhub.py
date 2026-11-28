from datetime import UTC, date, datetime

import httpx
import pytest

from alphalens_core.news.finnhub import FinnhubClient, FinnhubError, parse_article, windows

ITEM = {
    "category": "company",
    "datetime": 1764331200,  # 2025-11-28 12:00 UTC
    "headline": " Apple raises dividend ",
    "id": 123,
    "related": "AAPL, msft",
    "source": "Reuters",
    "summary": "Apple said ...",
    "url": "https://example.com/a",
}


def test_parse_article() -> None:
    a = parse_article(ITEM)
    assert a is not None
    assert a.title == "Apple raises dividend"
    assert a.related == ["AAPL", "MSFT"]
    assert a.published_at == datetime(2025, 11, 28, 12, tzinfo=UTC)
    assert parse_article({**ITEM, "url": ""}) is None
    assert parse_article({**ITEM, "headline": "  "}) is None


def test_windows_cover_the_range_without_overlap() -> None:
    assert windows(date(2025, 1, 1), date(2025, 1, 16)) == [
        (date(2025, 1, 1), date(2025, 1, 7)),
        (date(2025, 1, 8), date(2025, 1, 14)),
        (date(2025, 1, 15), date(2025, 1, 16)),
    ]
    assert windows(date(2025, 1, 2), date(2025, 1, 1)) == []


def test_company_news_queries_each_window_with_the_key_in_a_header() -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        # The same article comes back in both windows: returned once.
        return httpx.Response(200, json=[ITEM, {**ITEM, "url": ""}])

    with FinnhubClient("k", min_interval_s=0, transport=httpx.MockTransport(handler)) as c:
        articles = c.company_news("aapl", date(2025, 1, 1), date(2025, 1, 10))

    assert len(articles) == 1
    assert [r.url.params["from"] for r in seen] == ["2025-01-01", "2025-01-08"]
    assert seen[0].url.params["symbol"] == "AAPL"
    assert seen[0].headers["X-Finnhub-Token"] == "k"
    assert "token" not in seen[0].url.params  # never in the URL (logs)


def test_errors_and_missing_key() -> None:
    with pytest.raises(FinnhubError, match="FINNHUB_API_KEY"):
        FinnhubClient("")
    transport = httpx.MockTransport(lambda req: httpx.Response(403))
    with (
        FinnhubClient("k", min_interval_s=0, transport=transport) as c,
        pytest.raises(FinnhubError, match="403"),
    ):
        c.company_news("AAPL", date(2025, 1, 1), date(2025, 1, 1))


def test_full_windows_are_split_until_they_fit() -> None:
    """A 4-day window that comes back full is fetched again as 2 + 2 days, then 1 + 1."""
    seen: list[tuple[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        lo, hi = req.url.params["from"], req.url.params["to"]
        seen.append((lo, hi))
        days = (date.fromisoformat(hi) - date.fromisoformat(lo)).days + 1
        n = 300 if days > 1 and lo < "2025-01-03" else 5  # busy first two days
        items = [{**ITEM, "url": f"https://example.com/{lo}/{hi}/{i}"} for i in range(n)]
        return httpx.Response(200, json=items)

    with FinnhubClient("k", min_interval_s=0, transport=httpx.MockTransport(handler)) as c:
        articles = c.company_news("AAPL", date(2025, 1, 1), date(2025, 1, 4))

    assert seen == [
        ("2025-01-01", "2025-01-04"),
        ("2025-01-01", "2025-01-02"),
        ("2025-01-01", "2025-01-01"),
        ("2025-01-02", "2025-01-02"),
        ("2025-01-03", "2025-01-04"),
    ]
    assert len(articles) == 15  # the three windows that fit, 5 articles each
