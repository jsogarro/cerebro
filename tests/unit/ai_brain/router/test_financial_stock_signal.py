"""Unit tests for the financial-stock mask-and-reclassify query signal."""

import pytest

from src.ai_brain.router.query_analyzer import QueryComplexityAnalyzer, QueryDomain


@pytest.mark.parametrize(
    ("query", "expected_domains"),
    [
        (
            "Compare stock prices of Apple and Microsoft",
            [QueryDomain.RESEARCH],
        ),
        (
            "What drives stock prices?",
            [QueryDomain.GENERAL],
        ),
        (
            "Research the stock market crash of 1929",
            [QueryDomain.RESEARCH],
        ),
        (
            "Compare preferred stock and common stock",
            [QueryDomain.RESEARCH],
        ),
        (
            "Explain how a stock exchange settles trades",
            [QueryDomain.GENERAL],
        ),
        (
            "Research historical stock splits and stock buybacks",
            [QueryDomain.RESEARCH],
        ),
        (
            "What is a stock ticker?",
            [QueryDomain.GENERAL],
        ),
        (
            "Compare penny stocks and blue-chip stocks",
            [QueryDomain.RESEARCH],
        ),
    ],
)
def test_domains_without_financial_stock_masks_financial_phrases(
    query: str, expected_domains: list[QueryDomain]
) -> None:
    analyzer = QueryComplexityAnalyzer()
    assert analyzer.domains_without_financial_stock(query) == expected_domains


@pytest.mark.parametrize(
    "query",
    [
        "Compare stock photos",
        "Find stock photos of offices",
        "Compare common stock photos of office desks",
        "Compare common stock photo of a desk",
        "Compare common stock images of office desks",
        "Compare common stock pictures of office desks",
        "Compare common stock footage of office desks",
        "Compare common stock videos of office desks",
        "Compare stocks and bond yields",
        "Compare stock dividends",
    ],
)
def test_domains_without_financial_stock_returns_none_without_phrase(
    query: str,
) -> None:
    analyzer = QueryComplexityAnalyzer()
    assert analyzer.domains_without_financial_stock(query) is None


@pytest.mark.parametrize(
    "query",
    [
        "Compare stock prices and bond yields",
        "Compare stock photos and stock prices",
    ],
)
def test_domains_without_financial_stock_keeps_finance_when_other_terms_remain(
    query: str,
) -> None:
    analyzer = QueryComplexityAnalyzer()
    domains = analyzer.domains_without_financial_stock(query)
    assert domains is not None
    assert QueryDomain.FINANCE in domains
