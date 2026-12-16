"""Measure market-adjusted price returns after initial Schedule 13D filings."""

from __future__ import annotations

import json
import math
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from itertools import pairwise
from pathlib import Path
from statistics import mean, median, stdev

import httpx

from . import config
from .edgar import EdgarClient, safe_name

SESSIONS = 20
MAX_DAILY_MOVE = 0.50
LISTED_EXCHANGES = {"Nasdaq", "NYSE", "CBOE", "TXSE"}


@dataclass(frozen=True)
class IndexFiling:
    accession: str
    filed: date
    index_ciks: tuple[int, ...]


class PriceOutlier(ValueError):
    """A complete event window contains an extreme issuer price move."""


def initial_filings(index: str) -> list[IndexFiling]:
    """Collect initial filings by accession, preserving the SEC's alternate CIK paths."""
    header = "CIK|Company Name|Form Type|Date Filed|Filename"
    _, separator, body = index.partition(header)
    if not separator:
        raise ValueError("Missing EDGAR master index header")
    dates: dict[str, date] = {}
    ciks: dict[str, set[int]] = defaultdict(set)
    for line in body.splitlines():
        fields = line.rsplit("|", 3)
        if len(fields) != 4 or fields[1] not in {"SC 13D", "SCHEDULE 13D"}:
            continue
        company, _, filed, filename = fields
        accession = Path(filename).stem
        filing_date = date.fromisoformat(filed)
        if dates.setdefault(accession, filing_date) != filing_date:
            raise ValueError(f"Conflicting filing dates for {accession}")
        ciks[accession].add(int(company.split("|", 1)[0]))
    return [
        IndexFiling(accession, dates[accession], tuple(sorted(ciks[accession])))
        for accession in sorted(dates, key=lambda accession: (dates[accession], accession))
    ]


def subject_cik(header: str) -> int | None:
    """Read the subject company CIK, or return None for a multi-subject filing."""
    blocks = header.split("<SUBJECT-COMPANY>")[1:]
    if len(blocks) > 1:
        return None
    if not blocks:
        raise ValueError("Missing subject company in EDGAR submission header")
    subject, end, _ = blocks[0].partition("</SUBJECT-COMPANY>")
    _, cik_marker, cik = subject.partition("<CIK>")
    if not end or not cik_marker:
        raise ValueError("Missing subject CIK in EDGAR submission header")
    return int(cik.splitlines()[0].strip())


def issuer_cik(
    client: EdgarClient, filing: IndexFiling, listed: dict[int, set[str]],
) -> int | None:
    # EDGAR can index the accession under both the issuer and its reporter.
    # Prefer the listed CIK path, then use an alternate indexed path if unavailable.
    ordered = sorted(filing.index_ciks, key=lambda cik: cik not in listed)
    for cik in ordered:
        try:
            header = client.submission_header(cik, filing.accession)
        except httpx.HTTPStatusError as exc:
            if cik == ordered[-1] or exc.response.status_code not in {404, 502, 503, 504}:
                raise
            continue
        return subject_cik(header)
    raise ValueError(f"No EDGAR index path for {filing.accession}")


def listed_tickers(mapping: dict) -> dict[int, set[str]]:
    tickers: dict[int, set[str]] = defaultdict(set)
    fields = mapping["fields"]
    cik_col, ticker_col, exchange_col = (fields.index(key) for key in ("cik", "ticker", "exchange"))
    for row in mapping["data"]:
        if row[exchange_col] in LISTED_EXCHANGES:
            tickers[int(row[cik_col])].add(row[ticker_col])
    return dict(tickers)


def parse_closes(payload: dict, symbol: str) -> dict[date, float]:
    status = payload["status"]
    if status["rCode"] == 400 and any(
        message["code"] == 1001 for message in (status["bCodeMessage"] or [])
    ):
        return {}
    if status["rCode"] != 200:
        raise ValueError(f"Nasdaq Historical Quotes returned status {status['rCode']} for {symbol}")
    data = payload["data"]
    if data["symbol"].replace("/", ".") != symbol:
        raise ValueError(f"Nasdaq Historical Quotes returned the wrong symbol for {symbol}")
    table = data["tradesTable"]
    rows = (table or {}).get("rows") or []
    if len(rows) != int(data["totalRecords"]):
        raise ValueError(f"Nasdaq Historical Quotes returned incomplete results for {symbol}")
    closes = {}
    for row in rows:
        day = datetime.strptime(row["date"], "%m/%d/%Y").date()
        if row["close"] in {"", "N/A", "--", None}:
            continue
        price = float(row["close"].removeprefix("$").replace(",", ""))
        if day in closes or not math.isfinite(price) or price <= 0:
            raise ValueError(f"Invalid or duplicate close for {symbol} on {day}")
        closes[day] = price
    return closes


def retry_after(value: str) -> float:
    if value.isascii() and value.isdecimal():
        return float(value)
    if value:
        try:
            when = parsedate_to_datetime(value)
            return (when - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            pass
    return 0.0


class NasdaqQuotes:
    def __init__(self, client: httpx.Client, cache: Path):
        self.client = client
        self.cache = cache
        self._next_request = 0.0

    def _get(self, symbol: str, params: dict) -> httpx.Response:
        wait = self._next_request - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        response = self.client.get(f"https://api.nasdaq.com/api/quote/{symbol}/historical", params=params)
        self._next_request = time.monotonic() + 1.0
        return response

    def closes(self, ticker: str, asset: str, start: date, end: date) -> dict[date, float]:
        symbol = ticker.replace("-", ".")
        path = self.cache / f"nasdaq_{safe_name(symbol)}_{asset}_{start}_{end}.json"
        if path.exists():
            return parse_closes(json.loads(path.read_bytes()), symbol)

        params = {
            "assetclass": asset, "fromdate": start.isoformat(), "todate": end.isoformat(),
            "limit": 200,
        }
        response = self._get(symbol, params)
        if response.status_code == 429 or 500 <= response.status_code < 600:
            delay = retry_after(response.headers.get("Retry-After", ""))
            if delay > 60:
                raise ValueError(f"Nasdaq Historical Quotes asked to retry in {delay:.0f}s for {symbol}")
            self._next_request = max(self._next_request, time.monotonic() + delay)
            response = self._get(symbol, params)
        if response.status_code in {401, 403, 429}:
            raise ValueError(
                f"Nasdaq Historical Quotes blocked or rate-limited {symbol} (HTTP {response.status_code})"
            )
        if not response.is_success:
            raise ValueError(f"Nasdaq Historical Quotes failed for {symbol} (HTTP {response.status_code})")
        try:
            payload = response.json()
        except ValueError as exc:
            raise ValueError(f"Nasdaq Historical Quotes returned a non-JSON response for {symbol}") from exc
        closes = parse_closes(payload, symbol)
        if closes:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        return closes


def cumulative_returns(
    filed: date, stock: dict[date, float], market: dict[date, float],
) -> list[float] | None:
    """Sum daily stock-minus-SPY returns from the first session after the filing date."""
    days = sorted(market)
    start = bisect_right(days, filed)
    window = days[start - 1:start + SESSIONS] if start else []
    if len(window) != SESSIONS + 1 or any(day not in stock for day in window):
        return None

    cumulative = [0.0]
    for previous, day in pairwise(window):
        stock_return = stock[day] / stock[previous] - 1
        if abs(stock_return) > MAX_DAILY_MOVE:
            raise PriceOutlier(f"{day}: {stock_return:+.2%} issuer return")
        market_return = market[day] / market[previous] - 1
        cumulative.append(cumulative[-1] + stock_return - market_return)
    return cumulative


def write_chart(path: Path, year: int, quarter: int, curves: list[list[float]]) -> None:
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter

    fig = Figure(figsize=(8, 4.2), layout="constrained")
    ax = fig.subplots()
    averages = [100 * mean(values) for values in zip(*curves, strict=True)]
    ax.plot(range(SESSIONS + 1), averages, color="#195e89", linewidth=2.5)
    ax.scatter([SESSIONS], [averages[-1]], color="#195e89", zorder=3)
    ax.axhline(0, color="#6e7781", linewidth=1)
    ax.grid(axis="y", alpha=0.25)
    ax.set(
        title=f"After an initial Schedule 13D • Q{quarter} {year} • {len(curves)} events",
        xlabel="Trading sessions after filing",
        ylabel="Mean cumulative abnormal price return",
        xticks=[0, 5, 10, 15, 20],
    )
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g%%"))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def run_study(year: int, quarter: int, output: Path) -> None:
    first = date(year, 1 + (quarter - 1) * 3, 1)
    last = date(year + 1, 1, 1) if quarter == 4 else date(year, first.month + 3, 1)
    if date.today() < last + timedelta(days=32):
        raise ValueError("Choose a completed quarter with at least 20 later trading sessions")
    price_start, price_end = first - timedelta(days=10), last + timedelta(days=41)
    counts: Counter[str] = Counter()
    events: set[tuple[int, str, date]] = set()
    with EdgarClient() as sec:
        filings = initial_filings(sec.quarterly_index(year, quarter))
        mapping, ticker_map_date = sec.ticker_exchanges()
        listed = listed_tickers(mapping)
        for filing in filings:
            if not first <= filing.filed < last:
                raise ValueError(f"{filing.accession} falls outside {year} Q{quarter}")
            cik = issuer_cik(sec, filing, listed)
            if cik is None:
                counts["multiple subject companies"] += 1
                continue
            tickers = listed.get(cik, set())
            if len(tickers) != 1:
                reason = "unmapped issuer" if not tickers else "multiple listed tickers"
                counts[reason] += 1
                continue
            ticker = next(iter(tickers))
            event = cik, ticker, filing.filed
            if event in events:
                counts["same issuer and filing date"] += 1
            events.add(event)

    curves = []
    outliers = []
    cache = config.RAW_DIR / "filing-radar"
    with httpx.Client(timeout=30, headers={"User-Agent": "Footnote filing-radar"}) as prices:
        quotes = NasdaqQuotes(prices, cache)
        market = quotes.closes("SPY", "etf", price_start, price_end)
        if sum(day >= last for day in market) < SESSIONS:
            raise ValueError("SPY history does not cover 20 sessions after quarter end")
        stocks = {
            ticker: quotes.closes(ticker, "stocks", price_start, price_end)
            for ticker in sorted({ticker for _, ticker, _ in events})
        }
        for _, ticker, filed in sorted(events):
            try:
                curve = cumulative_returns(filed, stocks[ticker], market)
            except PriceOutlier as exc:
                counts["issuer daily move above 50% in magnitude"] += 1
                outliers.append(f"{ticker} filed {filed}, first flagged session {exc}")
                continue
            if curve is None:
                reason = "incomplete price window" if stocks[ticker] else "no price history"
                counts[reason] += 1
            else:
                curves.append(curve)

    print(f"{year} Q{quarter}: {len(filings)} initial filings, {len(curves)} complete events")
    print(f"SEC ticker map snapshot downloaded: {ticker_map_date} UTC")
    for reason, count in sorted(counts.items()):
        print(f"  {reason}: {count}")
    for event in outliers:
        print(f"  Excluded outlier: {event}")
    if not curves:
        raise ValueError("No complete events to chart")
    write_chart(output, year, quarter, curves)
    final = [curve[-1] for curve in curves]
    se = f"{100 * stdev(final) / math.sqrt(len(final)):.2f} pp" if len(final) > 1 else "unavailable"
    negative = sum(value < 0 for value in final) / len(final)
    print(f"Mean day-{SESSIONS} cumulative abnormal price return: {mean(final):+.2%}")
    print(f"Median: {median(final):+.2%} | Naive standard error: {se} | Negative events: {negative:.1%}")
    print(f"Chart: {output}")
