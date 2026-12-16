from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from filingqa import config, filing_radar
from filingqa.cli import main
from filingqa.filing_radar import SESSIONS, NasdaqQuotes, cumulative_returns, parse_closes

FIXTURES = Path(__file__).parent / "fixtures"
ACCESSION = "0000000002-24-000001"


@pytest.fixture
def trading_days():
    friday = date(2024, 9, 27)
    dates = [friday + timedelta(days=offset) for offset in range(43)]
    return [day for day in dates if day.weekday() < 5]


@pytest.fixture
def filing_day_jumps(trading_days):
    filing_day = trading_days[0]
    previous_day = filing_day - timedelta(days=1)
    market = dict.fromkeys([previous_day, *trading_days], 100.0)
    stock = {previous_day: 100.0, filing_day: 125.0, **dict.fromkeys(trading_days[1:], 137.5)}
    return filing_day, stock, market


def test_filing_day_jump_is_excluded_but_day_one_jump_counts(filing_day_jumps):
    filed, stock, market = filing_day_jumps
    assert cumulative_returns(filed, stock, market) == pytest.approx([0.0, *([0.10] * SESSIONS)])


def test_cumulative_returns_use_next_market_session_and_require_complete_window(trading_days):
    market = {day: 100 * 1.01**i for i, day in enumerate(trading_days)}
    stock = {day: 100 * 1.02**i for i, day in enumerate(trading_days)}
    expected = [i / 100 for i in range(SESSIONS + 1)]
    friday, monday = trading_days[:2]
    assert monday - friday == timedelta(days=3)
    assert cumulative_returns(friday, stock, market) == pytest.approx(expected)
    assert cumulative_returns(friday + timedelta(days=1), stock, market) == pytest.approx(expected)
    assert cumulative_returns(friday - timedelta(days=1), stock, market) is None
    del stock[monday]
    assert cumulative_returns(friday, stock, market) is None


def quote_payload(symbol, rows):
    return {
        "status": {"rCode": 200, "bCodeMessage": None},
        "data": {"symbol": symbol, "totalRecords": len(rows), "tradesTable": {"rows": rows}},
    }


def test_nasdaq_missing_symbol_and_incomplete_response():
    missing = {
        "status": {"rCode": 400, "bCodeMessage": [{"code": 1001}]},
        "data": None,
    }
    assert parse_closes(missing, "TEST") == {}
    payload = quote_payload("TEST", [])
    payload["data"]["totalRecords"] = 1
    with pytest.raises(ValueError, match="incomplete results"):
        parse_closes(payload, "TEST")


@pytest.fixture
def request_clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)

    def sleep(delay):
        clock.now += delay

    monkeypatch.setattr(filing_radar, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    return clock


@pytest.mark.parametrize(("retry_status", "retry_after", "delay"), [(429, "3", 3), (503, "", 1)])
def test_nasdaq_spaces_requests_and_retries_once(
    tmp_path, request_clock, retry_status, retry_after, delay,
):
    timestamps = []
    responses = iter([
        httpx.Response(retry_status, headers={"Retry-After": retry_after}),
        httpx.Response(200, json=quote_payload("TEST", [])),
        httpx.Response(429),
        httpx.Response(429),
    ])

    def serve(_request):
        timestamps.append(request_clock.now)
        return next(responses)

    start, end = date(2024, 9, 1), date(2024, 11, 1)
    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        quotes = NasdaqQuotes(client, tmp_path)
        assert quotes.closes("TEST", "stocks", start, end) == {}
        with pytest.raises(ValueError, match=r"rate-limited TEST \(HTTP 429\)"):
            quotes.closes("TEST", "stocks", start, end)
    assert timestamps == [0, delay, delay + 1, delay + 2]


def test_filing_radar_cli_offline(tmp_path, monkeypatch, capsys, trading_days, request_clock):
    real_client = httpx.Client
    sec_requests = []
    price_requests = []
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setenv("SEC_USER_AGENT", "Filing Radar Test contact@example.test")
    header = (FIXTURES / "radar_submission_header.txt").read_text()

    def serve(request):
        path = request.url.path
        if request.url.host == "www.sec.gov":
            assert request.headers["User-Agent"] == "Filing Radar Test contact@example.test"
            sec_requests.append(path)
            if path.endswith("/QTR3/master.idx"):
                return httpx.Response(200, text=(FIXTURES / "radar_master_index.txt").read_text())
            if path.endswith("/company_tickers_exchange.json"):
                return httpx.Response(200, json={
                    "fields": ["cik", "name", "ticker", "exchange"],
                    "data": [
                        [2, "Reporter", "REPORT", "Nasdaq"], [7, "Issuer", "TEST-A", "NYSE"],
                        [8, "Split Issuer", "JUMP", "NYSE"],
                    ],
                })
            if path in {
                f"/Archives/edgar/data/2/{ACCESSION.replace('-', '')}/{ACCESSION}-index-headers.html",
                "/Archives/edgar/data/7/000000000224000002/0000000002-24-000002-index-headers.html",
            }:
                return httpx.Response(200, text=header)
            if path.endswith("0000000002-24-000005-index-headers.html"):
                return httpx.Response(200, text=header.replace("<CIK>0000000007", "<CIK>0000000008"))
            if path.endswith("0000000002-24-000006-index-headers.html"):
                extra_subject = "<SUBJECT-COMPANY>\n<CIK>0000000009\n</SUBJECT-COMPANY>\n"
                return httpx.Response(200, text=header.replace("</SEC-HEADER>", extra_subject + "</SEC-HEADER>"))
        elif request.url.host == "api.nasdaq.com":
            symbol = path.split("/")[-2]
            asset = request.url.params["assetclass"]
            assert (symbol, asset) in {("SPY", "etf"), ("JUMP", "stocks"), ("TEST.A", "stocks")}
            price_requests.append(symbol)
            growth = 1.01 if symbol == "SPY" else 1.02
            prices = [
                {"date": day.strftime("%m/%d/%Y"), "close": f"${100 * growth**i:.6f}"}
                for i, day in enumerate(trading_days)
            ]
            if symbol == "JUMP":
                prices[1]["close"] = "$190.00"
            return httpx.Response(200, json=quote_payload(symbol.replace(".", "/"), prices))
        pytest.fail(f"Unexpected request {request.url}")

    def offline_client(**kwargs):
        return real_client(transport=httpx.MockTransport(serve), **kwargs)

    monkeypatch.setattr(httpx, "Client", offline_client)
    output = tmp_path / "study.png"
    command = ["filing-radar", "--year", "2024", "--quarter", "3", "--output", str(output)]
    main(command)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    report = capsys.readouterr().out
    assert "4 initial filings, 1 complete events" in report
    assert "SEC ticker map snapshot downloaded:" in report
    assert "same issuer and filing date: 1" in report
    assert "multiple subject companies: 1" in report
    assert "issuer daily move above 50% in magnitude: 1" in report
    assert "Excluded outlier: JUMP filed 2024-09-27, first flagged session 2024-09-30: +90.00%" in report
    assert "Mean day-20 cumulative abnormal price return: +20.00%" in report
    assert "Median: +20.00% | Naive standard error: unavailable | Negative events: 0.0%" in report
    assert len(sec_requests) == 6
    assert price_requests == ["SPY", "JUMP", "TEST.A"]

    main(command)
    assert len(sec_requests) == 6
    assert price_requests == ["SPY", "JUMP", "TEST.A"]
