from datetime import date, timedelta
from pathlib import Path

import httpx
import pytest

from filingqa import config
from filingqa.cli import main
from filingqa.filing_radar import SESSIONS, cumulative_returns, parse_closes

FIXTURES = Path(__file__).parent / "fixtures"
ACCESSION = "0000000002-24-000001"


@pytest.fixture
def trading_days():
    friday = date(2024, 9, 27)
    dates = [friday + timedelta(days=offset) for offset in range(43)]
    return [day for day in dates if day.weekday() < 5]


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


def test_filing_radar_cli_offline(tmp_path, monkeypatch, capsys, trading_days):
    real_client = httpx.Client
    sec_requests = []
    price_requests = []
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setenv("SEC_USER_AGENT", "Filing Radar Test contact@example.test")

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
                    "data": [[2, "Reporter", "REPORT", "Nasdaq"], [7, "Issuer", "TEST-A", "NYSE"]],
                })
            if path in {
                f"/Archives/edgar/data/2/{ACCESSION.replace('-', '')}/{ACCESSION}-index-headers.html",
                "/Archives/edgar/data/7/000000000224000002/0000000002-24-000002-index-headers.html",
            }:
                return httpx.Response(200, text=(FIXTURES / "radar_submission_header.txt").read_text())
        elif request.url.host == "api.nasdaq.com":
            symbol = path.split("/")[-2]
            asset = request.url.params["assetclass"]
            assert (symbol, asset) in {("SPY", "etf"), ("TEST.A", "stocks")}
            price_requests.append(symbol)
            growth = 1.01 if symbol == "SPY" else 1.02
            prices = [
                {"date": day.strftime("%m/%d/%Y"), "close": f"${100 * growth**i:.6f}"}
                for i, day in enumerate(trading_days)
            ]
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
    assert "2 initial filings, 1 complete events" in report
    assert "same issuer and filing date: 1" in report
    assert "Mean day-20 cumulative abnormal price return: +20.00%" in report
    assert len(sec_requests) == 4
    assert price_requests == ["SPY", "TEST.A"]

    main(command)
    assert len(sec_requests) == 4
    assert price_requests == ["SPY", "TEST.A"]
