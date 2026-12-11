"""Offline regressions for the deployed Streamlit entry point and shared engine."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import cb_taxable_portfolio_app as app
import protocol_engine
from data_errors import MarketDataError
from sharadar_provider import SharadarProvider


AS_OF = dt.date(2026, 11, 6)
SPECS = {
    "SHADOW": (0.001, [0.3, 0.1]),
    "HIGH": (0.004, [0.59, 0.1]),
    "STRONG": (0.002, [0.95, 0.1]),
    "BELOW": (0.008, [0.589999, -0.589999]),
    "NEGATIVE": (0.003, [0.1, -0.59]),
    "FILL": (0.0015, [0.1, 0.7]),
    "CAPPED": (0.001, [0.1, 0.8]),
}


@pytest.fixture
def inputs(monkeypatch):
    weeks = np.arange(119)
    spy = np.where(weeks % 2, -0.01 - 0.003 * np.sin(weeks), 0.015)
    prices = {"SPY": 100 * np.cumprod(1 + np.r_[0, spy])}
    for ticker, (drift, _) in SPECS.items():
        beta = np.where(weeks < 67, 1.8, 0.8)
        prices[ticker] = 100 * np.cumprod(1 + np.r_[0, beta * spy + drift])
    closes = pd.DataFrame(prices, index=pd.date_range(end=AS_OF, periods=120, freq="W-FRI"))
    closes["GOOG"] = closes["HIGH"]
    caps = {ticker: (20 - i) * 1e9 for i, ticker in enumerate(SPECS)}
    seen = {"warnings": [], "fits": [], "closes": closes, "calls": []}

    class Provider:
        notes = []
        price_as_of = AS_OF

        def get_constituents(self, date):
            seen["calls"].append(("constituents", date))
            return pd.DataFrame({
                "Symbol": list(SPECS), "GICS Sector": ["Technology"] * len(SPECS)})

        def get_market_caps(self, tickers, date):
            return {ticker: caps[ticker] for ticker in tickers}

        def get_weekly_closes(self, tickers, start, end):
            seen["download"] = (tickers, start, end)
            return closes.reindex(columns=tickers)

    class Analyzer:
        def __init__(self, n_factors, rotation, method):
            assert rotation == "varimax" and method == "minres"
            self.n_factors = n_factors

        def fit(self, matrix):
            seen["fits"].append(matrix.copy())
            self.loadings_ = np.pad(
                np.array([SPECS[ticker][1] for ticker in matrix.columns]),
                ((0, 0), (0, self.n_factors - 2)))

    monkeypatch.setattr(app, "configured_provider", lambda settings: Provider())
    monkeypatch.setattr(app, "_get_holdings_csv_default", lambda: "")
    monkeypatch.setattr(protocol_engine, "FactorAnalyzer", Analyzer)
    monkeypatch.setattr(app.st, "warning", seen["warnings"].append)
    return seen


def run(required=None, **kwargs):
    required = {} if required is None else required
    return app._run_pipeline(AS_OF, app.BENCHMARK_GATE, 125, 2, 0.4, 16,
                             list(required), required, **kwargs)


def test_shared_engine_fits_before_gate_and_uses_matched_104_week_window(inputs):
    result, trace = run()
    prices = inputs["closes"]
    expected = prices.iloc[-1] / prices.iloc[-105] - 1
    assert result[0] == pytest.approx(expected["SPY"])
    assert set(trace.survivor_tickers) == set(expected[list(SPECS)][expected[list(SPECS)] >= expected["SPY"]].index)
    pd.testing.assert_frame_equal(
        inputs["fits"][0], prices.iloc[-105:].pct_change(fill_method=None).iloc[1:][list(SPECS)])
    assert "GOOG" not in inputs["fits"][0]
    assert trace.gate_weeks == 104
    assert inputs["download"][1:] == (AS_OF - dt.timedelta(days=742), AS_OF)


def test_must_holds_keep_weights_without_changing_factor_fit(inputs):
    result, trace = run({"GOOG": 25.0, "STRONG": 10.0})
    portfolio = result[3]
    assert portfolio.loc["GOOG", "Weight (%)"] == 25
    assert portfolio.loc["STRONG", "Weight (%)"] == 10
    assert portfolio.loc[["GOOG", "STRONG"], "Must_Hold"].all()
    new = portfolio.loc[~portfolio["Must_Hold"], "Weight (%)"]
    assert new.tolist() == pytest.approx([65 / len(new)] * len(new))
    assert portfolio["Weight (%)"].sum() == pytest.approx(100)
    assert trace.weights_fraction["GOOG"] == 0.25
    assert "GOOG" not in inputs["fits"][0]
    assert any("normally excluded" in warning for warning in inputs["warnings"])


def test_no_must_holds_preserves_equal_weight_protocol(inputs):
    result, _ = run()
    portfolio = result[3]
    assert portfolio["Weight (%)"].tolist() == [round(100 / len(portfolio), 2)] * len(portfolio)
    assert portfolio["Dominant_Factor"].value_counts().max() <= 3
    assert "BELOW" not in portfolio.index


def test_real_factor_analyzer_runs_with_deployment_libraries(inputs, monkeypatch):
    from factor_analyzer import FactorAnalyzer

    monkeypatch.setattr(protocol_engine, "FactorAnalyzer", FactorAnalyzer)
    closes = inputs["closes"]
    rng = np.random.default_rng(42)
    for ticker in SPECS:
        closes[ticker] = 100 * np.cumprod(1 + rng.normal(0.005, 0.02, len(closes)))
    result, trace = run()
    assert trace.status == "selected"
    assert not result[3].empty
    assert np.isfinite(result[2].to_numpy()).all()


def test_selected_52_week_percentage_gate_flows_to_shared_engine(inputs):
    result, trace = app._run_pipeline(
        AS_OF, {"spy_t12m_multiplier": 0.75}, 125, 2, 0.4, 16, [], {},
        lookback_weeks=52, severe_loss_rule=False)
    spy = inputs["closes"]["SPY"]
    expected = spy.iloc[-1] / spy.iloc[-53] - 1
    assert result[0] == pytest.approx(expected)
    assert trace.gate_threshold == pytest.approx(expected * 0.75)
    assert trace.gate_weeks == 52
    assert len(inputs["fits"][0]) == 52


def test_100_percent_must_hold_does_not_add_zero_weight_positions(inputs):
    result, _ = run({"GOOG": 100.0})
    assert result[3].index.tolist() == ["GOOG"]
    assert result[3]["Weight (%)"].tolist() == [100.0]


def test_missing_must_hold_price_is_not_silently_discarded(inputs):
    with pytest.raises(MarketDataError, match="Must-hold positions lack a valid latest price"):
        run({"MISSING": 20.0})


@pytest.mark.parametrize("triggered", [False, True])
def test_loss_year_uses_52_week_spy_trigger_and_changes_shadow_priority(inputs, triggered):
    closes = inputs["closes"]
    spy = np.where(np.arange(len(closes) - 1) % 2, -0.03 if triggered else -0.01, 0.015)
    closes["SPY"] = 100 * np.cumprod(1 + np.r_[0, spy])
    result, trace = run()
    assert trace.loss_year is triggered
    assert trace.loss_year_52w_return == pytest.approx(closes["SPY"].iloc[-1] / closes["SPY"].iloc[-53] - 1)
    if triggered:
        assert "return-ranked shadow list" in trace.loss_year_rules
        assert result[3]["Sector"].value_counts().max() <= 3


@pytest.mark.parametrize("row,match", [
    ("AAA,80,5,LT\nBBB,25,5,ST", "exceed 100"),
    ("AAA,20,5,LT\nAAA,10,5,ST", "only once"),
    ("AAA,20,no,LT", "finite GAIN_PCT"),
    ("AAA,0,5,LT", "greater than 0"),
    ("AAA,20,5,XX", "term LT or ST"),
])
def test_invalid_holdings_block_instead_of_disappearing(row, match):
    with pytest.raises(ValueError, match=match):
        app._parse_holdings("TICKER,ALLOCATION_PCT,GAIN_PCT,TERM\n" + row)


def test_target_size_and_split_header_validation():
    text = "TICKER,ALLOCATION_PCT,\nGAIN_PCT,TERM\nBRK.B,25,5,LT\nAAA,10,5,ST"
    holdings, tickers = app._parse_holdings(text)
    assert tickers == ["BRK-B", "AAA"]
    assert holdings.loc[0, "TAX_DRAG"] == pytest.approx(0.25 * 0.05 * 0.239)
    with pytest.raises(ValueError, match="target portfolio size"):
        app._parse_holdings(text, 1)


def test_deployed_launcher_defaults_and_actual_pipeline(inputs):
    page = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py"))).run(timeout=30)
    assert not page.exception
    assert page.selectbox[0].value == 104
    assert next(item.value for item in page.number_input if item.label == "Top S&P 500 by market cap") == 125
    assert next(item.value for item in page.number_input if item.label == "Varimax factors") == 12
    assert next(item.value for item in page.number_input if item.label == "Target portfolio size") == 16
    assert page.slider[0].value == 0.4
    assert all(toggle.value for toggle in page.toggle)
    page.text_area[0].set_value("TICKER,ALLOCATION_PCT,GAIN_PCT,TERM\nGOOG,25,5,LT").run()
    next(button for button in page.button if button.label == "Run protocol").click().run(timeout=30)
    assert not page.exception and not page.error
    portfolio = next(item.value for item in page.dataframe if "Must_Hold" in item.value)
    assert portfolio.loc["GOOG", "Weight (%)"] == 25
    assert "104-Week Return" in portfolio
    assert len(page.get("download_button")) == 1


def test_invalid_csv_stops_before_provider_call(inputs):
    page = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py"))).run(timeout=30)
    page.text_area[0].set_value("TICKER,ALLOCATION_PCT,GAIN_PCT,TERM\nAAA,120,5,LT").run()
    next(button for button in page.button if button.label == "Run protocol").click().run(timeout=30)
    assert not page.exception and page.error
    assert not inputs["calls"]


def test_how_it_works_navigation_uses_new_defaults(inputs):
    page = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py"))).run(timeout=30)
    page.button(key="how_it_works_btn").click().run(timeout=30)
    assert not page.exception
    text = " ".join(item.value for item in page.markdown)
    assert "**104 weeks**" in text and "**125**" in text and "**12 Varimax" in text
    assert "**must-hold at its entered allocation**" in text
    page.button(key="back_to_app_btn").click().run(timeout=30)
    assert not page.exception and page.text_area


def test_missing_sharadar_key_stops_without_yahoo(monkeypatch):
    from sharadar_backtest import configured_provider

    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    monkeypatch.setattr(app, "_settings", lambda: {})
    monkeypatch.setattr(app, "_get_holdings_csv_default", lambda: "")
    monkeypatch.setattr(app, "configured_provider", configured_provider)
    page = AppTest.from_file(str(Path(__file__).with_name("streamlit_app.py"))).run(timeout=30)
    next(button for button in page.button if button.label == "Run protocol").click().run(timeout=30)
    assert not page.exception
    assert any("SHARADAR_API_KEY" in error.value for error in page.error)
    assert not page.dataframe


def test_non_constituent_stock_and_fund_use_resolved_price_tables(tmp_path):
    class Client:
        def table(self, resource, fields, **filters):
            ticker = filters.get("ticker", "")
            if resource == "tickers":
                rows = {("stocks", "OTHER"): [("OTHER", "Technology")],
                        ("funds", "FUND"): [("FUND", None)]}.get((filters["table"], ticker), [])
                return pd.DataFrame(rows, columns=["ticker", "sector"])
            assert (resource, ticker) in {("stocks", "OTHER"), ("funds", "FUND,SPY")}
            return pd.DataFrame([{"ticker": symbol, "date": "2025-01-02", "closeadj": "100"}
                                 for symbol in ticker.split(",")])

    provider = SharadarProvider("fixture-only", tmp_path, client=Client())
    assert provider.register_must_hold_tickers(["OTHER", "FUND"]) == {"OTHER": "Technology"}
    prices = provider.get_weekly_closes(["OTHER", "FUND", "SPY"], dt.date(2024, 12, 30), dt.date(2025, 1, 2))
    assert set(prices) == {"OTHER", "FUND", "SPY"}
