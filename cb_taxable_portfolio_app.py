from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from data_errors import MarketDataError
from portfolio_pipeline import BENCHMARK_GATE, run_pipeline
from selection_trace import SelectionTrace
from sharadar_backtest import configured_provider
from taxable_holdings import parse_taxable_holdings


LT_TAX_RATE = 0.239
ST_TAX_RATE = 0.40
DEFAULT_HOLDINGS_CSV = "TICKER,ALLOCATION_PCT,GAIN_PCT,TERM\nAAPL,15,25,LT"

HOW_IT_WORKS_MD = """
## How It Works

The taxable app uses the same selection engine and defaults as Backtest Protocol.
It is a research tool, not an investment recommendation or a tax optimizer.

**Universe and return gate**

Sharadar supplies S&P 500 membership as of the selected date and dated market
caps from the preceding seven days. The default pool is the top **125** eligible
companies. Energy-sector companies and specified oil, gold, cryptocurrency and
duplicate-share tickers are excluded from new selections. DISCK, FOX, NWS, TFCFA
and UA are excluded because historical caps were unavailable. Required missing
or invalid data stops the screen; there is no Yahoo fallback. Each run fetches
fresh data. Current Sharadar sector classifications are not point-in-time GICS,
so historical selections can have classification/look-ahead bias.

The default window is **104 weeks**, applying to the return gate, factor analysis,
downside beta and return ranking. The gate requires each stock to meet or exceed
SPY's return over the same weekly closes. You can choose 52 weeks, a percentage of
SPY's matched return, or turn the gate off. The as-of date includes only available
end-of-day data, not intraday prices.

**Factors, shadow priority and weights**

Factors are fitted before applying the return gate. Defaults are **12 Varimax
factors**, a **0.40 shadow cutoff**, a **0.59 minimum absolute non-shadow loading**,
and **16 target positions**. Shadow candidates are prioritized by lowest downside
beta; other candidates are ranked by highest trailing return. New selections
respect a maximum of three holdings per dominant factor. Downside beta requires
at least 12 paired weeks when SPY fell. Missing history can make new candidates
ineligible. Gross-margin preference is off; historical experiments are not
automatically adopted.

**12% loss-year rule: enabled by default**

At selection, if SPY's trailing **52-week return is -12% or lower**, apply all
three: a 104-week selection window, a maximum of three holdings per sector,
and shadow priority ranked by highest trailing return instead of downside beta.
Otherwise retain the selected baseline. With the default window, the first
adjustment is already in effect. The trigger uses only information available
at selection, not the subsequent portfolio-year return. This retrospectively
chosen rule may be overfit and does not guarantee downside protection.

**Taxable must-holds**

Every ticker entered in the CSV is a **must-hold at its entered allocation**.
Must-holds count toward the target and are reserved before new picks. They may
override universe/exclusion, gate, loading, factor and sector rules; warnings
disclose overrides and unavailable diagnostics. Remaining weight is divided
equally among new picks; without must-holds all positions are equally weighted.
A list allocated 100% produces only those holdings. Invalid input, allocations
above 100%, too few target slots, missing required prices or no eligible way
to allocate remaining weight stops the screen rather than dropping a holding.
Increase the target if the number of must-holds exceeds it.

Estimated tax drag uses fixed 23.9% long-term and 40% short-term tax rates. It is
informational, does not recommend sales, and does not change reserved weights.
Portfolio trailing return uses the actual allocation weights and is unavailable
if a holding lacks the required history.

**Historical backtests**

This app generates an as-of portfolio, not forward holding-year returns.
Backtest Protocol's historical exit estimates and saved-run controls remain in
that app; they do not represent verified merger or bankruptcy payouts. Historical
research results are not predictions or guarantees of future returns.
"""

HOW_IT_WORKS_DISCLAIMER_HTML = """
<div style="border: 2px solid #b00020; border-radius: 10px; padding: 14px 16px; background: rgba(176,0,32,0.05); color: #b00020; font-weight: 700; line-height: 1.5; margin-top: 1.5rem;">
<p>IMPORTANT: RESEARCH TOOL ONLY—NOT INVESTMENT ADVICE. THE CB PORTFOLIO PROTOCOL, ITS ANALYSIS, PORTFOLIO RESULTS, AND RELATED MATERIALS ARE PROVIDED FOR EDUCATIONAL AND RESEARCH PURPOSES ONLY. THEY ARE NOT INVESTMENT, FINANCIAL, TAX, OR LEGAL ADVICE, AND ARE NOT A RECOMMENDATION OR SOLICITATION TO BUY, SELL, OR HOLD ANY SECURITY. INVESTING INVOLVES RISK, INCLUDING THE POSSIBLE LOSS OF PRINCIPAL. PAST PERFORMANCE DOES NOT GUARANTEE FUTURE RESULTS. CONSULT A QUALIFIED FINANCIAL PROFESSIONAL WHO UNDERSTANDS YOUR CIRCUMSTANCES BEFORE MAKING ANY INVESTMENT DECISION.</p>
<p style="margin-bottom: 0;">AI-GENERATED CONTENT AND LIMITATIONS. THE APP AND ITS CODE WERE DEVELOPED WITH THE ASSISTANCE OF ARTIFICIAL INTELLIGENCE AND PROVIDED IN GOOD FAITH. THEY MAY CONTAIN ERRORS, OMISSIONS, INACCURATE OR FABRICATED (“HALLUCINATED”) INFORMATION, OR OTHER DEFECTS. DATA, CALCULATIONS, AND RESULTS MAY BE INCOMPLETE OR INCORRECT AND HAVE NOT BEEN INDEPENDENTLY VERIFIED. REVIEW AND VERIFY INFORMATION BEFORE RELYING ON IT FOR ANY PURPOSE.</p>
</div>
"""


def _settings() -> dict:
    try:
        return st.secrets.to_dict()
    except StreamlitSecretNotFoundError:
        return {}


def _get_holdings_csv_default() -> str:
    configured = _settings().get("HOLDINGS_CSV")
    return configured if isinstance(configured, str) and configured.strip() else DEFAULT_HOLDINGS_CSV


def _join_split_header(csv_text: str, required: list[str]) -> str:
    lines = [line.strip() for line in csv_text.splitlines() if line.strip()]
    for count in range(1, min(4, len(lines)) + 1):
        fields = {field.strip().upper() for field in "".join(lines[:count]).split(",")}
        if set(required).issubset(fields):
            return "\n".join(["".join(lines[:count]), *lines[count:]])
    return "\n".join(lines)


def _parse_holdings(csv_text: str, target_size: int = 16) -> tuple[pd.DataFrame, list[str]]:
    columns = ["TICKER", "ALLOCATION_PCT", "GAIN_PCT", "TERM"]
    text = _join_split_header(csv_text, columns) if csv_text.strip() else ",".join(columns)
    holdings = parse_taxable_holdings(text, target_size)
    if holdings.empty:
        return holdings.assign(WEIGHTED_GAIN=pd.Series(dtype=float), TAX_DRAG=pd.Series(dtype=float)), []
    holdings["WEIGHTED_GAIN"] = holdings["ALLOCATION_PCT"] * holdings["GAIN_PCT"] / 10000
    holdings["TAX_DRAG"] = holdings["WEIGHTED_GAIN"] * holdings["TERM"].map(
        {"LT": LT_TAX_RATE, "ST": ST_TAX_RATE})
    return holdings, holdings["TICKER"].tolist()


def _run_pipeline(
    as_of_date, gate_threshold, universe_size, n_factors, shadow_cutoff,
    target_size, must_go_in, held_weights, *, lookback_weeks=104, severe_loss_rule=True,
):
    if set(must_go_in) != set(held_weights):
        raise ValueError("Every must-hold ticker must have an entered allocation.")
    trace = SelectionTrace()
    provider = configured_provider(_settings())
    result = run_pipeline(
        as_of_date, gate_threshold, provider=provider, trace=trace, ui=st,
        universe_size=universe_size, n_factors=n_factors, shadow_cutoff=shadow_cutoff,
        target_portfolio_size=target_size, lookback_weeks=lookback_weeks,
        severe_loss_rule=severe_loss_rule, must_hold_allocations=held_weights,
    )
    for note in trace.selection_notes:
        st.warning(note)
    st.info(
        f"As of {as_of_date}; latest SPY daily close: {trace.price_as_of or 'unavailable'}. "
        f"Applied {trace.gate_weeks}-week gate: "
        + ("off." if trace.gate_threshold is None else f"return >= {trace.gate_threshold:.2%}.")
    )
    return result, trace


def _show_how_it_works() -> None:
    st.session_state.show_how_it_works = True


def _show_app() -> None:
    st.session_state.show_how_it_works = False


def main() -> None:
    st.set_page_config(page_title="CB Taxable Portfolio Dashboard", layout="wide",
                       initial_sidebar_state="expanded")
    st.title("CB Taxable Portfolio Engine")
    st.warning("RESEARCH TOOL ONLY - NOT INVESTMENT ADVICE. Investing involves risk, including "
               "loss of principal. Past performance does not guarantee future results. "
               "AI-assisted calculations may contain errors; verify before relying on them.")
    st.caption("Sharadar S&P 500 screening, matched SPY gates, factor diversification and taxable must-holds.")
    sidebar = st.sidebar
    nav1, nav2 = sidebar.columns(2)
    nav1.button("📘 How It Works", use_container_width=True, key="how_it_works_btn", on_click=_show_how_it_works)
    nav2.button("🏠 APP", use_container_width=True, key="back_to_app_btn", on_click=_show_app)
    if st.session_state.get("show_how_it_works", False):
        st.markdown(HOW_IT_WORKS_MD)
        st.markdown(HOW_IT_WORKS_DISCLAIMER_HTML, unsafe_allow_html=True)
        return

    sidebar.header("Protocol configuration")
    as_of_date = sidebar.date_input("As-of date", value=dt.date.today())
    lookback_weeks = sidebar.selectbox("Selection lookback period", [104, 52],
                                     format_func=lambda value: f"Trailing {value} weeks")
    threshold = None
    if sidebar.toggle("Enforce minimum trailing return", value=True):
        source = sidebar.radio("Gate threshold source", [
            "SPY trailing return (default)", "Percentage of SPY trailing return"])
        if source == "SPY trailing return (default)":
            threshold = BENCHMARK_GATE
        else:
            percentage = sidebar.number_input("S&P 500 trailing return (%)", min_value=0.0,
                                              value=100.0, step=5.0)
            threshold = {"spy_t12m_multiplier": percentage / 100}
        sidebar.caption(f"Uses SPY and stock returns from the same {lookback_weeks}-week window.")
    severe_loss_rule = sidebar.toggle("Apply all three after a SPY loss of 12% or more", value=True,
                                     help="SPY trailing 52-week return <= -12% activates a 104-week "
                                     "window, three-per-sector cap and return-ranked shadow priority.")
    universe_size = sidebar.number_input("Top S&P 500 by market cap", min_value=50, max_value=250,
                                        value=125, step=5)
    n_factors = sidebar.number_input("Varimax factors", min_value=3, max_value=12, value=12)
    shadow_cutoff = sidebar.slider("Shadow-list max loading cutoff", min_value=0.20,
                                  max_value=0.60, value=0.40, step=0.05)
    target_size = sidebar.number_input("Target portfolio size", min_value=10, max_value=30, value=16)
    sidebar.caption("Source: Sharadar end-of-day data, fetched fresh on each run. "
                    "Non-shadow minimum loading: 0.59. Gross-margin preference: off.")
    sidebar.markdown("#### Taxable must-hold positions")
    sidebar.caption("Every entered ticker must be retained at its entered portfolio allocation. "
                    "Remaining weight is split equally among new selections. Up to 50 rows.")
    holdings_csv = sidebar.text_area("Holdings (CSV)", value=_get_holdings_csv_default(), height=170,
                                    help="Keep the header. Clear the box to skip must-holds.")
    holdings_error = None
    try:
        holdings, must_go_in = _parse_holdings(holdings_csv, int(target_size))
        if not holdings.empty:
            tax_a, tax_b = sidebar.columns(2)
            tax_a.metric("Allocated", f"{holdings['ALLOCATION_PCT'].sum():.1f}%")
            tax_b.metric("Estimated tax drag", f"{holdings['TAX_DRAG'].sum():.2%}")
    except ValueError as exc:
        holdings_error = str(exc)
        sidebar.error(holdings_error)
    with sidebar.expander("Selection constraints"):
        st.markdown("- New picks exclude Energy, gold, bitcoin-related tickers and GOOG\n"
                    "- New picks respect three holdings per dominant factor\n"
                    "- Non-shadow picks require absolute loading >= 0.59\n"
                    "- Must-holds take priority; overridden rules are reported")
    st.caption("Tax drag uses fixed 23.9% LT and 40% ST rates, excludes state taxes and individual "
               "circumstances, and does not optimize sales. Do not enter sensitive information in a public app.")
    if not st.button("Run protocol", type="primary"):
        st.info("Set the screening parameters, then run the protocol to calculate a portfolio.")
        return
    if holdings_error:
        st.error("No portfolio was generated. Correct the taxable holdings input before running.")
        return
    try:
        result, trace = _run_pipeline(
            as_of_date, threshold, int(universe_size), int(n_factors), float(shadow_cutoff),
            int(target_size), must_go_in, dict(zip(holdings["TICKER"], holdings["ALLOCATION_PCT"])),
            lookback_weeks=lookback_weeks, severe_loss_rule=severe_loss_rule,
        )
    except (MarketDataError, ValueError) as exc:
        st.error(f"No portfolio was generated: {exc}")
        return
    benchmark, metrics, loadings, portfolio, survivors, _ = result
    effective_weeks = trace.gate_weeks or lookback_weeks
    return_label = f"{effective_weeks}-Week Return"
    col_a, col_b, col_c = st.columns(3)
    col_a.metric(f"S&P 500 (SPY) {effective_weeks}-week trailing return", f"{benchmark:.2%}")
    col_b.metric("Screen survivors", len(trace.factor_eligible_tickers))
    col_c.metric("Portfolio holdings", len(portfolio))
    if portfolio.empty:
        st.warning("No portfolio was generated. Review the reported selection errors.")
        return
    if "Taxable_Holding" not in portfolio:
        portfolio = portfolio.assign(Taxable_Holding=portfolio.index.isin(must_go_in))
    portfolio = portfolio.rename(columns={"T12M_Return": return_label})
    st.subheader(f"Portfolio allocation as of {as_of_date}")
    st.dataframe(portfolio.style.format({
        "Weight (%)": "{:.2f}%", "Downside_Beta": "{:.3f}", "Max_Factor_Loading": "{:.3f}",
        return_label: "{:.2%}"}), use_container_width=True)
    if not holdings.empty:
        st.markdown("**Taxable holdings**")
        st.dataframe(holdings.assign(IN_PORTFOLIO=holdings["TICKER"].isin(portfolio.index)),
                     use_container_width=True)
    if portfolio[return_label].notna().all():
        weighted_return = (portfolio[return_label] * portfolio["Weight (%)"]).sum() / portfolio["Weight (%)"].sum()
        st.metric("Portfolio weighted trailing return", f"{weighted_return:.2%}")
    else:
        st.warning("Portfolio weighted trailing return is unavailable: a holding lacks sufficient history.")
    st.download_button("Download portfolio CSV", data=portfolio.to_csv().encode("utf-8"),
                       file_name=f"taxable_portfolio_{as_of_date}.csv", mime="text/csv")
    st.subheader("Varimax factor loadings")
    st.dataframe(loadings.style.background_gradient(cmap="Blues"), use_container_width=True)
    if must_go_in:
        st.markdown("**Taxable holdings factor analysis**")
        held_loadings = loadings.reindex(must_go_in).dropna(how="all")
        if not held_loadings.empty:
            st.dataframe(held_loadings, use_container_width=True)
        missing = [ticker for ticker in must_go_in if ticker not in held_loadings.index]
        if missing:
            st.caption("Retained without factor diagnostics: " + ", ".join(missing))
    st.subheader("Surviving stocks, ranked by market cap")
    st.dataframe(survivors.rename(columns={"T12M_Return": return_label}), use_container_width=True)


if __name__ == "__main__":
    main()
