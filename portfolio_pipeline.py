"""Selection orchestration shared by the dashboard and headless backtests."""

from contextlib import nullcontext
import datetime
import math
import time

import pandas as pd
import numpy as np

import protocol_engine as engine
from data_errors import BenchmarkError, MarketDataError, describe_error
from data_provider import DEFAULT_PROVIDER
from symbol_utils import normalize_symbol
from metrics import calculate_downside_beta


# Default performance gate: the SPY trailing-12-month return computed from the same
# weekly price download, fill rules and 53-close window as each stock's return.
BENCHMARK_GATE = "spy_t12m"
POST_LOSS_TREND_GATE = "spy_t12m_or_positive_relative_13w_after_spy_loss"
POST_LOSS_104W_GATE = "spy_104w_after_spy_52w_loss"


BANNED_TICKERS_SECTORS = {
    "XLE", "XOM", "CVX", "COP", "SLB", "EOG", "OXY", "MPC", "PSX", "VLO",
    "GLD", "IAU", "NEM", "GOLD", "AEM",
    "BITO", "IBIT", "GBTC", "MSTR", "COIN", "GOOG",
}


def gate_mode(gate_threshold):
    """Classify benchmark, benchmark-percentage, fixed, or disabled gates."""
    if gate_threshold is None:
        return "off"
    if isinstance(gate_threshold, dict):
        multiplier = gate_threshold.get("spy_t12m_multiplier")
        if (set(gate_threshold) != {"spy_t12m_multiplier"}
                or isinstance(multiplier, bool)
                or not isinstance(multiplier, (int, float))
                or not math.isfinite(multiplier) or multiplier < 0):
            raise ValueError("SPY trailing-return multiplier must be a finite nonnegative number.")
        return "benchmark_percentage"
    if isinstance(gate_threshold, str):
        if gate_threshold == BENCHMARK_GATE:
            return "benchmark"
        if gate_threshold == POST_LOSS_TREND_GATE:
            return "post_loss_trend"
        if gate_threshold == POST_LOSS_104W_GATE:
            return "post_loss_104w"
        raise ValueError(f"Unknown performance gate {gate_threshold!r}")
    try:
        finite = math.isfinite(float(gate_threshold))
    except (TypeError, ValueError):
        finite = False
    if not finite:
        raise BenchmarkError(
            f"Performance gate threshold {gate_threshold!r} is missing or not finite; "
            "the gate was not applied as 0% or disabled.")
    return "fixed"


def _acquire(trace, description, fetch, *args, **kwargs):
    """Run a provider call; record and raise failures as MarketDataError."""
    try:
        return fetch(*args, **kwargs)
    except MarketDataError as exc:
        if trace is not None:
            trace.fail(exc)
        raise
    except Exception as exc:
        error = MarketDataError(f"{description} failed ({describe_error(exc)}).")
        if trace is not None:
            trace.fail(error)
        raise error from exc


def run_pipeline(end_date, gate_threshold, provider=None, trace=None, *,
                 universe_size=150, n_factors=12, shadow_cutoff=0.3,
                 target_portfolio_size=16, ui=None, shadow_fraction_limit=None,
                 shadow_priority="downside_beta", post_loss_min_loading=None,
                 lookback_weeks=None, post_loss_lookback_weeks=None,
                 post_loss_max_per_sector=None, post_loss_shadow_priority=None,
                 severe_loss_rule=False, min_loading=None, gross_margin_preference=False,
                 must_hold_allocations=None):
    """Select a portfolio as of end_date.

    gate_threshold: BENCHMARK_GATE (SPY T12M from this run's prices), a finite
    decimal return (fixed threshold), {"spy_t12m_multiplier": fraction}, or None
    (gate off). lookback_weeks selects 52 or 104 weeks for the gate, factor
    analysis and downside beta. None retains the legacy 52/104 split.
    post_loss_* options apply only when SPY's trailing 52-week return at
    rebalance is negative: a 104-week selection window, a per-sector holding
    cap, or an alternative shadow-list priority.
    severe_loss_rule applies all three when the 52-week return is at most -12%.
    min_loading overrides the non-shadow minimum for all years in an experiment.
    gross_margin_preference changes only the initial per-factor non-shadow ranking.
    Missing or invalid market data raises MarketDataError after recording the failure.
    """
    provider = DEFAULT_PROVIDER if provider is None else provider
    if must_hold_allocations:
        if (shadow_fraction_limit is not None or gross_margin_preference):
            raise ValueError("Must-hold positions cannot be combined with shadow-limit or gross-margin experiments.")
        if (len(must_hold_allocations) > target_portfolio_size
                or any(not isinstance(ticker, str) or not ticker or ticker != normalize_symbol(ticker.upper())
                       for ticker in must_hold_allocations)
                or any(isinstance(weight, bool) or not isinstance(weight, (int, float))
                       or not math.isfinite(weight) or not 0 < weight <= 100
                       for weight in must_hold_allocations.values())):
            raise ValueError("Invalid must-hold tickers, allocations, or target size.")
        allocation_total = math.fsum(must_hold_allocations.values())
        if math.isclose(allocation_total, 100.0, rel_tol=0, abs_tol=1e-10):
            allocation_total = 100.0
        if allocation_total > 100:
            raise ValueError("Must-hold allocations exceed 100%.")
        if len(must_hold_allocations) == target_portfolio_size and allocation_total < 100:
            raise ValueError("Must-hold allocations leave unallocated weight but fill all target slots.")
    if not isinstance(gross_margin_preference, bool):
        raise ValueError("Gross-margin preference must be enabled or disabled.")
    if gross_margin_preference and not callable(getattr(provider, "get_gross_margins", None)):
        raise MarketDataError("Gross-margin experiment requires a historical fundamentals provider.")
    if lookback_weeks is not None and (
            isinstance(lookback_weeks, bool) or lookback_weeks not in (52, 104)):
        raise ValueError("Selection lookback must be 52 or 104 weeks.")
    if lookback_weeks == 104 and (gate_threshold in (POST_LOSS_TREND_GATE, POST_LOSS_104W_GATE)
                                  if isinstance(gate_threshold, str) else False):
        raise ValueError("Post-loss experiments require the legacy or 52-week selection window.")
    if post_loss_min_loading is not None and (
            isinstance(post_loss_min_loading, bool)
            or not isinstance(post_loss_min_loading, (int, float))
            or not math.isfinite(post_loss_min_loading)
            or not shadow_cutoff <= post_loss_min_loading <= engine.NON_SHADOW_MIN_LOADING):
        raise ValueError("Post-loss loading threshold must be between the shadow cutoff and 0.59.")
    if min_loading is not None and (
            isinstance(min_loading, bool) or not isinstance(min_loading, (int, float))
            or not math.isfinite(min_loading)
            or not shadow_cutoff <= min_loading <= engine.NON_SHADOW_MIN_LOADING):
        raise ValueError("Minimum loading must be between the shadow cutoff and 0.59.")
    if min_loading is not None and post_loss_min_loading is not None:
        raise ValueError("Minimum loading cannot be combined with a post-loss loading experiment.")
    loss_rules = any(value is not None for value in (
        post_loss_lookback_weeks, post_loss_max_per_sector, post_loss_shadow_priority))
    if loss_rules and (lookback_weeks not in (None, 52) or gate_threshold != BENCHMARK_GATE):
        raise ValueError("Loss-year rules require the SPY gate and a 52-week or legacy selection window.")
    if post_loss_lookback_weeks not in (None, 104) or isinstance(post_loss_lookback_weeks, bool):
        raise ValueError("Loss-year lookback must be 104 weeks.")
    if post_loss_max_per_sector is not None and (
            isinstance(post_loss_max_per_sector, bool)
            or not isinstance(post_loss_max_per_sector, int) or post_loss_max_per_sector < 1):
        raise ValueError("Loss-year sector cap must be a positive integer.")
    if post_loss_shadow_priority not in (None, "trailing_return"):
        raise ValueError("Loss-year shadow priority must be trailing_return.")
    if not isinstance(severe_loss_rule, bool):
        raise ValueError("Severe-loss rule must be enabled or disabled.")
    if severe_loss_rule:
        if loss_rules or post_loss_min_loading is not None or (
                isinstance(gate_threshold, str) and gate_threshold != BENCHMARK_GATE):
            raise ValueError("The severe-loss rule cannot be combined with post-loss experiments.")
        loss_rules = True
        post_loss_lookback_weeks = 104
        post_loss_max_per_sector = 3
        post_loss_shadow_priority = "trailing_return"
    spinner = ui.spinner if ui is not None else lambda message: nullcontext()
    try:
        mode = gate_mode(gate_threshold)
    except (MarketDataError, ValueError) as exc:
        if trace is not None:
            trace.begin(end_date, None, provider, gate_mode="fixed")
            trace.fail(exc)
        raise
    if trace is not None:
        trace.begin(end_date, None if mode in (
            "benchmark", "benchmark_percentage", "post_loss_trend", "post_loss_104w")
                    else gate_threshold, provider,
                    gate_mode=mode)
        if mode == "benchmark_percentage":
            trace.benchmark_multiplier = gate_threshold["spy_t12m_multiplier"]
    with spinner(f"Fetching S&P 500 constituents ending {end_date}..."):
        sp500_df = _acquire(trace, "S&P 500 constituent download",
                            provider.get_constituents, end_date)
        if trace is not None:
            notes = getattr(provider, "notes", [])
            if gross_margin_preference:
                notes = [note.replace(
                    "Industry labels are not used in selection",
                    "Missing industry labels cause gross-margin ranking fallback"
                ) for note in notes]
            trace.selection_notes.extend(notes)
        candidates, ticker_to_sector = engine.prepare_universe(
            sp500_df, BANNED_TICKERS_SECTORS)
        if trace is not None:
            trace.constituent_universe = sp500_df["Symbol"].map(normalize_symbol).tolist()
            trace.screened_universe = list(candidates)
    with spinner("Sorting universe by actual Market Capitalization..."):
        mcaps_dict = _acquire(trace, "Market-cap download",
                              provider.get_market_caps, candidates, end_date)
        if getattr(provider, "exclude_missing_market_caps", False):
            excluded_caps = [ticker for ticker in candidates if ticker not in mcaps_dict]
            if excluded_caps:
                warning = (
                    f"Excluded {len(excluded_caps)} stocks before market-cap ranking because "
                    f"historical market caps are unavailable or invalid: {', '.join(excluded_caps)}. "
                    "The historical universe is altered; missing caps were not assigned zero."
                )
                if trace is not None:
                    trace.market_cap_excluded_tickers = excluded_caps
                    trace.selection_notes.append(warning)
                if ui is not None:
                    ui.warning(warning)
            candidates = [ticker for ticker in candidates if ticker in mcaps_dict]
        mcaps_dict = _acquire(trace, "Market-cap normalization",
                              engine.validate_market_caps, candidates, mcaps_dict)
        unknown_caps = [t for t in candidates if mcaps_dict[t] == 0]
        if unknown_caps:
            warning = engine.market_cap_warning(unknown_caps)
            if trace is not None:
                trace.selection_notes.append(warning)
            if ui is not None:
                ui.warning(warning)
        all_tickers = _acquire(trace, "Market-cap ranking",
                               engine.select_universe, candidates, mcaps_dict, universe_size)
        if trace is not None:
            trace.market_cap_universe = [t for t in all_tickers if t != "SPY"]
    external_sectors = {}
    if must_hold_allocations and callable(getattr(provider, "register_must_hold_tickers", None)):
        external_sectors = _acquire(trace, "Must-hold security lookup",
                                    provider.register_must_hold_tickers, list(must_hold_allocations))
    with spinner("Downloading historical price data..."):
        start_date = end_date - datetime.timedelta(days=engine.PRICE_HISTORY_DAYS)

        def download():
            for attempt in range(3):
                try:
                    requested = list(dict.fromkeys([*all_tickers, *(must_hold_allocations or {})]))
                    return provider.get_weekly_closes(requested, start_date, end_date)
                except MarketDataError:
                    # Providers use this for validated failures or exhausted transport retries.
                    raise
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 * (2 ** attempt))

        downloaded_data = _acquire(trace, "Weekly price download", download)
        if must_hold_allocations:
            missing = [
                ticker for ticker in must_hold_allocations
                if ticker not in downloaded_data.columns or downloaded_data.empty
                or pd.isna(downloaded_data[ticker].iloc[-1])
                or not math.isfinite(float(downloaded_data[ticker].iloc[-1]))
                or downloaded_data[ticker].iloc[-1] <= 0
            ]
            if missing:
                error = MarketDataError("Must-hold positions lack a valid latest price: " + ", ".join(missing))
                if trace is not None:
                    trace.fail(error)
                raise error
        data = downloaded_data.reindex(columns=all_tickers) if must_hold_allocations else downloaded_data
        if trace is not None:
            trace.price_as_of = _label(getattr(provider, "price_as_of", None))
        if lookback_weeks is None:
            sp500_bench_return, t12m_returns, returns_df, bench_ret = _acquire(
                trace, "Trailing-return calculation", engine.prepare_returns, data)
            downside_returns, downside_bench = engine.prepare_downside_returns(data)
        else:
            sp500_bench_return, t12m_returns, returns_df, bench_ret = _acquire(
                trace, "Trailing-return calculation", engine.prepare_returns, data,
                lookback_weeks, require_full_window=True)
            downside_returns, downside_bench = engine.prepare_downside_returns(data, lookback_weeks)
        # Loss year: SPY's trailing 52-week return at rebalance is negative.
        loss_year = bool(sp500_bench_return < 0)
        loss_year_52w_return = float(sp500_bench_return)
        if severe_loss_rule:
            trigger_return, _, _, _ = _acquire(
                trace, "Severe-loss trigger calculation", engine.prepare_returns, data,
                52, require_full_window=True)
            loss_year_52w_return = float(trigger_return)
            loss_year = bool(trigger_return <= -0.12 or math.isclose(
                trigger_return, -0.12, rel_tol=0.0, abs_tol=1e-14))
        applied_rules = []
        if loss_rules and loss_year:
            if post_loss_lookback_weeks is not None:
                lookback_weeks = post_loss_lookback_weeks
                sp500_bench_return, t12m_returns, returns_df, bench_ret = _acquire(
                    trace, "Loss-year 104-week return calculation", engine.prepare_returns, data,
                    lookback_weeks, require_full_window=True)
                downside_returns, downside_bench = engine.prepare_downside_returns(data, lookback_weeks)
                applied_rules.append("104-week lookback")
            if post_loss_max_per_sector is not None:
                applied_rules.append(f"max {post_loss_max_per_sector} per sector")
            if post_loss_shadow_priority is not None:
                applied_rules.append("return-ranked shadow list")
        if mode in ("benchmark", "post_loss_trend", "post_loss_104w"):
            gate_threshold = sp500_bench_return
        elif mode == "benchmark_percentage":
            gate_threshold = sp500_bench_return * gate_threshold["spy_t12m_multiplier"]
        if trace is not None:
            trace.benchmark_return = float(sp500_bench_return)
            if mode in ("benchmark", "benchmark_percentage", "post_loss_trend", "post_loss_104w"):
                trace.gate_threshold = float(gate_threshold)
            start, end = engine.trailing_window_bounds(data, lookback_weeks or 52)
            trace.benchmark_window_start = _label(start)
            trace.benchmark_window_end = _label(end)
            if loss_rules:
                trace.loss_year = loss_year
                trace.loss_year_52w_return = loss_year_52w_return
                trace.loss_year_rules = "; ".join(applied_rules) or "none"
                if severe_loss_rule:
                    trace.selection_notes.append(
                        f"Severe-loss rule: SPY trailing 52-week return "
                        f"{loss_year_52w_return:.2%}; trigger <= -12.00% "
                        f"{'met: all three rules applied' if loss_year else 'not met: baseline retained'}.")
            if lookback_weeks is not None or loss_rules:
                trace.gate_weeks = lookback_weeks or 52
                trace.gate_window_start = _label(start)
                trace.gate_window_end = _label(end)
            trace.price_eligible_tickers = [t for t in returns_df.columns if t != "SPY"]
    # FACTOR FIRST: factors are fitted on the full price-eligible universe, then the
    # performance gate is applied to the factor-eligible tickers.
    all_universe = [t for t in returns_df.columns if t != "SPY"]
    try:
        with spinner(f"Executing Phase 2: {n_factors}-Factor Varimax Orthogonality & Factor Loadings (full universe)..."):
            fit_factors = getattr(provider, "fit_factors", engine.fit_factors)
            valid_all, loadings_df, max_loadings, dominant_factors = fit_factors(
                returns_df, all_universe, n_factors)
    except engine.SelectionError as exc:
        if ui is not None:
            ui.error(str(exc))
        if trace is not None:
            trace.status = "selection_failed"
            trace.selection_notes.append(str(exc))
        return sp500_bench_return, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), []
    gate_label = ("Executing Phase 3: Performance Gate (104-week loss-year experiment)..."
                  if mode == "post_loss_104w" else
                  f"Executing Phase 3: Performance Gate ({lookback_weeks} weeks)..."
                  if lookback_weeks is not None else "Executing Phase 3: Performance Gate (T12M)...")
    with spinner(gate_label):
        recent_kwargs = {}
        if mode == "post_loss_104w":
            if sp500_bench_return < 0:
                gate_returns = _acquire(
                    trace, "104-week return calculation", engine.trailing_104w_returns, data)
                gate_threshold = float(gate_returns["SPY"])
                recent_kwargs["gate_returns"] = gate_returns
            if trace is not None:
                trace.gate_weeks = 104 if sp500_bench_return < 0 else 52
                trace.gate_threshold = float(gate_threshold)
                trace.gate_window_start = _label(data.index[-1] - datetime.timedelta(weeks=trace.gate_weeks))
                trace.gate_window_end = _label(data.index[-1])
        if mode == "post_loss_trend" and sp500_bench_return < 0:
            recent_kwargs["recent_qualifiers"] = _acquire(
                trace, "13-week relative-strength calculation", engine.recent_trend_qualifiers, data)
        survivor_tickers, survivors_df = engine.screen_survivors(
            t12m_returns, downside_returns, downside_bench, mcaps_dict, gate_threshold,
            **recent_kwargs)
        if trace is not None:
            trace.survivor_tickers = list(survivor_tickers)
        survivor_set = set(survivor_tickers)
        valid = [t for t in valid_all if t in survivor_set]
        loadings_df = loadings_df.loc[valid]
        if trace is not None:
            trace.factor_eligible_tickers = list(valid)
    try:
        if not valid:
            raise engine.SelectionError(
                "No factor-eligible tickers passed the performance gate!")
        with spinner("Executing Phase 4: Quantitative Scoring (Downside Beta) & Shadow List Identification..."):
            metrics_df, shadow_list = engine.score_metrics(
                valid, downside_returns, downside_bench, t12m_returns, max_loadings,
                dominant_factors, ticker_to_sector, shadow_cutoff)
    except engine.SelectionError as exc:
        if must_hold_allocations and allocation_total == 100:
            metrics_df = pd.DataFrame(columns=[
                "T12M_Return", "Downside_Beta", "Max_Factor_Loading", "Dominant_Factor", "Sector"])
            shadow_list = []
            if trace is not None:
                trace.selection_notes.append(f"{exc} Portfolio contains only fully allocated must-holds.")
        else:
            if ui is not None:
                ui.error(str(exc))
            if trace is not None:
                trace.status = "selection_failed"
                trace.selection_notes.append(str(exc))
            return sp500_bench_return, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), survivors_df, []
    with spinner("Analyzing Dominant Sectors per Factor..."):
        metrics_df, loadings_df, factor_headers = engine.label_factors(metrics_df, loadings_df)
    if must_hold_allocations:
        sectors = dict(zip(sp500_df["Symbol"].map(normalize_symbol), sp500_df["GICS Sector"]))
        members = set(sectors)
        sectors.update(external_sectors)
        for ticker in must_hold_allocations:
            reasons = []
            if ticker not in members:
                reasons.append("outside the S&P 500 selection universe")
            if ticker not in sectors:
                reasons.append("sector and sector-cap compliance unknown")
            if sectors.get(ticker) == "Energy" or ticker in BANNED_TICKERS_SECTORS:
                reasons.append("normally excluded ticker or sector")
            elif ticker in members and ticker not in all_tickers:
                reasons.append("outside the market-cap universe")
            elif ticker not in returns_df.columns:
                reasons.append("insufficient selection-window price history")
            elif ticker not in survivor_set:
                reasons.append("did not pass the return gate")
            elif ticker not in metrics_df.index:
                reasons.append("missing factor or downside-beta eligibility")
            if ticker not in metrics_df.index:
                prices = downloaded_data[ticker].ffill() if ticker in downloaded_data.columns else pd.Series(dtype=float)
                window = prices.iloc[-((lookback_weeks or 52) + 1):]
                period_return = np.nan
                if (len(window) == (lookback_weeks or 52) + 1
                        and np.isfinite(window).all() and window.gt(0).all()):
                    period_return = window.iloc[-1] / window.iloc[0] - 1
                downside = prices.pct_change(fill_method=None).reindex(downside_bench.index)
                beta = calculate_downside_beta(downside, downside_bench)
                dominant = dominant_factors.get(ticker)
                if isinstance(dominant, str) and dominant.startswith("Factor_"):
                    dominant = factor_headers[int(dominant.split("_")[1]) - 1]
                metrics_df.loc[ticker, ["T12M_Return", "Downside_Beta", "Max_Factor_Loading",
                                        "Dominant_Factor", "Sector"]] = [
                    period_return, beta, max_loadings.get(ticker, np.nan),
                    dominant or "N/A", sectors.get(ticker, "Unknown")]
            loading = metrics_df.loc[ticker, "Max_Factor_Loading"]
            if pd.notna(loading) and loading < shadow_cutoff and ticker not in shadow_list:
                shadow_list.append(ticker)
            if (pd.notna(loading) and loading >= shadow_cutoff
                    and loading < loading_kwargs_minimum(min_loading, post_loss_min_loading, loss_year)):
                reasons.append("below the non-shadow minimum loading")
            if pd.isna(metrics_df.loc[ticker, "T12M_Return"]):
                reasons.append("period return unavailable")
            if pd.isna(loading):
                reasons.append("factor loading and factor-cap compliance unavailable")
            if trace is not None:
                trace.selection_notes.append(
                    f"Must-hold {ticker} retained at {must_hold_allocations[ticker]:g}%"
                    + (f"; overrides or limitations: {', '.join(reasons)}." if reasons else
                       "; reserved ahead of normal selection priority."))
    gross_decisions = []
    if gross_margin_preference:
        universe = [ticker for ticker in all_tickers if ticker != "SPY"]
        selection_close = getattr(provider, "price_as_of", None) or end_date
        margins = _acquire(trace, "Historical gross-margin download",
                           provider.get_gross_margins, universe, selection_close)
        metadata = sp500_df.copy()
        metadata["Symbol"] = metadata["Symbol"].map(normalize_symbol)
        metadata = metadata.set_index("Symbol").reindex(universe)
        metadata["Gross_Margin"] = pd.to_numeric(
            pd.Series([margins.get(ticker, {}).get("margin") for ticker in universe],
                      index=metadata.index), errors="coerce")
        metadata["Gross_Margin_Status"] = "available"
        financial = metadata["GICS Sector"].isin(["Financials", "Financial Services"])
        industry = metadata["GICS Sub-Industry"].fillna("").str.strip()
        metadata["GICS Sub-Industry"] = industry
        metadata.loc[financial, "Gross_Margin_Status"] = "financial sector"
        metadata.loc[~financial & industry.isin(["", "Unavailable"]), "Gross_Margin_Status"] = "missing industry"
        metadata.loc[~financial & ~industry.isin(["", "Unavailable"])
                     & metadata["Gross_Margin"].isna(), "Gross_Margin_Status"] = "missing or stale margin"
        usable = metadata["Gross_Margin_Status"].eq("available")
        counts = metadata.loc[usable].groupby("GICS Sub-Industry")["Gross_Margin"].transform("count")
        metadata["Gross_Margin_Industry_Rank"] = float("nan")
        metadata.loc[usable, "Gross_Margin_Industry_Rank"] = (
            metadata.loc[usable].groupby("GICS Sub-Industry")["Gross_Margin"]
            .rank(method="average", pct=True).where(counts >= 2))
        metadata.loc[usable & metadata["Gross_Margin_Industry_Rank"].isna(),
                     "Gross_Margin_Status"] = "insufficient industry peers"
        for column in ("GICS Sub-Industry", "Gross_Margin", "Gross_Margin_Status",
                       "Gross_Margin_Industry_Rank"):
            metrics_df[column] = metadata[column].reindex(metrics_df.index)
        metrics_df["Gross_Margin_Filing_Date"] = [
            margins.get(ticker, {}).get("filing_date") for ticker in metrics_df.index]
        metrics_df["Gross_Margin_Period_End"] = [
            margins.get(ticker, {}).get("period_end") for ticker in metrics_df.index]
    with spinner("Executing Phase 5: Selection & Portfolio Assembly..."):
        loading_kwargs = {}
        if min_loading is not None:
            loading_kwargs["min_loading"] = min_loading
        if gross_margin_preference:
            loading_kwargs["gross_margin_preference"] = True
            loading_kwargs["gross_margin_decisions"] = gross_decisions
        if loss_rules and loss_year:
            if post_loss_max_per_sector is not None:
                loading_kwargs["max_per_sector"] = post_loss_max_per_sector
            if post_loss_shadow_priority is not None:
                shadow_priority = post_loss_shadow_priority
        if post_loss_min_loading is not None:
            loading_kwargs["min_loading"] = (
                post_loss_min_loading if loss_year else engine.NON_SHADOW_MIN_LOADING)
        if must_hold_allocations:
            loading_kwargs["must_hold_allocations"] = must_hold_allocations
        try:
            result = engine.assemble_portfolio(
                sp500_bench_return, metrics_df, loadings_df, survivors_df,
                factor_headers, shadow_list, target_portfolio_size,
                **({"shadow_fraction_limit": shadow_fraction_limit}
                   if shadow_fraction_limit is not None else {}),
                **({"shadow_priority": shadow_priority}
                   if shadow_priority != "downside_beta" else {}),
                **loading_kwargs)
        except engine.SelectionError as exc:
            raise MarketDataError(str(exc)) from exc
        if trace is not None:
            trace.finish(result[3], use_portfolio_weights=bool(must_hold_allocations))
            if must_hold_allocations:
                required = result[3].loc[list(must_hold_allocations)]
                factor_counts = required["Dominant_Factor"].value_counts()
                for factor, count in factor_counts.items():
                    if factor != "N/A" and count > 3:
                        trace.selection_notes.append(f"Must-holds override the three-per-factor cap for {factor}: {count} holdings.")
                if loss_rules and loss_year and post_loss_max_per_sector:
                    for sector, count in required["Sector"].value_counts().items():
                        if sector != "Unknown" and count > post_loss_max_per_sector:
                            trace.selection_notes.append(f"Must-holds override the sector cap for {sector}: {count} holdings.")
            if gross_margin_preference:
                relevant = {ticker for decision in gross_decisions for ticker in decision["candidates"]}
                stocks = {}
                for ticker in sorted(relevant):
                    row = metrics_df.loc[ticker]
                    margin, rank = row["Gross_Margin"], row["Gross_Margin_Industry_Rank"]
                    stocks[ticker] = {
                        "industry": row["GICS Sub-Industry"],
                        "margin": float(margin) if pd.notna(margin) else None,
                        "industry_rank": float(rank) if pd.notna(rank) else None,
                        "status": row["Gross_Margin_Status"],
                        "filing_date": row["Gross_Margin_Filing_Date"],
                        "period_end": row["Gross_Margin_Period_End"],
                    }
                trace.gross_margin_diagnostics = {"factors": gross_decisions, "stocks": stocks}
            if min_loading is not None:
                trace.effective_min_loading = min_loading
            if post_loss_min_loading is not None or mode == "post_loss_104w":
                trace.effective_min_loading = loading_kwargs.get("min_loading", engine.NON_SHADOW_MIN_LOADING)
                selected = set(result[3].index)
                shadow = set(shadow_list)
                trace.loading_candidates = [{
                    "Ticker": ticker,
                    "T12M_Return": float(row["T12M_Return"]),
                    "Max_Factor_Loading": float(row["Max_Factor_Loading"]),
                    "Dominant_Factor": row["Dominant_Factor"],
                    "Shadow": ticker in shadow,
                    "Newly_Loading_Eligible": (
                        ticker not in shadow and trace.effective_min_loading
                        <= row["Max_Factor_Loading"] < engine.NON_SHADOW_MIN_LOADING),
                    "Selected": ticker in selected,
                    "Outcome": (
                        "Selected: shadow priority" if ticker in selected and ticker in shadow
                        else "Selected: factor allocation"
                        if ticker in selected else "Below loading threshold"
                        if ticker not in shadow and row["Max_Factor_Loading"] < trace.effective_min_loading
                        else "Not selected by priority, factor limits or portfolio capacity"),
                } for ticker, row in metrics_df.iterrows()]
        return result


def _label(value):
    if value is None:
        return None
    return value.date().isoformat() if isinstance(value, pd.Timestamp) else str(value)


def loading_kwargs_minimum(min_loading, post_loss_min_loading, loss_year):
    if post_loss_min_loading is not None and loss_year:
        return post_loss_min_loading
    return min_loading if min_loading is not None else engine.NON_SHADOW_MIN_LOADING
