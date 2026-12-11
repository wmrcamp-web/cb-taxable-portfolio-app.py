"""Validate taxable holdings and their reserved portfolio allocations."""

import io
import math
import re

import pandas as pd

from symbol_utils import normalize_symbol


def parse_taxable_holdings(text, target_size):
    columns = ["TICKER", "ALLOCATION_PCT", "GAIN_PCT", "TERM"]
    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str).dropna(how="all")
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Unable to read holdings CSV: {exc}") from exc
    frame.columns = frame.columns.str.strip().str.upper()
    if frame.columns.duplicated().any() or not set(columns).issubset(frame.columns):
        raise ValueError("Holdings CSV must have unique TICKER, ALLOCATION_PCT, GAIN_PCT and TERM columns.")
    if len(frame) > 50:
        raise ValueError("Holdings CSV may contain at most 50 rows; no holdings were discarded.")
    frame = frame[columns].copy()
    frame["TICKER"] = frame["TICKER"].fillna("").str.strip().str.upper().map(normalize_symbol)
    frame["TERM"] = frame["TERM"].fillna("").str.strip().str.upper()
    if not frame["TICKER"].map(lambda value: bool(re.fullmatch(r"[A-Z0-9][A-Z0-9-]*", value))).all():
        raise ValueError("Every holding must have a valid ticker symbol.")
    if frame["TICKER"].duplicated().any():
        raise ValueError("Each must-hold ticker may appear only once.")
    if not frame["TERM"].isin(["LT", "ST"]).all():
        raise ValueError("Every holding must have term LT or ST.")
    for column in ("ALLOCATION_PCT", "GAIN_PCT"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if not frame[column].map(lambda value: math.isfinite(value)).all():
            raise ValueError(f"Every holding must have a finite {column}.")
    if not frame["ALLOCATION_PCT"].between(0, 100, inclusive="right").all():
        raise ValueError("Each must-hold allocation must be greater than 0% and at most 100%.")
    if len(frame) > target_size:
        raise ValueError("Must-hold count exceeds target portfolio size; increase the target.")
    total = math.fsum(frame["ALLOCATION_PCT"])
    if math.isclose(total, 100.0, rel_tol=0, abs_tol=1e-10):
        total = 100.0
    if total > 100:
        raise ValueError("Must-hold allocations exceed 100%.")
    if len(frame) == target_size and total < 100:
        raise ValueError("Must-hold allocations leave unallocated weight but fill all target slots; increase the target or adjust allocations.")
    return frame
