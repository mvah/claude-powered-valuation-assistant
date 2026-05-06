"""
financial_data.py — Fetch and normalise financial data via yfinance.

Design decisions:
  - yfinance chosen for its breadth (equities, ETFs, global exchanges), zero
    cost, and no API-key requirement — ideal for an academic prototype.
  - All fields are Optional[float]; callers must check for None before use.
    This is preferable to magic sentinel values (0, -1) that could corrupt
    downstream arithmetic.
  - Multiple fallback row-names are tried for each cash-flow / income-statement
    line item because yfinance label strings changed across library versions
    and differ between exchanges.
  - Raw yfinance values are stored in the company's native currency without
    scaling; the formatter is responsible for human-readable abbreviations.
"""

import warnings
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf


# ── Data container ────────────────────────────────────────────────────────────

@dataclass
class FinancialData:
    """Normalised financial snapshot for one equity ticker."""

    # Identification
    ticker: str
    company_name: str
    sector: str
    industry: str
    country: str
    currency: str

    # Market / price data
    current_price: Optional[float] = None
    fifty_two_week_high: Optional[float] = None
    fifty_two_week_low: Optional[float] = None
    market_cap: Optional[float] = None
    shares_outstanding: Optional[float] = None
    beta: Optional[float] = None

    # Per-share metrics
    eps_ttm: Optional[float] = None
    book_value_per_share: Optional[float] = None

    # Income statement (trailing twelve months where possible)
    revenue_ttm: Optional[float] = None
    gross_profit_ttm: Optional[float] = None
    ebitda_ttm: Optional[float] = None
    net_income_ttm: Optional[float] = None
    interest_expense_ttm: Optional[float] = None

    # Cash flow (TTM)
    operating_cash_flow_ttm: Optional[float] = None
    capex_ttm: Optional[float] = None
    free_cash_flow_ttm: Optional[float] = None

    # Historical series — list of (year: int, value: float) tuples, newest first
    fcf_history: list = field(default_factory=list)
    revenue_history: list = field(default_factory=list)

    # Balance sheet (most recent quarter)
    total_debt: Optional[float] = None
    cash_and_equivalents: Optional[float] = None
    total_equity: Optional[float] = None
    total_assets: Optional[float] = None
    net_debt: Optional[float] = None

    # Valuation multiples (as reported by yfinance / computed)
    pe_ratio: Optional[float] = None
    forward_pe: Optional[float] = None
    pb_ratio: Optional[float] = None
    ps_ratio: Optional[float] = None
    ev_ebitda: Optional[float] = None
    enterprise_value: Optional[float] = None

    # Dividends
    dividend_yield: Optional[float] = None
    payout_ratio: Optional[float] = None

    # Analyst consensus
    target_price_mean: Optional[float] = None
    target_price_high: Optional[float] = None
    target_price_low: Optional[float] = None
    recommendation: Optional[str] = None

    # Data-quality audit trail
    data_warnings: list = field(default_factory=list)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _safe(info: dict, *keys, default=None):
    """Return the first non-null value found among *keys in *info*."""
    for key in keys:
        val = info.get(key)
        if val is None:
            continue
        if isinstance(val, float) and np.isnan(val):
            continue
        if val == "N/A":
            continue
        return val
    return default


def _df_row(df: pd.DataFrame, *candidate_labels) -> Optional[pd.Series]:
    """Return the first matching row from a DataFrame index."""
    for label in candidate_labels:
        if label in df.index:
            return df.loc[label]
    return None


def _first_valid(series: Optional[pd.Series]) -> Optional[float]:
    """Return the first non-NaN numeric value from a pandas Series."""
    if series is None:
        return None
    for val in series:
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            try:
                return float(val)
            except (TypeError, ValueError):
                continue
    return None


def _series_to_history(series: Optional[pd.Series]) -> list:
    """Convert a dated pandas Series into [(year, value), ...] newest first."""
    if series is None:
        return []
    results = []
    for date_idx, val in series.items():
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        try:
            year = date_idx.year if hasattr(date_idx, "year") else int(str(date_idx)[:4])
            results.append((year, float(val)))
        except (TypeError, ValueError, AttributeError):
            continue
    return results  # already newest-first from yfinance column order


# ── Public API ────────────────────────────────────────────────────────────────

def fetch_financial_data(ticker_symbol: str) -> FinancialData:
    """
    Fetch comprehensive financial data for *ticker_symbol*.

    Returns a :class:`FinancialData` instance.  Fields that cannot be
    retrieved are ``None``; callers should check before use.  Any non-fatal
    issues are recorded in ``data.data_warnings``.

    Raises ``ValueError`` if the ticker is not recognised by yfinance.
    """
    symbol = ticker_symbol.strip().upper()
    warnings_list: list[str] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tk = yf.Ticker(symbol)
        info: dict = tk.info or {}

    # Verify the ticker returned something meaningful
    if not info or info.get("quoteType") is None:
        raise ValueError(
            f"Ticker '{symbol}' not found. "
            "Check the symbol and ensure it is listed on a supported exchange."
        )

    # ── Basic identifiers ────────────────────────────────────────────────────
    fd = FinancialData(
        ticker=symbol,
        company_name=_safe(info, "longName", "shortName") or symbol,
        sector=_safe(info, "sector") or "Unknown",
        industry=_safe(info, "industry") or "Unknown",
        country=_safe(info, "country") or "Unknown",
        currency=_safe(info, "currency") or "USD",
        current_price=_safe(info, "currentPrice", "regularMarketPrice", "previousClose"),
        fifty_two_week_high=_safe(info, "fiftyTwoWeekHigh"),
        fifty_two_week_low=_safe(info, "fiftyTwoWeekLow"),
        market_cap=_safe(info, "marketCap"),
        shares_outstanding=_safe(info, "sharesOutstanding", "impliedSharesOutstanding"),
        beta=_safe(info, "beta"),
        eps_ttm=_safe(info, "trailingEps"),
        book_value_per_share=_safe(info, "bookValue"),
        revenue_ttm=_safe(info, "totalRevenue"),
        gross_profit_ttm=_safe(info, "grossProfits"),
        ebitda_ttm=_safe(info, "ebitda"),
        net_income_ttm=_safe(info, "netIncomeToCommon"),
        operating_cash_flow_ttm=_safe(info, "operatingCashflow"),
        total_debt=_safe(info, "totalDebt"),
        cash_and_equivalents=_safe(info, "totalCash"),
        total_assets=_safe(info, "totalAssets"),
        pe_ratio=_safe(info, "trailingPE"),
        forward_pe=_safe(info, "forwardPE"),
        pb_ratio=_safe(info, "priceToBook"),
        ps_ratio=_safe(info, "priceToSalesTrailing12Months"),
        ev_ebitda=_safe(info, "enterpriseToEbitda"),
        enterprise_value=_safe(info, "enterpriseValue"),
        dividend_yield=_safe(info, "dividendYield"),
        payout_ratio=_safe(info, "payoutRatio"),
        target_price_mean=_safe(info, "targetMeanPrice"),
        target_price_high=_safe(info, "targetHighPrice"),
        target_price_low=_safe(info, "targetLowPrice"),
        recommendation=_safe(info, "recommendationKey"),
    )

    # ── Cash flow statement ──────────────────────────────────────────────────
    try:
        cf = tk.cashflow
        if cf is not None and not cf.empty:
            ocf_row = _df_row(
                cf,
                "Operating Cash Flow",
                "Total Cash From Operating Activities",
                "Cash From Operations",
            )
            capex_row = _df_row(
                cf,
                "Capital Expenditure",
                "Capital Expenditures",
                "Purchase Of Property Plant And Equipment",
                "Purchases Of Property And Equipment",
            )

            # Override TTM OCF from statement if not in info dict
            if fd.operating_cash_flow_ttm is None:
                fd.operating_cash_flow_ttm = _first_valid(ocf_row)

            if capex_row is not None:
                capex_val = _first_valid(capex_row)
                if capex_val is not None:
                    fd.capex_ttm = abs(capex_val)  # CapEx is negative in cash flows

            if fd.operating_cash_flow_ttm is not None and fd.capex_ttm is not None:
                fd.free_cash_flow_ttm = fd.operating_cash_flow_ttm - fd.capex_ttm

            # Historical FCF series
            if ocf_row is not None:
                ocf_hist = _series_to_history(ocf_row)
                capex_hist: dict = {}
                if capex_row is not None:
                    for year, val in _series_to_history(capex_row):
                        capex_hist[year] = abs(val)
                fd.fcf_history = [
                    (year, ocf - capex_hist.get(year, 0.0))
                    for year, ocf in ocf_hist
                ]
    except Exception as exc:
        warnings_list.append(f"Cash flow statement unavailable: {exc}")

    # ── Income statement (for interest expense + revenue history) ────────────
    try:
        fin = tk.financials
        if fin is not None and not fin.empty:
            ie_row = _df_row(
                fin,
                "Interest Expense",
                "Interest Expense Non Operating",
                "Net Non Operating Interest Income Expense",
            )
            if ie_row is not None:
                ie_val = _first_valid(ie_row)
                if ie_val is not None:
                    fd.interest_expense_ttm = abs(ie_val)

            rev_row = _df_row(fin, "Total Revenue", "Revenue")
            if rev_row is not None:
                fd.revenue_history = _series_to_history(rev_row)
    except Exception as exc:
        warnings_list.append(f"Income statement unavailable: {exc}")

    # ── Balance sheet (total equity) ─────────────────────────────────────────
    try:
        bs = tk.balance_sheet
        if bs is not None and not bs.empty:
            eq_row = _df_row(
                bs,
                "Stockholders Equity",
                "Total Stockholder Equity",
                "Common Stock Equity",
                "Total Equity Gross Minority Interest",
            )
            if eq_row is not None:
                eq_val = _first_valid(eq_row)
                if eq_val is not None:
                    fd.total_equity = eq_val
    except Exception as exc:
        warnings_list.append(f"Balance sheet unavailable: {exc}")

    # Fallback: estimate equity from BVPS × shares
    if fd.total_equity is None:
        if fd.book_value_per_share is not None and fd.shares_outstanding is not None:
            fd.total_equity = fd.book_value_per_share * fd.shares_outstanding

    # ── Derived metrics ──────────────────────────────────────────────────────
    if fd.total_debt is not None and fd.cash_and_equivalents is not None:
        fd.net_debt = fd.total_debt - fd.cash_and_equivalents

    if fd.enterprise_value is None:
        if fd.market_cap is not None and fd.net_debt is not None:
            fd.enterprise_value = fd.market_cap + fd.net_debt

    if fd.ps_ratio is None and fd.market_cap is not None and fd.revenue_ttm:
        fd.ps_ratio = fd.market_cap / fd.revenue_ttm

    # ── Validation warnings ──────────────────────────────────────────────────
    critical_fields = {
        "current_price": fd.current_price,
        "market_cap": fd.market_cap,
        "free_cash_flow": fd.free_cash_flow_ttm,
        "eps_ttm": fd.eps_ttm,
    }
    for name, val in critical_fields.items():
        if val is None:
            warnings_list.append(f"Missing critical field: {name}")

    if fd.free_cash_flow_ttm is not None and fd.free_cash_flow_ttm < 0:
        warnings_list.append(
            "Free cash flow is negative — DCF result should be treated with caution"
        )

    fd.data_warnings = warnings_list
    return fd
