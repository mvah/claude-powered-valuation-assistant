"""
dcf.py — Discounted Cash Flow valuation engine.

Design decisions:
  - WACC is built up from first principles (CAPM for equity, interest coverage
    for debt) so the model is transparent and auditable.  When data is missing,
    documented fallbacks from config.py are applied and flagged in warnings.
  - FCF growth is estimated from the historical CAGR of free cash flows where
    available (≥ 2 data points required).  A single-year fallback uses the
    default from config.  Both are bounded by max_growth_cap / min_growth_floor
    to prevent garbage-in-garbage-out projections.
  - Terminal value uses the Gordon Growth Model:  TV = FCF_n × (1 + g) / (WACC - g).
    This is the most theoretically defensible method for a going-concern business.
  - Equity value = PV(projected FCFs) + PV(terminal value) - net debt.
    Net debt is subtracted because DCF yields enterprise value; shareholders
    own the residual after debt obligations.
  - All intermediate values are stored in DCFResult so the formatter can surface
    the full working (projected FCFs, PVs, terminal value, WACC breakdown, etc.)
    and Claude can refer to the numbers in its narrative.
"""

import math
from dataclasses import dataclass, field
from typing import Optional

from config import (
    DCF_DEFAULTS,
    RISK_FREE_RATE,
    EQUITY_RISK_PREMIUM,
    DEFAULT_BETA,
    DEFAULT_COST_OF_DEBT,
)
from src.data.financial_data import FinancialData


# ── Result container ───────────────────────────────────────────────────────────

@dataclass
class DCFResult:
    """All outputs and working from the DCF model."""

    # WACC decomposition
    cost_of_equity: float = 0.0
    cost_of_debt: float = 0.0
    tax_rate: float = 0.21
    debt_weight: float = 0.0
    equity_weight: float = 1.0
    wacc: float = 0.0

    # Growth assumptions
    fcf_growth_rate: float = 0.0
    terminal_growth_rate: float = 0.025
    base_fcf: Optional[float] = None   # TTM FCF used as year-0 baseline

    # Projected free cash flows: list of (year_label: str, fcf: float)
    projected_fcfs: list = field(default_factory=list)

    # Present values of each projected FCF
    pv_fcfs: list = field(default_factory=list)

    # Terminal value (undiscounted and PV)
    terminal_value: Optional[float] = None
    pv_terminal_value: Optional[float] = None

    # Summaries
    total_pv_fcfs: Optional[float] = None
    enterprise_value_dcf: Optional[float] = None
    net_debt_used: float = 0.0
    equity_value: Optional[float] = None
    shares_outstanding: Optional[float] = None
    intrinsic_value_per_share: Optional[float] = None
    current_price: Optional[float] = None
    implied_upside_pct: Optional[float] = None

    # Data quality
    warnings: list = field(default_factory=list)
    is_valid: bool = True


# ── Internal helpers ───────────────────────────────────────────────────────────

def _compute_fcf_cagr(fcf_history: list) -> Optional[float]:
    """
    Compute CAGR of FCF from historical (year, value) tuples (newest first).

    Requires at least 2 data points where both start and end FCF are positive.
    Returns None when the computation is undefined (e.g., negative base FCF).
    """
    valid = [(y, v) for y, v in fcf_history if v is not None]
    if len(valid) < 2:
        return None

    # newest-first order: index 0 = most recent, last = oldest
    newest_year, newest_val = valid[0]
    oldest_year, oldest_val = valid[-1]

    n_years = newest_year - oldest_year
    if n_years <= 0:
        return None

    # CAGR is only meaningful when both endpoints are positive
    if oldest_val <= 0 or newest_val <= 0:
        return None

    return (newest_val / oldest_val) ** (1.0 / n_years) - 1.0


def _bound_growth(rate: float, cfg: dict) -> float:
    return max(cfg["min_growth_floor"], min(cfg["max_growth_cap"], rate))


# ── Public API ─────────────────────────────────────────────────────────────────

def compute_dcf(fd: FinancialData) -> DCFResult:
    """
    Run a full DCF valuation for the company described in *fd*.

    All assumptions are documented in DCFResult.warnings so callers can
    surface them to the user.  Returns a DCFResult; is_valid=False if the
    model cannot produce a meaningful number (e.g., missing FCF or shares).
    """
    cfg = DCF_DEFAULTS
    result = DCFResult(
        terminal_growth_rate=cfg["terminal_growth_rate"],
        tax_rate=cfg["tax_rate"],
        current_price=fd.current_price,
        shares_outstanding=fd.shares_outstanding,
    )
    warnings = result.warnings

    # ── 1. Cost of equity (CAPM) ─────────────────────────────────────────────
    beta = fd.beta if fd.beta is not None else DEFAULT_BETA
    if fd.beta is None:
        warnings.append(
            f"Beta unavailable — using market beta of {DEFAULT_BETA:.1f} "
            "(implies average systematic risk)"
        )
    cost_of_equity = RISK_FREE_RATE + beta * EQUITY_RISK_PREMIUM
    result.cost_of_equity = cost_of_equity

    # ── 2. Cost of debt (after-tax) ──────────────────────────────────────────
    if fd.interest_expense_ttm and fd.total_debt and fd.total_debt > 0:
        pre_tax_cod = fd.interest_expense_ttm / fd.total_debt
        # sanity-bound: between 1% and 20%
        pre_tax_cod = max(0.01, min(0.20, pre_tax_cod))
    else:
        pre_tax_cod = DEFAULT_COST_OF_DEBT
        warnings.append(
            f"Interest expense or total debt unavailable — "
            f"using default cost of debt of {DEFAULT_COST_OF_DEBT:.1%}"
        )
    after_tax_cod = pre_tax_cod * (1 - cfg["tax_rate"])
    result.cost_of_debt = after_tax_cod

    # ── 3. Capital structure weights ─────────────────────────────────────────
    market_cap = fd.market_cap or 0.0
    total_debt = fd.total_debt or 0.0
    total_capital = market_cap + total_debt

    if total_capital > 0:
        result.equity_weight = market_cap / total_capital
        result.debt_weight = total_debt / total_capital
    else:
        result.equity_weight = 1.0
        result.debt_weight = 0.0
        warnings.append(
            "Cannot determine capital structure — assuming 100% equity financing"
        )

    # ── 4. WACC ──────────────────────────────────────────────────────────────
    wacc = (result.equity_weight * cost_of_equity) + (result.debt_weight * after_tax_cod)

    # Sanity check: WACC must exceed terminal growth rate for Gordon Growth Model
    if wacc <= cfg["terminal_growth_rate"]:
        wacc = cfg["terminal_growth_rate"] + 0.03
        warnings.append(
            f"Computed WACC was at or below terminal growth rate — "
            f"floored to {wacc:.1%} to ensure a valid terminal value"
        )
    result.wacc = wacc

    # ── 5. Base FCF ──────────────────────────────────────────────────────────
    base_fcf = fd.free_cash_flow_ttm
    if base_fcf is None:
        result.is_valid = False
        warnings.append(
            "Free cash flow (TTM) is unavailable — DCF cannot be completed"
        )
        return result
    result.base_fcf = base_fcf

    # ── 6. FCF growth rate ────────────────────────────────────────────────────
    cagr = _compute_fcf_cagr(fd.fcf_history)
    if cagr is not None:
        raw_rate = cagr
        growth_rate = _bound_growth(raw_rate, cfg)
        source = "historical FCF CAGR"
        if growth_rate != raw_rate:
            warnings.append(
                f"Historical FCF CAGR of {raw_rate:.1%} was outside bounds "
                f"[{cfg['min_growth_floor']:.0%}, {cfg['max_growth_cap']:.0%}]; "
                f"capped at {growth_rate:.1%}"
            )
    else:
        growth_rate = _bound_growth(cfg["default_fcf_growth"], cfg)
        source = "default assumption (insufficient FCF history for CAGR)"
        warnings.append(
            f"Using default FCF growth of {growth_rate:.1%} — "
            "fewer than 2 valid historical FCF data points"
        )
    result.fcf_growth_rate = growth_rate

    if base_fcf < 0:
        warnings.append(
            "Base FCF is negative — projected FCFs will be negative in early years; "
            "DCF result should be interpreted with caution"
        )

    # ── 7. Project FCFs and discount ─────────────────────────────────────────
    projected_fcfs = []
    pv_fcfs = []
    fcf = base_fcf

    for yr in range(1, cfg["projection_years"] + 1):
        fcf = fcf * (1 + growth_rate)
        pv = fcf / (1 + wacc) ** yr
        projected_fcfs.append((f"Year {yr}", fcf))
        pv_fcfs.append((f"Year {yr}", pv))

    result.projected_fcfs = projected_fcfs
    result.pv_fcfs = pv_fcfs
    result.total_pv_fcfs = sum(v for _, v in pv_fcfs)

    # ── 8. Terminal value (Gordon Growth Model) ───────────────────────────────
    terminal_fcf = projected_fcfs[-1][1] * (1 + cfg["terminal_growth_rate"])
    terminal_value = terminal_fcf / (wacc - cfg["terminal_growth_rate"])
    pv_terminal = terminal_value / (1 + wacc) ** cfg["projection_years"]

    result.terminal_value = terminal_value
    result.pv_terminal_value = pv_terminal

    # ── 9. Enterprise → equity value per share ────────────────────────────────
    ev_dcf = result.total_pv_fcfs + pv_terminal
    result.enterprise_value_dcf = ev_dcf

    net_debt = fd.net_debt if fd.net_debt is not None else 0.0
    result.net_debt_used = net_debt

    if net_debt != 0.0 and fd.net_debt is None:
        warnings.append(
            "Net debt unavailable — treating as zero (overestimates equity value "
            "for leveraged companies)"
        )

    equity_value = ev_dcf - net_debt
    result.equity_value = equity_value

    shares = fd.shares_outstanding
    if shares is None or shares <= 0:
        result.is_valid = False
        warnings.append(
            "Shares outstanding unavailable — cannot compute per-share intrinsic value"
        )
        return result

    intrinsic = equity_value / shares
    result.intrinsic_value_per_share = intrinsic

    if fd.current_price and fd.current_price > 0:
        result.implied_upside_pct = (intrinsic / fd.current_price - 1) * 100

    return result
