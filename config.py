"""
config.py — Central configuration for the Claude-Powered Valuation Assistant.

Design decisions:
  - API key loaded from environment, never hardcoded (security best practice)
  - claude-opus-4-7 selected: most capable model, best for nuanced financial reasoning
  - DCF defaults follow standard investment-banking practice
  - Risk-free rate ≈ current 10Y US Treasury; ERP = historical average
  - All monetary figures remain in native units (dollars); formatting is the
    formatter's responsibility, not the valuation engine's
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Anthropic ────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL: str = "claude-opus-4-7"

# ── DCF model defaults ───────────────────────────────────────────────────────
# projection_years: 5 is the standard analyst convention; beyond 5 years,
#   terminal value dominates and near-term precision is lost
# terminal_growth_rate: 2.5% ≈ long-run nominal GDP growth (conservative)
# default_wacc: used only when WACC cannot be computed from available data
# tax_rate: 21% US corporate rate; override per company if known
DCF_DEFAULTS: dict = {
    "projection_years": 5,
    "terminal_growth_rate": 0.025,
    "default_wacc": 0.10,
    "default_fcf_growth": 0.05,
    "tax_rate": 0.21,
    "max_growth_cap": 0.35,   # cap unrealistically high historical CAGRs
    "min_growth_floor": -0.10, # floor on negative-growth scenarios
}

# ── CAPM market risk parameters ──────────────────────────────────────────────
# Cost of Equity = Rf + β × ERP
# Rf: 10Y US Treasury yield proxy (update periodically)
# ERP: Damodaran historical ERP estimate for the US market
RISK_FREE_RATE: float = 0.043
EQUITY_RISK_PREMIUM: float = 0.055
DEFAULT_BETA: float = 1.0      # market beta fallback when not available
DEFAULT_COST_OF_DEBT: float = 0.05  # 5% fallback when interest data missing

# ── Output settings ──────────────────────────────────────────────────────────
OUTPUT_DIR: str = "reports"
