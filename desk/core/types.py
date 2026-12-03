"""AI Trading Desk — core types, config loader and logging."""
from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ----------------------------------------------------------------------------
# .env loader (no external dependency)
# ----------------------------------------------------------------------------
def load_dotenv(path: str = os.path.join(ROOT, ".env")) -> None:
    if not os.path.exists(path):
        return
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


# ----------------------------------------------------------------------------
# Enums & data classes
# ----------------------------------------------------------------------------
class Side(str, Enum):
    LONG = "long"
    SHORT = "short"


class SignalType(str, Enum):
    TREND = "trend_following"
    MEANREV = "mean_reversion"
    MOMENTUM = "momentum_rotation"
    BREAKOUT = "breakout"
    VOLREGIME = "volatility_regime"


class Regime(str, Enum):
    BULL_TREND = "bull_trend"          # risk-on, trend longs favored
    BEAR_TREND = "bear_trend"          # risk-off, defensive posture
    RANGE_VOLATILE = "range_volatile"  # chop, mean reversion favored, smaller size
    LOW_VOL_GRIND = "low_vol_grind"    # quiet drift, momentum works, tight size


@dataclass
class Signal:
    """A single strategist's vote on one symbol."""
    signal_type: SignalType
    symbol: str
    side: Side
    score: float                      # -1 .. +1  (negative = opposite side)
    reason: str
    atr: float = 0.0                  # daily ATR at signal time (stop math)
    ref_price: float = 0.0


@dataclass
class Ticket:
    """A proposed trade produced by the Chief Strategist after ensemble voting."""
    symbol: str
    side: Side
    qty: int = 0                      # filled by sizer
    entry_ref: float = 0.0
    stop: float = 0.0
    target: float = 0.0
    confidence: float = 0.0           # 0..1 composite
    reasons: list = field(default_factory=list)
    regime: Optional[Regime] = None
    risk_usd: float = 0.0             # $ at risk between entry and stop
    order_type_hint: str = "market"   # market | limit
    tags: list = field(default_factory=list)

    @property
    def rr(self) -> float:
        if self.stop <= 0 or self.entry_ref <= 0:
            return 0.0
        risk = abs(self.entry_ref - self.stop)
        reward = abs(self.target - self.entry_ref)
        return reward / risk if risk > 0 else 0.0


@dataclass
class PositionState:
    """Desk's own bookkeeping of an open position + its management plan."""
    symbol: str
    side: Side
    qty: int
    avg_entry: float
    stop: float
    target: float
    initial_stop: float
    atr_at_entry: float
    opened_at: str                    # ISO date
    ticket_confidence: float = 0.0
    peak_price: float = 0.0           # chandelier trailing high
    trough_price: float = 0.0         # chandelier trailing low
    breakeven_done: bool = False
    bracket_order_id: str = ""        # Alpaca OCO bracket id
    last_action: str = ""


@dataclass
class RiskVerdict:
    approved: bool
    reason: str
    adjusted_qty: int = 0             # Shield may shrink the size
    halt_new_entries: bool = False


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
class Config(dict):
    """Dict with dotted-path access; loads YAML + env keys."""

    @classmethod
    def load(cls, path: str = os.path.join(ROOT, "config.yaml")) -> "Config":
        load_dotenv()
        with open(path) as fh:
            data = yaml.safe_load(fh)
        cfg = cls(data)
        cfg.api_key = os.environ.get("ALPACA_API_KEY", "")
        cfg.secret_key = os.environ.get("ALPACA_SECRET_KEY", "")
        return cfg

    def get_path(self, dotted: str, default=None):
        node = self
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node


# ----------------------------------------------------------------------------
# Logging / time helpers
# ----------------------------------------------------------------------------
def setup_logger(name: str = "desk", level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    log_dir = os.path.join(ROOT, "journal")
    os.makedirs(log_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(log_dir, "desk.log"))
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def et_now() -> datetime:
    """Current US/Eastern time using stdlib zoneinfo (DST-correct)."""
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))
