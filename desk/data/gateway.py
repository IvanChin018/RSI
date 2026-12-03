"""Market data gateway (the desk's 'Data & News Sentinel' backend).

Responsibilities
----------------
* Pull daily + intraday bars from Alpaca (paper key works for market data too;
  if only live data keys exist, set them — data endpoints are read-only).
* In-memory TTL cache to respect rate limits.
* Hard failure isolation: any API error returns None and the desk *skips*
  trading rather than acting on stale/absent data (no holes, no guessing).
* Offline mode (`desk.data.offline`) provides synthetic deterministic bars so
  the whole pipeline can be tested end-to-end without credentials.
"""
from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from desk.core.types import Config, now_utc
from desk.core.indicators import enrich

_BARS_CACHE: Dict[str, tuple] = {}     # key -> (ts, DataFrame)
_QUOTES_CACHE: Dict[str, tuple] = {}   # symbol -> (ts, dict)
CACHE_TTL_SEC = 60


class DataGateway:
    def __init__(self, cfg: Config, logger, offline: bool = False):
        self.cfg = cfg
        self.log = logger.getChild("data")
        self.offline = offline
        self._data_client = None
        self._trading_client = None
        self.api_errors = 0
        if not offline:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.trading.client import TradingClient

            key, secret = cfg.api_key, cfg.secret_key
            if not key or not secret:
                raise RuntimeError(
                    "ALPACA_API_KEY / ALPACA_SECRET_KEY missing. "
                    "Copy .env.example to .env and fill in PAPER credentials."
                )
            is_paper = str(cfg.get("environment", "paper")).lower() == "paper"
            self._data_client = StockHistoricalDataClient(key, secret)
            self._trading_client = TradingClient(key, secret, paper=is_paper)
            self.log.info("Alpaca clients initialised (paper=%s)", is_paper)

    # ------------------------------------------------------------ bars -----
    def get_bars(self, symbol: str, timeframe: str, limit: int,
                 use_cache: bool = True) -> Optional[pd.DataFrame]:
        """Return enriched OHLCV DataFrame indexed by UTC timestamp, or None."""
        key = f"{symbol}:{timeframe}:{limit}"
        if use_cache:
            hit = _BARS_CACHE.get(key)
            if hit and (time.time() - hit[0]) < CACHE_TTL_SEC:
                return hit[1]
        if self.offline:
            df = self._synthetic_bars(symbol, timeframe, limit)
        else:
            try:
                from alpaca.data.requests import StockBarsRequest
                from alpaca.data.timeframe import TimeFrame

                is_intraday = "min" in timeframe.lower()
                tf = TimeFrame(5, TimeFrame.Unit.MINUTE) if is_intraday else TimeFrame.Day
                approx_days = limit * (1.6 if not is_intraday else 0.02)
                start = now_utc() - timedelta(days=int(math.ceil(approx_days)) + 5)
                req = StockBarsRequest(symbol_or_symbols=symbol, timeframe=tf,
                                       start=start, limit=limit, feed="iex")
                resp = self._data_client.get_stock_bars(req)
                df = resp.df
                if df is None or df.empty or symbol not in df.index.get_level_values(0):
                    self.log.warning("No bars returned for %s/%s", symbol, timeframe)
                    return None
                df = df.reset_index(level=0, drop=True)
                df = df[["open", "high", "low", "close", "volume"]].astype(float)
            except Exception as exc:  # noqa: BLE001 — isolate all API faults
                self.api_errors += 1
                self.log.error("Bar fetch failed %s/%s: %s", symbol, timeframe, exc)
                return None
        df = enrich(df)
        _BARS_CACHE[key] = (time.time(), df)
        return df

    # ---------------------------------------------------------- quotes -----
    def get_quote(self, symbol: str) -> Optional[dict]:
        """Latest quote: {price, bid, ask, spread_pct}. None on failure."""
        hit = _QUOTES_CACHE.get(symbol)
        if hit and (time.time() - hit[0]) < CACHE_TTL_SEC:
            return hit[1]
        if self.offline:
            bars = self.get_bars(symbol, self.cfg["timeframe_daily"], 5, use_cache=True)
            if bars is None:
                return None
            last = float(bars["close"].iloc[-1])
            q = {"price": last, "bid": last * 0.9999, "ask": last * 1.0001,
                 "spread_pct": 0.0002}
        else:
            try:
                from alpaca.data.requests import StockQuoteRequest
                resp = self._data_client.get_stock_latest_quote(
                    StockQuoteRequest(symbol_or_symbols=[symbol]))
                qt = resp[symbol]
                bid, ask = float(qt.bid_price), float(qt.ask_price)
                price = (bid + ask) / 2 if bid > 0 and ask > 0 else float(qt.latest_trade_price or 0)
                if price <= 0:
                    return None
                q = {"price": price, "bid": bid, "ask": ask,
                     "spread_pct": (ask - bid) / price if price else 1.0}
            except Exception as exc:  # noqa: BLE001
                self.api_errors += 1
                self.log.error("Quote fetch failed %s: %s", symbol, exc)
                return None
        _QUOTES_CACHE[symbol] = (time.time(), q)
        return q

    # --------------------------------------------------------- account -----
    def account_snapshot(self) -> dict:
        if self.offline:
            return {"equity": 100_000.0, "cash": 100_000.0,
                    "buying_power": 100_000.0, "paper": True, "positions": []}
        acct = self._trading_client.get_account()
        return {
            "equity": float(acct.equity),
            "cash": float(acct.cash),
            "buying_power": float(acct.buying_power),
            "paper": bool(getattr(acct, "paper", True)),
        }

    def open_positions(self) -> List[dict]:
        if self.offline:
            return []
        out = []
        for p in self._trading_client.get_open_positions():
            out.append({
                "symbol": p.symbol,
                "qty": float(p.qty),
                "side": "long" if float(p.qty) > 0 else "short",
                "avg_entry": float(p.avg_entry_price),
                "market_value": float(p.market_value),
                "unrealized_pl": float(p.unrealized_pl),
                "unrealized_plpc": float(p.unrealized_plpc or 0),
            })
        return out

    def clock(self) -> dict:
        if self.offline:
            return {"is_open": True, "next_open": "", "next_close": ""}
        c = self._trading_client.get_clock()
        return {"is_open": bool(c.is_open),
                "next_open": str(c.next_open), "next_close": str(c.next_close)}

    def calendar_today(self) -> bool:
        """True if US equity market has a session today."""
        if self.offline:
            return True
        try:
            from alpaca.trading.requests import GetCalendarRequest
            today = datetime.now(timezone.utc).date()
            cal = self._trading_client.get_calendar(
                GetCalendarRequest(start=today, end=today))
            return len(cal) > 0
        except Exception as exc:  # noqa: BLE001
            self.log.error("Calendar check failed: %s — assuming closed (safe)", exc)
            return False

    # ------------------------------------------------------- offline -------
    @staticmethod
    def _synthetic_bars(symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        """Deterministic GBM-ish series per symbol so tests/reviews are reproducible."""
        rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
        scale = 0.009 if timeframe.lower().startswith("5min") else 0.011
        base = {"SPY": 580, "QQQ": 490, "IWM": 220, "DIA": 420,
                "XLF": 52, "XLE": 92, "GLD": 265, "TLT": 95}.get(symbol, 100)
        drift = rng.uniform(-0.0004, 0.0009)
        n = limit
        rets = rng.normal(drift, scale, n)
        # inject one regime shift mid-sample to exercise trend/MR logic
        split = n // 2
        rets[split:] += rng.uniform(-0.002, 0.003)
        close = base * np.exp(np.cumsum(rets))
        high = close * (1 + np.abs(rng.normal(0, scale / 2, n)))
        low = close * (1 - np.abs(rng.normal(0, scale / 2, n)))
        open_ = np.concatenate([[close[0]], close[:-1]]) * (1 + rng.normal(0, scale / 4, n))
        vol = rng.uniform(2e6, 9e6, n) * (1 + np.abs(rets) * 40)
        step = timedelta(minutes=5) if timeframe.lower().startswith("5min") else timedelta(days=1)
        idx = pd.date_range(end=now_utc().replace(second=0, microsecond=0),
                            periods=n, freq=step)
        return pd.DataFrame({"open": open_, "high": np.maximum.reduce([open_, high, low, close]),
                             "low": np.minimum.reduce([open_, high, low, close]),
                             "close": close, "volume": vol}, index=idx)
