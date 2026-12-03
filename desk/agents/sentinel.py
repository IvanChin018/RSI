"""Agent 1 — Data & News Sentinel.

The desk's eyes and ears. It never trades; it only answers two questions with
hard evidence: (1) is the data feed healthy, (2) what does the tape/news say
about risk today. If data health fails, the whole desk goes defensive — no
agent is allowed to trade on air.
"""
from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from desk.core.types import Config, Regime


class DataSentinel:
    name = "DataSentinel"

    def __init__(self, cfg: Config, gateway, journal, logger):
        self.cfg = cfg
        self.gw = gateway
        self.journal = journal
        self.log = logger.getChild(self.name)
        self.bars: Dict[str, pd.DataFrame] = {}          # daily enriched bars
        self.intraday: Dict[str, pd.DataFrame] = {}      # 5-min enriched bars
        self.health = {"ok": False, "reason": "not yet polled"}

    # ------------------------------------------------------------ refresh --
    def refresh(self) -> bool:
        """Pull fresh bars for the entire universe. Returns True if healthy."""
        symbols = [u["symbol"] for u in self.cfg["universe"]]
        self.bars, self.intraday = {}, {}
        failures = []
        for sym in symbols:
            daily = self.gw.get_bars(sym, self.cfg["timeframe_daily"],
                                     self.cfg["history_bars_daily"])
            if daily is None or len(daily) < 60:
                failures.append(sym)
                continue
            self.bars[sym] = daily
            intra = self.gw.get_bars(sym, self.cfg["timeframe_intraday"],
                                     self.cfg["history_bars_intraday"])
            if intra is not None and len(intra) >= 48:
                self.intraday[sym] = intra
        min_ok = max(3, len(symbols) // 2)   # need majority of universe alive
        ok = len(self.bars) >= min_ok and self.gw.api_errors < 20
        self.health = {
            "ok": ok,
            "symbols_ready": sorted(self.bars.keys()),
            "failed": failures,
            "api_errors": self.gw.api_errors,
            "reason": "healthy" if ok else f"insufficient data ({len(self.bars)}/{len(symbols)} symbols)",
        }
        self.journal.event(self.name, "health", **{k: str(v) for k, v in self.health.items()})
        if not ok:
            self.log.warning("DATA UNHEALTHY: %s", self.health["reason"])
        return ok

    # --------------------------------------------------------- convenience -
    def daily(self, symbol: str) -> Optional[pd.DataFrame]:
        return self.bars.get(symbol)

    def trend_snapshot(self, symbol: str) -> dict:
        df = self.bars.get(symbol)
        if df is None or len(df) < 210:
            return {}
        last = df.iloc[-1]
        return {
            "close": float(last["close"]),
            "above_sma50": bool(last["close"] > last["sma50"]),
            "above_sma200": bool(last["close"] > last["sma200"]),
            "golden_cross": bool(last["sma50"] > last["sma200"]),
            "adx": float(last["adx14"]),
            "rsi": float(last["rsi14"]),
            "rvol20": float(last["rvol20"]) if pd.notna(last["rvol20"]) else 0.0,
            "atr_pct": float(last["atr_pct"]),
            "dist_sma200": float(last["dist_sma200_pct"]) if pd.notna(last["dist_sma200_pct"]) else 0.0,
        }

    # ------------------------------------------------- market intelligence -
    def macro_regime(self) -> Regime:
        """Regime call from SPY breadth + realized vol (VIX proxy)."""
        spy = self.bars.get("SPY")
        if spy is None or len(spy) < 210:
            return Regime.RANGE_VOLATILE   # unknown => treat as hostile/chop
        last = spy.iloc[-1]
        rvol = float(last["rvol20"]) if pd.notna(last["rvol20"]) else 0.2
        lvl = self.cfg["strategy"]["vix_proxy_levels"]
        above200 = float(last["close"]) > float(last["sma200"])
        golden = float(last["sma50"]) > float(last["sma200"])
        adx = float(last["adx14"]) if pd.notna(last["adx14"]) else 0
        if rvol >= lvl["high"]:
            return Regime.BEAR_TREND if not above200 else Regime.RANGE_VOLATILE
        if above200 and golden and adx >= self.cfg["strategy"]["adx_trend_min"]:
            return Regime.BULL_TREND
        if above200 and rvol < lvl["low"]:
            return Regime.LOW_VOL_GRIND
        if not above200:
            return Regime.BEAR_TREND
        return Regime.RANGE_VOLATILE

    def breadth(self) -> dict:
        """% of universe above key MAs — internal advance/decline gauge."""
        up200 = up50 = tot = 0
        for sym, df in self.bars.items():
            if len(df) < 200:
                continue
            last = df.iloc[-1]
            tot += 1
            up200 += int(float(last["close"]) > float(last["sma200"]))
            up50 += int(float(last["close"]) > float(last["sma50"]))
        return {"above_sma200": up200, "above_sma50": up50, "total": tot,
                "pct200": round(up200 / tot, 2) if tot else 0.0}

    def relative_strength(self, horizon: int = 60) -> Dict[str, float]:
        """Rank symbols by risk-adjusted momentum over `horizon` bars."""
        scores = {}
        for sym, df in self.bars.items():
            if len(df) < horizon + 1:
                continue
            ret = float(df["close"].iloc[-1] / df["close"].iloc[-horizon - 1] - 1)
            vol = float(df["rvol20"].iloc[-1]) if pd.notna(df["rvol20"].iloc[-1]) else 0.2
            scores[sym] = ret / max(vol, 0.05)     # Sharve-like RS
        return dict(sorted(scores.items(), key=lambda kv: -kv[1]))

    def liquidity_check(self, symbol: str) -> bool:
        df = self.bars.get(symbol)
        if df is None or "dollar_vol20" not in df:
            return False
        dv = df["dollar_vol20"].iloc[-1]
        return pd.notna(dv) and float(dv) >= self.cfg["risk"]["min_liquidity_avg_dollar_vol_usd"]
