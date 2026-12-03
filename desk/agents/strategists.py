"""Agent 3 — Strategist Unit: five specialist quants, one brain per edge.

Each strategist returns a vote in [-1, +1] per symbol (sign = direction,
magnitude = conviction). They are deliberately uncorrelated systems so the
ensemble is greater than any single one:

  1. TrendFollower   — MA ribbon + ADX + MACD persistence (daily)
  2. MeanReverter    — Bollinger z-score + RSI fade of stretch (daily)
  3. MomentumRotator — cross-sectional relative strength ranking
  4. BreakoutHunter  — Donchian breakouts with volume confirmation
  5. VolRegimeTrader — volatility compression expansion + defensive rotation
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from desk.core.types import Config, Regime, Side, Signal, SignalType
from desk.core.indicators import slope_pct_per_bar


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


class BaseStrategist:
    stype: SignalType

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def vote(self, symbol: str, df: pd.DataFrame, ctx: dict) -> Optional[Signal]:
        raise NotImplementedError

    def _mk(self, symbol, df, score, reason) -> Optional[Signal]:
        if abs(score) < 0.15 or len(df) == 0:
            return None
        last = df.iloc[-1]
        atr = float(last["atr14"]) if pd.notna(last["atr14"]) else 0.0
        price = float(last["close"])
        side = Side.LONG if score > 0 else Side.SHORT
        return Signal(self.stype, symbol, side, round(_clamp(score), 3),
                      reason, atr, price)


# --------------------------------------------------------------------------- #
class TrendFollower(BaseStrategist):
    """Classic daily trend capture: only fight the tape when the tape agrees."""
    stype = SignalType.TREND

    def vote(self, symbol, df, ctx) -> Optional[Signal]:
        if len(df) < 210:
            return None
        r = df.iloc[-1]
        c = float(r["close"])
        checks = {
            "c>sma20": c > r["sma20"],
            "c>sma50": c > r["sma50"],
            "c>sma200": c > r["sma200"],
            "sma20>sma50": r["sma20"] > r["sma50"],
            "sma50>sma200": r["sma50"] > r["sma200"],
            "macd_hist>0": r["macd_hist"] > 0,
            "plus_di>minus_di": r["plus_di"] > r["minus_di"],
        }
        bull = sum(checks.values()) / len(checks)          # 0..1
        bear_map = {k: not v for k, v in checks.items()}
        bear = sum(bear_map.values()) / len(bear_map)
        adx = float(r["adx14"]) if pd.notna(r["adx14"]) else 0.0
        if adx < self.cfg["strategy"]["adx_trend_min"]:
            return None                                     # no trend, no trade
        strength = (adx - 20) / 30.0                        # 20->0, 50->1
        score = (bull - bear) * (0.6 + 0.4 * _clamp(strength, 0, 1))
        # fresh golden-cross bonus / death-cross penalty
        if len(df) > 5 and df["sma50"].iloc[-5] <= df["sma200"].iloc[-5] and r["sma50"] > r["sma200"]:
            score = _clamp(score + 0.25)
        why = ",".join(k for k, v in checks.items() if v) if score > 0 else \
              ",".join(k for k, v in bear_map.items() if v)
        return self._mk(symbol, df, score, f"trend[{why}] adx={adx:.0f}")


# --------------------------------------------------------------------------- #
class MeanReverter(BaseStrategist):
    """Fade statistically stretched daily closes back to the 20-day mean."""
    stype = SignalType.MEANREV

    def vote(self, symbol, df, ctx) -> Optional[Signal]:
        if len(df) < 60:
            return None
        r = df.iloc[-1]
        z = float(r["bb_z"]) if pd.notna(r["bb_z"]) else 0.0
        rsi_ = float(r["rsi14"]) if pd.notna(r["rsi14"]) else 50.0
        thr = self.cfg["strategy"]["bb_zscore_entry"]       # e.g. -1.6
        regime = ctx.get("regime")
        # Only fade INTO an uptrend's pullbacks (buy dips above SMA200); never
        # catch falling knives in confirmed downtrends.
        if z <= thr and rsi_ <= self.cfg["strategy"]["rsi_oversold"]:
            if regime == Regime.BEAR_TREND and float(r["close"]) < float(r["sma200"]):
                return None
            conf = _clamp((abs(z) - abs(thr)) / 1.2 + (self.cfg["strategy"]["rsi_oversold"] - rsi_) / 30)
            return self._mk(symbol, df, conf, f"MR dip: z={z:.2f} rsi={rsi_:.0f}")
        if z >= -thr and rsi_ >= self.cfg["strategy"]["rsi_overbought"]:
            conf = _clamp((z - abs(thr)) / 1.2 + (rsi_ - self.cfg["strategy"]["rsi_overbought"]) / 30)
            return self._mk(symbol, df, -conf, f"MR fade: z={z:.2f} rsi={rsi_:.0f}")
        return None


# --------------------------------------------------------------------------- #
class MomentumRotator(BaseStrategist):
    """Cross-sectional: own the leaders, avoid the laggards. RS over 60 bars."""
    stype = SignalType.MOMENTUM

    def scan(self, bars: dict, ctx: dict) -> List[Signal]:
        scores = {}
        for sym, df in bars.items():
            if len(df) < 80:
                continue
            r = df.iloc[-1]
            ret = float(r["roc60"]) if pd.notna(r["roc60"]) else 0.0
            vol = float(r["rvol20"]) if pd.notna(r["rvol20"]) else 0.2
            trend_ok = float(r["close"]) > float(r["sma50"])
            scores[sym] = (ret / max(vol, 0.05)) if trend_ok else -9.9
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        top_n = self.cfg["strategy"]["rotation_top_n"]
        out: List[Signal] = []
        for rank, (sym, sc) in enumerate(ranked):
            if sym not in bars or sc <= -9.0:
                continue
            if rank < top_n:
                conf = _clamp(0.35 + 0.2 * (top_n - rank) + min(sc / 4.0, 0.3))
                sig = self._mk(sym, bars[sym], conf,
                               f"RS rank #{rank + 1} score={sc:.2f}")
                if sig:
                    out.append(sig)
        return out

    def vote(self, symbol, df, ctx) -> Optional[Signal]:
        return None  # operates cross-sectionally via scan()


# --------------------------------------------------------------------------- #
class BreakoutHunter(BaseStrategist):
    """Donchian-20 breaks confirmed by volume; failed-break risk controlled by ATR stop."""
    stype = SignalType.BREAKOUT

    def vote(self, symbol, df, ctx) -> Optional[Signal]:
        if len(df) < 60:
            return None
        r = df.iloc[-1]
        need_vol = self.cfg["strategy"]["vol_spike_confirm"]
        vr = float(r["vol_ratio"]) if pd.notna(r["vol_ratio"]) else 0.0
        squeeze = float(r["bb_width"]) if pd.notna(r["bb_width"]) else 1.0
        bw_series = df["bb_width"].tail(60)
        bw_low = float(bw_series.min()) if bw_series.notna().any() else squeeze
        compressed = squeeze <= bw_low * 1.6               # was quiet recently
        dc_hi = float(df["dc_high"].iloc[-2])              # channel EXCLUDING today
        dc_lo = float(df["dc_low"].iloc[-2])
        if float(r["close"]) > dc_hi and vr >= need_vol and compressed:
            conf = _clamp(0.4 + min((vr - 1) / 2, 0.3) + 0.15)
            return self._mk(symbol, df, conf, f"BO↑ close>{dc_hi:.2f} volx={vr:.2f}")
        if float(r["close"]) < dc_lo and vr >= need_vol and compressed:
            conf = _clamp(0.4 + min((vr - 1) / 2, 0.3))
            return self._mk(symbol, df, -conf, f"BO↓ close<{dc_lo:.2f} volx={vr:.2f}")
        return None


# --------------------------------------------------------------------------- #
class VolRegimeTrader(BaseStrategist):
    """Posture tuner: boosts defensives (GLD/TLT) in stress, trims in euphoria.
    Also fires long entries on volatility-compression expansions."""
    stype = SignalType.VOLREGIME
    DEFENSIVES = {"GLD", "TLT"}

    def vote(self, symbol, df, ctx) -> Optional[Signal]:
        if len(df) < 60:
            return None
        r = df.iloc[-1]
        regime = ctx.get("regime")
        spy = ctx.get("spy_df")
        if spy is None or len(spy) < 30:
            return None
        spy_rvol = float(spy["rvol20"].iloc[-1]) if pd.notna(spy["rvol20"].iloc[-1]) else 0.2
        stress = spy_rvol >= self.cfg["strategy"]["vix_proxy_levels"]["high"]
        if symbol in self.DEFENSIVES and stress:
            up = float(r["close"]) > float(r["sma20"])
            conf = 0.55 if up else 0.35
            return self._mk(symbol, df, conf, f"hedge bid: SPY rvol={spy_rvol:.2f}")
        if symbol in self.DEFENSIVES and regime == Regime.BULL_TREND and not stress:
            return self._mk(symbol, df, -0.25, f"unwind hedge in risk-on")
        # vol-compression expansion: narrow band then range break
        bw = float(r["bb_width"]) if pd.notna(r["bb_width"]) else 1.0
        rng = df["bb_width"].tail(120)
        pct = float((rng <= bw).mean()) if rng.notna().any() else 0.5
        dc_hi_prev = float(df["dc_high"].iloc[-2])
        if pct < 0.15 and float(r["close"]) > dc_hi_prev:
            return self._mk(symbol, df, 0.45, f"squeeze release bw_pctl={pct:.2f}")
        return None


# --------------------------------------------------------------------------- #
STRATEGISTS = [TrendFollower, MeanReverter, MomentumRotator, BreakoutHunter, VolRegimeTrader]
