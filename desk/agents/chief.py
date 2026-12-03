"""Agent 4 — Chief Strategist (the PM).

Takes every strategist vote, runs the weighted ensemble, resolves conflicts,
and produces *trade tickets* with a full plan: entry reference, ATR stop,
target (R multiple), and sizing input. It never places orders — that is the
Execution Executor's job after Risk passes it. Separation of powers is how
professional desks avoid blowing up.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from desk.agents.strategists import STRATEGISTS
from desk.core.types import Config, Regime, Side, Signal, Ticket


class ChiefStrategist:
    name = "ChiefStrategist"

    def __init__(self, cfg: Config, sentinel, regime_committee, journal, logger):
        self.cfg = cfg
        self.sentinel = sentinel
        self.committee = regime_committee
        self.journal = journal
        self.log = logger.getChild(self.name)
        self.quants = [Q(cfg) for Q in STRATEGISTS]
        self.weights = cfg["strategy"]["weights"]
        assert abs(sum(self.weights.values()) - 1.0) < 1e-6, "ensemble weights must sum to 1"

    # ------------------------------------------------------------- scan ----
    def generate_tickets(self, equity: float, open_positions: dict) -> List[Ticket]:
        posture = self.committee.posture
        if posture is None:
            return []
        bars = self.sentinel.bars
        ctx = {"regime": posture.regime, "spy_df": bars.get("SPY")}

        votes: Dict[str, List[Signal]] = {}
        for sym, df in bars.items():
            if not self.sentinel.liquidity_check(sym):
                self.journal.event(self.name, "skip_illiquid", symbol=sym)
                continue
            for q in self.quants:
                sig = q.vote(sym, df, ctx)
                if sig and sig.signal_type.value in posture.allowed_signals:
                    votes.setdefault(sym, []).append(sig)
                    self.journal.signal(sig)
        for sym, df in bars.items():
            if sym not in votes and not self.sentinel.liquidity_check(sym):
                continue
            for q in self.quants:
                if hasattr(q, "scan"):
                    for sig in q.scan(bars, ctx):
                        if sig.signal_type.value in posture.allowed_signals:
                            votes.setdefault(sig.symbol, []).append(sig)
                            self.journal.signal(sig)

        tickets: List[Ticket] = []
        for sym, sigs in votes.items():
            t = self._compose(sym, sigs, posture, equity, open_positions)
            if t is not None:
                tickets.append(t)
        tickets.sort(key=lambda x: -x.confidence)
        self.log.info("Scan produced %d candidate tickets: %s", len(tickets),
                      [f"{t.symbol}:{t.side.value}@{t.confidence:.2f}" for t in tickets])
        return tickets

    # -------------------------------------------------------- composer -----
    def _compose(self, sym: str, sigs: List[Signal], posture, equity: float,
                 open_positions: dict) -> Optional[Ticket]:
        # Weighted ensemble score. Agreement between uncorrelated systems is
        # what creates conviction; disagreement cancels out (that's a feature).
        score = 0.0
        wsum = 0.0
        reasons = []
        long_w = short_w = 0.0
        for s in sigs:
            w = self.weights.get(s.signal_type.value, 0.0)
            score += w * s.score
            wsum += w
            reasons.append(f"{s.signal_type.value}:{s.reason}")
            if s.score > 0:
                long_w += w
            else:
                short_w += w
        if wsum <= 0:
            return None
        norm = score / max(wsum, 1e-9)          # renormalize over voters present
        side = Side.LONG if norm > 0 else Side.SHORT
        conf = abs(norm)
        if conf < self.cfg["strategy"]["min_composite_score"]:
            return None

        # Conflict guard: if opposing camps are nearly equal weight, skip.
        if min(long_w, short_w) / max(long_w, short_w, 1e-9) > 0.75:
            self.journal.event(self.name, "conflict_skip", symbol=sym,
                               long_w=long_w, short_w=short_w)
            return None

        # Shorts only when the committee allows them.
        if side == Side.SHORT and not posture.allow_shorts:
            return None

        # Don't stack onto an existing same-direction position; flip = close first.
        held = open_positions.get(sym)
        if held:
            held_side = Side(held["side"]) if isinstance(held.get("side"), str) else held["side"]
            if held_side == side:
                return None                       # pyramiding disabled by design
            # opposite signal on a held position => exit ticket handled by Monitor;
            # here we simply do not open the reverse until flat.
            return None

        df = self.sentinel.daily(sym)
        if df is None or len(df) < 30:
            return None
        last = df.iloc[-1]
        price = float(last["close"])
        atr = float(last["atr14"]) if pd.notna(last["atr14"]) else price * 0.015
        if atr <= 0:
            return None

        # --- risk plan: ATR stop + regime-scaled R target -------------------
        stop_mult = self.cfg["risk"]["atr_stop_mult"]
        if posture.regime == Regime.RANGE_VOLATILE:
            stop_mult *= 0.8                      # tighter structure in chop
        if side == Side.LONG:
            stop = round(price - stop_mult * atr, 2)
            rr = self.cfg["risk"]["take_profit_rr"] * (1.15 if posture.regime == Regime.BULL_TREND else 1.0)
            target = round(price + rr * (price - stop), 2)
            # never put initial stop below recent swing low for longs
            swing_low = float(df["low"].tail(10).min())
            stop = max(stop, round(swing_low - 0.25 * atr, 2))
            if stop >= price:
                return None
        else:
            stop = round(price + stop_mult * atr, 2)
            rr = self.cfg["risk"]["take_profit_rr"]
            target = round(price - rr * (stop - price), 2)
            swing_high = float(df["high"].tail(10).max())
            stop = min(stop, round(swing_high + 0.25 * atr, 2))
            if stop <= price:
                return None

        # --- sizing: risk-budget model --------------------------------------
        per_risk = min(self.cfg["portfolio"]["per_trade_risk_pct"],
                       self.cfg["portfolio"]["per_trade_risk_pct_max"])
        # scale conviction 0.55..1.0 -> 0.6..1.0 of budget, then regime mult
        c_scale = 0.6 + 0.4 * min((conf - self.cfg["strategy"]["min_composite_score"])
                                  / (1 - self.cfg["strategy"]["min_composite_score"]), 1.0)
        risk_usd = equity * per_risk * c_scale * posture.size_multiplier
        stop_dist = abs(price - stop)
        qty = int(risk_usd // stop_dist) if stop_dist > 0 else 0
        if qty <= 0:
            return None
        notional = qty * price
        max_notional = equity * self.cfg["portfolio"]["max_position_weight_pct"]
        if notional > max_notional:
            qty = int(max_notional // price)      # cap concentration
        if qty * price < self.cfg["portfolio"]["min_order_notional_usd"]:
            return None

        t = Ticket(symbol=sym, side=side, qty=qty, entry_ref=price, stop=stop,
                   target=target, confidence=round(conf, 3), reasons=reasons,
                   regime=posture.regime,
                   risk_usd=round(abs(price - stop) * qty, 2),
                   order_type_hint="market",
                   tags=[posture.regime.value])
        return t
