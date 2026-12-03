"""Agent 2 — Regime Committee.

Decides the market's *state* and translates it into a posture: which
strategists are allowed to speak, how big they may bet, and whether shorts
are permitted at all. A trading desk without a regime filter is a donation
machine. This committee prevents that.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from desk.core.types import Config, Regime, SignalType


@dataclass
class Posture:
    regime: Regime
    size_multiplier: float          # scales every position size
    allowed_signals: List[str] = field(default_factory=list)
    allow_shorts: bool = False
    max_exposure_pct: float = 0.85
    note: str = ""


# Which systems have edge in which regime (decades of ETF behavior):
_REGIME_POLICY = {
    Regime.BULL_TREND: dict(
        size=1.00,
        allowed=[SignalType.TREND, SignalType.BREAKOUT, SignalType.MOMENTUM,
                 SignalType.MEANREV],
        shorts=False, exposure=0.85,
        note="Risk-on: press trend & breakout longs, rotation leaders."),
    Regime.LOW_VOL_GRIND: dict(
        size=0.80,
        allowed=[SignalType.TREND, SignalType.MOMENTUM, SignalType.MEANREV],
        shorts=False, exposure=0.70,
        note="Quiet drift: momentum works but tails are fat when vol returns; smaller size."),
    Regime.RANGE_VOLATILE: dict(
        size=0.55,
        allowed=[SignalType.MEANREV, SignalType.VOLREGIME],
        shorts=False, exposure=0.45,
        note="Chop: fade extremes only, half size, no breakout chasing (false-signal farm)."),
    Regime.BEAR_TREND: dict(
        size=0.45,
        allowed=[SignalType.TREND, SignalType.VOLREGIME],
        shorts=True, exposure=0.35,
        note="Risk-off: defensive. Trend-shorts on breaks of structure with tight risk, otherwise cash is a position."),
}


class RegimeCommittee:
    name = "RegimeCommittee"

    def __init__(self, cfg: Config, sentinel, journal, logger):
        self.cfg = cfg
        self.sentinel = sentinel
        self.journal = journal
        self.log = logger.getChild(self.name)
        self.posture: Optional[Posture] = None
        self.history: List[dict] = []

    def evaluate(self) -> Posture:
        regime = self.sentinel.macro_regime()
        breadth = self.sentinel.breadth()
        rs = self.sentinel.relative_strength()
        pol = _REGIME_POLICY[regime]

        # Breadth veto: even in 'bull' prints, if <50% of universe above SMA200
        # we downgrade exposure — narrow leadership kills most long-beta books.
        size_mult = pol["size"]
        exposure = pol["exposure"]
        note = pol["note"]
        if regime == Regime.BULL_TREND and breadth.get("pct200", 1.0) < 0.5:
            size_mult *= 0.7
            exposure = min(exposure, 0.6)
            note += " | downgraded: narrow breadth"

        # Vol escalation guard: SPY realized vol spiking >40% week-over-week
        spy = self.sentinel.daily("SPY")
        if spy is not None and len(spy) > 25:
            v_now = float(spy["rvol20"].iloc[-1])
            v_prev = float(spy["rvol20"].iloc[-5])
            if v_now > v_prev * 1.4:
                size_mult *= 0.6
                note += " | vol spike detected, de-risking"

        posture = Posture(
            regime=regime,
            size_multiplier=round(size_mult, 3),
            allowed_signals=[s.value for s in pol["allowed"]],
            allow_shorts=pol["shorts"],
            max_exposure_pct=exposure,
            note=note,
        )
        self.posture = posture
        rec = {"regime": regime.value, "size_mult": posture.size_multiplier,
               "breadth": breadth, "rs_leader": next(iter(rs), None)}
        self.history.append(rec)
        self.journal.event(self.name, "posture", **{k: str(v) for k, v in vars(posture).items()})
        self.log.info("REGIME=%s size=%.2f shorts=%s exp<=%.0f%% (%s)",
                      regime.value, posture.size_multiplier, posture.allow_shorts,
                      posture.max_exposure_pct * 100, note)
        return posture
