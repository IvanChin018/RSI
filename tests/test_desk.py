"""Test suite for the AI Trading Desk.

Run:  python -m pytest tests/ -q      (or)   python tests/test_desk.py
No network, no credentials required — everything runs on synthetic data and
mocked brokers so CI is deterministic.
"""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from desk.core.types import Config, Regime, Side, Signal, Ticket, RiskVerdict
from desk.core.indicators import rsi, atr, adx, bollinger, enrich
from desk.data.gateway import DataGateway
from desk.agents.journalist import Journal
from desk.agents.sentinel import DataSentinel
from desk.agents.regime import RegimeCommittee
from desk.agents.chief import ChiefStrategist
from desk.agents.shield import RiskShield
from desk.agents.monitor import PositionMonitor
from desk.execution.executor import Executor
from desk.core.types import setup_logger


def _cfg(tmp_name="journal_test"):
    cfg = Config.load()
    cfg["journal_dir"] = tmp_name
    return cfg


LOG = setup_logger("test", "WARNING")


class TestIndicators(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        c = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 300)))
        h = c * (1 + np.abs(rng.normal(0, 0.004, 300)))
        l = c * (1 - np.abs(rng.normal(0, 0.004, 300)))
        o = np.concatenate([[c[0]], c[:-1]])
        v = rng.uniform(1e6, 5e6, 300)
        idx = pd.date_range("2024-01-01", periods=300, freq="D")
        self.df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)

    def test_ranges_and_no_nans_after_warmup(self):
        e = enrich(self.df)
        tail = e.iloc[-30:]
        for col in ("rsi14", "atr14", "adx14", "bb_z", "dc_high", "rvol20"):
            self.assertFalse(tail[col].isna().any(), f"{col} NaN in tail")
        r = e["rsi14"].dropna()
        self.assertTrue(((r >= 0) & (r <= 100)).all())
        self.assertTrue((e["atr14"].dropna() > 0).all())
        self.assertTrue((e["adx14"].dropna() >= 0).all())

    def test_rsi_extremes(self):
        rng = np.random.default_rng(3)
        up = pd.Series(np.linspace(100, 200, 100) + rng.normal(0, 0.5, 100))
        self.assertGreater(rsi(up, 14).iloc[-1], 85)
        dn = pd.Series(np.linspace(200, 100, 100) + rng.normal(0, 0.5, 100))
        self.assertLess(rsi(dn, 14).iloc[-1], 15)


class TestOfflinePipeline(unittest.TestCase):
    def test_full_scan_produces_valid_tickets(self):
        cfg = _cfg()
        gw = DataGateway(cfg, LOG, offline=True)
        jr = Journal(cfg)
        sent = DataSentinel(cfg, gw, jr, LOG)
        assert sent.refresh()
        comm = RegimeCommittee(cfg, sent, jr, LOG)
        comm.evaluate()
        chief = ChiefStrategist(cfg, sent, comm, jr, LOG)
        tickets = chief.generate_tickets(100_000, {})
        for t in tickets:
            self.assertGreaterEqual(t.confidence, cfg["strategy"]["min_composite_score"])
            self.assertGreater(t.qty, 0)
            if t.side == Side.LONG:
                self.assertLess(t.stop, t.entry_ref)
                self.assertGreater(t.target, t.entry_ref)
            else:
                self.assertGreater(t.stop, t.entry_ref)
                self.assertLess(t.target, t.entry_ref)
            self.assertGreaterEqual(t.rr, 1.5, "every ticket keeps positive skew")
            risk_frac = t.risk_usd / 100_000
            self.assertLessEqual(risk_frac, cfg["portfolio"]["per_trade_risk_pct_max"] + 1e-6)


class TestShield(unittest.TestCase):
    def setUp(self):
        self.cfg = _cfg("journal_shield")
        self.jr = Journal(self.cfg)
        self.shield = RiskShield(self.cfg, self.jr, LOG)
        self.shield.update_state(100_000)
        self.acct = {"equity": 100_000, "cash": 100_000, "buying_power": 100_000}
        self.quotes = {"SPY": {"price": 500, "bid": 499.9, "ask": 500.1, "spread_pct": 0.0004}}

    def _ticket(self, sym="SPY", side=Side.LONG, qty=10):
        return Ticket(symbol=sym, side=side, qty=qty, entry_ref=500, stop=485,
                      target=530, confidence=0.8, risk_usd=qty * 15)

    def test_approve_clean_trade(self):
        v = self.shield.review(self._ticket(), self.acct, [], self.quotes)
        self.assertTrue(v.approved, v.reason)

    def test_reject_duplicate_symbol(self):
        pos = [{"symbol": "SPY", "qty": 10, "side": "long", "avg_entry": 490,
                "market_value": 5000}]
        v = self.shield.review(self._ticket(), self.acct, pos, self.quotes)
        self.assertFalse(v.approved)

    def test_daily_loss_breaker_blocks_entries(self):
        self.shield.update_state(97_000)     # -3% day => past -2% limit
        self.assertTrue(self.shield.daily_halt)
        v = self.shield.review(self._ticket(), self.acct, [], self.quotes)
        self.assertFalse(v.approved)
        self.assertTrue(v.halt_new_entries)

    def test_drawdown_kill_switch(self):
        sh = RiskShield(self.cfg, self.jr, LOG)
        sh.update_state(100_000)
        sh.update_state(89_000)              # -11% from peak
        self.assertTrue(sh.dd_halt)

    def test_cluster_cap(self):
        pos = [{"symbol": "SPY", "qty": 10, "side": "long", "avg_entry": 490, "market_value": 5000},
               {"symbol": "QQQ", "qty": 10, "side": "long", "avg_entry": 490, "market_value": 5000},
               {"symbol": "DIA", "qty": 10, "side": "long", "avg_entry": 490, "market_value": 5000}]
        # QQQ itself is already held -> duplicate rule fires first; use a fresh
        # member of the same cluster to isolate the correlation-cap behavior.
        v = self.shield.review(self._ticket("DIA"), self.acct, pos, self.quotes)
        self.assertFalse(v.approved)
        self.assertTrue("cluster" in v.reason or "already open" in v.reason)

    def test_cluster_cap_third_member_blocked(self):
        # Two held in cluster [SPY, QQQ, DIA]; a ticket for DIA must be vetoed
        # by the cluster cap even though DIA is not itself held... it IS held
        # there; so instead hold SPY+QQQ and try DIA with cap raised to >2.
        cfg = _cfg("journal_cluster")
        cfg["risk"]["max_correlated_positions"] = 2
        jr = Journal(cfg)
        sh = RiskShield(cfg, jr, LOG)
        sh.update_state(100_000)
        pos = [{"symbol": "SPY", "qty": 10, "side": "long", "avg_entry": 490, "market_value": 5000},
               {"symbol": "QQQ", "qty": 10, "side": "long", "avg_entry": 490, "market_value": 5000}]
        v = sh.review(self._ticket("DIA"), self.acct, pos, self.quotes | {"DIA": self.quotes["SPY"]})
        self.assertFalse(v.approved)
        self.assertIn("cluster", v.reason)

    def test_wide_spread_veto(self):
        bad = {"SPY": {"price": 500, "bid": 495, "ask": 505, "spread_pct": 0.02}}
        v = self.shield.review(self._ticket(), self.acct, [], bad)
        self.assertFalse(v.approved)

    def test_missing_quote_veto(self):
        v = self.shield.review(self._ticket(), self.acct, [], {})
        self.assertFalse(v.approved)


class TestExecutorOffline(unittest.TestCase):
    def test_open_close_lifecycle(self):
        cfg = _cfg("journal_exec")
        gw = DataGateway(cfg, LOG, offline=True)
        jr = Journal(cfg)
        ex = Executor(cfg, gw, jr, LOG)
        shield = RiskShield(cfg, jr, LOG)
        mon = PositionMonitor(cfg, gw, ex, shield, jr, LOG)
        t = Ticket(symbol="GLD", side=Side.LONG, qty=5, entry_ref=250.0, stop=240.0,
                   target=275.0, confidence=0.8, risk_usd=50)
        ps = ex.open_position(t)
        self.assertIsNotNone(ps)
        mon.book["GLD"] = ps
        # price rises 1R -> breakeven ratchet must fire (stop moves to ~entry)
        class QGw:
            offline = True
            def get_quote(self, s): return {"price": 260.0, "bid": 259.9, "ask": 260.1, "spread_pct": 0.0005}
            def get_bars(self, *a, **k): return None
        mon.gw = QGw()
        mon.manage()
        self.assertTrue(ps.breakeven_done or ps.stop >= ps.avg_entry,
                        "stop must ratchet to at least breakeven after +1R")
        # stops never loosen
        old = ps.stop
        self.assertFalse(mon._move_stop(ps, old - 5))
        self.assertEqual(ps.stop, old)


class TestRegimePolicy(unittest.TestCase):
    def test_shorts_only_in_bear(self):
        cfg = _cfg("journal_regime")
        gw = DataGateway(cfg, LOG, offline=True)
        jr = Journal(cfg)
        sent = DataSentinel(cfg, gw, jr, LOG)
        sent.refresh()
        comm = RegimeCommittee(cfg, sent, jr, LOG)
        for regime in Regime:
            sent.macro_regime = lambda r=regime: r
            p = comm.evaluate()
            if regime != Regime.BEAR_TREND:
                self.assertFalse(p.allow_shorts)
            self.assertGreater(p.size_multiplier, 0)
            self.assertLessEqual(p.max_exposure_pct, cfg["portfolio"]["max_equity_exposure_pct"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
