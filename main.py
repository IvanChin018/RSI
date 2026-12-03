"""AI TRADING DESK — Orchestrator + main loop.

Agent roster (separation of powers, no single point of failure):

  1. DataSentinel      — market data health, trend snapshots, breadth, RS, liquidity
  2. RegimeCommittee   — market state -> trading posture (size/shorts/exposure)
  3. Strategist Unit   — 5 uncorrelated quants voting per symbol
  4. ChiefStrategist   — ensemble composer; builds risk-defined trade tickets
  5. RiskShield        — absolute veto authority; circuit breakers & kill switch
  6. PositionMonitor   — trailing stops, breakeven, time-stops, reconciliation
  7. Executor          — bracket orders on Alpaca paper, idempotent, fail-safe
  8. Journalist        — immutable audit trail + performance analytics

Run:
    python main.py --once           # single full cycle (great for cron/tests)
    python main.py                  # continuous paper-trading loop
    python main.py --offline        # dry-run pipeline with synthetic data
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback

from desk.core.types import Config, Side, setup_logger, et_now
from desk.data.gateway import DataGateway
from desk.agents.journalist import Journal
from desk.agents.sentinel import DataSentinel
from desk.agents.regime import RegimeCommittee
from desk.agents.chief import ChiefStrategist
from desk.agents.shield import RiskShield
from desk.agents.monitor import PositionMonitor
from desk.execution.executor import Executor


class TradingDesk:
    def __init__(self, cfg: Config, offline: bool = False):
        self.cfg = cfg
        self.log = setup_logger("desk", cfg.get("log_level", "INFO"))
        self.journal = Journal(cfg)
        self.gw = DataGateway(cfg, self.log, offline=offline)

        # ---- SAFETY GATE: refuse anything that isn't verified paper ----
        if not offline:
            acct = self.gw.account_snapshot()
            if str(cfg.get("environment", "paper")).lower() != "paper" and not cfg.get("allow_live", False):
                raise SystemExit("Refusing to start: environment!=paper and allow_live=false.")
            if not acct.get("paper", False):
                raise SystemExit("Refusing to start: connected account is NOT a paper account. "
                                 "Use your Alpaca PAPER keys.")
            self.log.info("Safety gate passed: PAPER account confirmed, equity $%.2f",
                          acct["equity"])

        self.sentinel = DataSentinel(cfg, self.gw, self.journal, self.log)
        self.committee = RegimeCommittee(cfg, self.sentinel, self.journal, self.log)
        self.chief = ChiefStrategist(cfg, self.sentinel, self.committee, self.journal, self.log)
        self.shield = RiskShield(cfg, self.journal, self.log)
        self.executor = Executor(cfg, self.gw, self.journal, self.log)
        self.monitor = PositionMonitor(cfg, self.gw, self.executor, self.shield,
                                       self.journal, self.log)

    # ------------------------------------------------------- session -------
    def in_market_hours(self, force: bool = False) -> bool:
        if force:
            return True   # offline pipeline test mode
        if not self.gw.clock()["is_open"]:
            return False
        t = et_now()
        o_ok = (t.hour, t.minute) >= (self.cfg["market_open_hour"], self.cfg["market_open_minute"])
        c_ok = (t.hour, t.minute) < (self.cfg["market_close_hour"], self.cfg["market_close_minute"] + 1)
        return o_ok and c_ok

    def can_enter_new(self, force: bool = False) -> bool:
        if force:
            return True
        t = et_now()
        if t.weekday() >= 5:
            return False
        return t.hour < self.cfg["pre_trade_last_entry_hour"] or \
            (t.hour == self.cfg["pre_trade_last_entry_hour"] and t.minute <= 30)

    # ------------------------------------------------------- one scan ------
    def scan_cycle(self, force: bool = False) -> None:
        self.log.info("=== SCAN CYCLE START ===")
        if not self.sentinel.refresh():
            self.log.warning("Skipping scan: data unhealthy. Desk stays defensive.")
            return
        posture = self.committee.evaluate()
        self.shield.set_posture(posture)

        acct = self.gw.account_snapshot()
        self.shield.update_state(acct["equity"])
        broker_pos = self.gw.open_positions()
        self.monitor.reconcile(broker_pos)

        open_map = {p["symbol"]: p for p in broker_pos}
        tickets = self.chief.generate_tickets(acct["equity"], open_map)

        # Reversal exits based on current ensemble scores
        scores = {}
        for t in tickets:
            scores[t.symbol] = t.confidence * (1 if t.side == Side.LONG else -1)
        self.monitor.check_reversals(scores)

        quotes = {sym: self.gw.get_quote(sym) for sym in
                  {t.symbol for t in tickets} | set(self.monitor.book)}
        # Inject live open-risk map into Shield before approvals
        self.shield.risk_map = self.monitor.open_risk_map()

        executed = 0
        for t in tickets:
            if not self.in_market_hours(force) or not self.can_enter_new(force):
                self.log.info("Outside entry window — ticket %s parked until next session.", t.symbol)
                break
            verdict = self.shield.review(t, acct, broker_pos, quotes)
            if not verdict.approved:
                continue
            ps = self.executor.open_position(t)
            if ps:
                self.monitor.book[t.symbol] = ps
                self.shield.note_execution(t.symbol)
                broker_pos.append({"symbol": t.symbol, "qty": t.qty,
                                   "side": t.side.value, "avg_entry": ps.avg_entry,
                                   "market_value": ps.qty * ps.avg_entry})
                acct_equity_now = self.gw.account_snapshot()["equity"]
                acct.update({"equity": acct_equity_now,
                             "cash": acct["cash"] - t.qty * ps.avg_entry})
                executed += 1
        self.log.info("=== SCAN CYCLE END: %d new positions, book=%s ===",
                      executed, list(self.monitor.book.keys()))

    def manage_cycle(self) -> None:
        try:
            broker_pos = self.gw.open_positions()
            self.monitor.reconcile(broker_pos)
            self.monitor.manage(regime=self.committee.posture)
            acct = self.gw.account_snapshot()
            self.shield.update_state(acct["equity"])
            exposure = sum(abs(p["market_value"]) for p in broker_pos) / max(acct["equity"], 1)
            dd = 0.0
            if self.shield._peak_equity:
                dd = 1 - acct["equity"] / self.shield._peak_equity
            self.journal.equity_mark(acct["equity"], acct["cash"], exposure, dd)
        except Exception:  # noqa: BLE001
            self.log.error("manage_cycle error:\n%s", traceback.format_exc())

    # ------------------------------------------------------- loops ---------
    def run_once(self, force: bool = False) -> None:
        self.scan_cycle(force=force)
        self.manage_cycle()
        self.journal.write_report()

    def run_forever(self) -> None:
        self.log.info("AI Trading Desk online (PAPER). Ctrl+C to stop.")
        last_scan = last_regime = last_report = 0.0
        while True:
            now = time.time()
            try:
                if now - last_regime >= self.cfg["regime_interval_sec"] and self.in_market_hours():
                    if self.sentinel.refresh():
                        self.committee.evaluate()
                    last_regime = now
                if now - last_scan >= self.cfg["scan_interval_sec"] and self.in_market_hours():
                    self.scan_cycle()
                    last_scan = now
                self.manage_cycle()
                if now - last_report >= self.cfg["report_interval_sec"]:
                    path = self.journal.write_report()
                    self.log.info("Performance report -> %s", path)
                    last_report = now
                time.sleep(self.cfg["monitor_interval_sec"])
            except KeyboardInterrupt:
                self.log.info("Operator stop requested. Flattening? NO — leaving brackets in place "
                              "(broker-side stops remain armed). Exiting.")
                break
            except Exception:  # noqa: BLE001
                self.log.error("LOOP FAULT (continuing safely):\n%s", traceback.format_exc())
                time.sleep(30)


def main() -> int:
    ap = argparse.ArgumentParser(description="AI Trading Desk (Alpaca paper)")
    ap.add_argument("--once", action="store_true", help="run a single full cycle and exit")
    ap.add_argument("--offline", action="store_true",
                    help="no credentials needed; synthetic data pipeline test")
    args = ap.parse_args()

    cfg = Config.load()
    desk = TradingDesk(cfg, offline=args.offline)
    if args.once:
        desk.run_once(force=args.offline)   # offline tests bypass the session clock
    else:
        desk.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
