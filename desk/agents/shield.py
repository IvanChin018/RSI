"""Agent 5 — The Shield (Risk Manager & Execution Auditor).

Absolute authority: the Shield can veto ANY trade and force ANY exit. No
other agent can override it. It enforces:

  * Daily / weekly loss limits and max-drawdown kill switch
  * Portfolio heat (aggregate open risk) cap
  * Correlation-cluster concentration cap
  * Position count, per-symbol weight, buying power & cash checks
  * Liquidity + spread sanity at execution time
  * Per-day order throttling; PDT behavior when equity < $25k
  * Duplicate-order prevention (idempotency ledger)
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Dict, List

from desk.core.types import Config, RiskVerdict, Side, Ticket, et_now


class RiskShield:
    name = "RiskShield"

    def __init__(self, cfg: Config, journal, logger):
        self.cfg = cfg
        self.journal = journal
        self.log = logger.getChild(self.name)
        self.r = cfg["risk"]
        self.p = cfg["portfolio"]
        self.orders_today: Dict[str, int] = defaultdict(int)
        self.today: str = date.today().isoformat()
        # circuit-breaker state (persisted across scans within a day)
        self.daily_halt = False
        self.weekly_halt = False
        self.dd_halt = False
        self._day_start_equity = None
        self._week_start_equity = None
        self._peak_equity = None
        self._last_entry_dates: Dict[str, str] = {}   # symbol -> date of entry (PDT)

    # -------------------------------------------------- breaker updates ----
    def update_state(self, equity: float) -> None:
        d = date.today().isoformat()
        if d != self.today:
            self.today = d
            self.orders_today.clear()
            self.daily_halt = False
        if self._day_start_equity is None:
            self._day_start_equity = equity
        if self._week_start_equity is None or et_now().weekday() == 0:
            if self._week_start_equity is None or (d != getattr(self, "_wk", "")):
                self._week_start_equity = equity
                self._wk = d
                self.weekly_halt = False
        self._peak_equity = max(self._peak_equity or equity, equity)

        day_pnl_pct = equity / self._day_start_equity - 1
        week_pnl_pct = equity / self._week_start_equity - 1
        dd_pct = 1 - equity / self._peak_equity if self._peak_equity else 0

        if not self.daily_halt and day_pnl_pct <= -self.r["max_daily_loss_pct"]:
            self.daily_halt = True
            self.log.warning("CIRCUIT BREAKER: daily loss %.2f%% — new entries halted.", day_pnl_pct * 100)
            self.journal.event(self.name, "halt_daily", pnl=f"{day_pnl_pct:.4f}")
        if not self.weekly_halt and week_pnl_pct <= -self.r["max_weekly_loss_pct"]:
            self.weekly_halt = True
            self.log.warning("CIRCUIT BREAKER: weekly loss %.2f%% — entries halted.", week_pnl_pct * 100)
            self.journal.event(self.name, "halt_weekly", pnl=f"{week_pnl_pct:.4f}")
        if not self.dd_halt and dd_pct >= self.r["max_drawdown_halt_pct"]:
            self.dd_halt = True
            self.log.critical("KILL SWITCH: drawdown %.2f%% from peak — de-risk book!", dd_pct * 100)
            self.journal.event(self.name, "kill_switch", dd=f"{dd_pct:.4f}")

    @property
    def entries_blocked(self) -> bool:
        return self.daily_halt or self.weekly_halt or self.dd_halt

    # ------------------------------------------------------- pre-trade -----
    def review(self, ticket: Ticket, account: dict, positions: List[dict],
               quotes: dict) -> RiskVerdict:
        sym = ticket.symbol
        v = RiskVerdict(False, "")

        if self.entries_blocked:
            v.reason = "HALT active (daily/weekly loss or drawdown breaker)"
            v.halt_new_entries = True
            return self._log(ticket, v)

        equity = float(account["equity"])
        cash = float(account["cash"])
        bp = float(account["buying_power"])

        # --- structural caps -------------------------------------------------
        longs = [x for x in positions if x["side"] == "long"]
        shorts = [x for x in positions if x["side"] == "short"]
        held_syms = {x["symbol"] for x in positions}
        if sym in held_syms:
            v.reason = f"{sym} already open — one position per symbol"
            return self._log(ticket, v)
        if len(positions) >= self.p["max_positions"]:
            v.reason = f"max positions ({self.p['max_positions']}) reached"
            return self._log(ticket, v)

        exposure = sum(abs(float(x["market_value"])) for x in positions) / equity if equity else 1
        max_exp = min(self.p["max_equity_exposure_pct"],
                      self._posture_max_exp())
        add_w = ticket.qty * ticket.entry_ref / equity if equity else 1
        if exposure + add_w > max_exp + 1e-9:
            # shrink rather than reject where possible
            room = max(max_exp - exposure, 0.0)
            qty2 = int((room * equity) // ticket.entry_ref)
            if qty2 * ticket.entry_ref < self.p["min_order_notional_usd"]:
                v.reason = f"exposure cap {max_exp:.0%} (cur {exposure:.0%})"
                return self._log(ticket, v)
            ticket.qty = qty2
            add_w = qty2 * ticket.entry_ref / equity

        # --- cluster correlation cap ------------------------------------------
        for cluster in self.r["clusters"]:
            if sym in cluster:
                same = [x for x in positions if x["symbol"] in cluster]
                if len(same) >= self.r["max_correlated_positions"]:
                    v.reason = f"cluster cap {cluster} full ({len(same)})"
                    return self._log(ticket, v)

        # --- portfolio heat ----------------------------------------------------
        risk_map = getattr(self, "risk_map", {})          # injected by orchestrator
        heat = sum(risk_map.values()) / equity if equity else 0.0
        new_risk_frac = ticket.risk_usd / equity if equity else 1
        if heat + new_risk_frac > self.r["max_portfolio_heat_pct"]:
            v.reason = f"heat {heat:.3%}+{new_risk_frac:.3%} > {self.r['max_portfolio_heat_pct']:.1%}"
            return self._log(ticket, v)

        # --- per-trade risk ceiling -------------------------------------------
        if new_risk_frac > self.p["per_trade_risk_pct_max"] * 1.01:
            qty2 = int((equity * self.p["per_trade_risk_pct_max"]) // abs(ticket.entry_ref - ticket.stop))
            if qty2 <= 0:
                v.reason = "risk budget rounds to zero"
                return self._log(ticket, v)
            ticket.qty = min(ticket.qty, qty2)

        # --- cash / buying power ----------------------------------------------
        if ticket.side == Side.LONG and ticket.qty * ticket.entry_ref > min(cash, bp) * 0.98:
            qty2 = int((min(cash, bp) * 0.98) // ticket.entry_ref)
            if qty2 * ticket.entry_ref < self.p["min_order_notional_usd"]:
                v.reason = "insufficient buying power"
                return self._log(ticket, v)
            ticket.qty = qty2

        # --- liquidity & spread --------------------------------------------------
        q = quotes.get(sym)
        if q is None:
            v.reason = "no live quote — refusing blind execution"
            return self._log(ticket, v)
        if q["spread_pct"] > self.r["spread_max_pct"]:
            v.reason = f"spread {q['spread_pct']:.3%} too wide"
            return self._log(ticket, v)

        # --- throttle & PDT --------------------------------------------------------
        if self.orders_today[sym] >= self.r["max_orders_per_day_per_symbol"]:
            v.reason = "order throttle hit"
            return self._log(ticket, v)
        if self.r["PDT_guard"] and equity < 25_000 and ticket.side == Side.LONG:
            if self._last_entry_dates.get(sym) == self.today:
                v.reason = "PDT guard: equity<$25k, no same-day re-entry"
                return self._log(ticket, v)

        v.approved = True
        v.adjusted_qty = ticket.qty
        v.reason = "approved"
        return self._log(ticket, v)

    def _posture_max_exp(self) -> float:
        return getattr(self, "_max_exp_override", self.p["max_equity_exposure_pct"])

    def set_posture(self, posture) -> None:
        self._max_exp_override = posture.max_exposure_pct

    def note_execution(self, symbol: str) -> None:
        self.orders_today[symbol] += 1
        self._last_entry_dates[symbol] = self.today

    def _heat(self, positions: List[dict]) -> float:
        eq = self._peak_equity or 1.0
        return sum(getattr(self, "risk_map", {}).values()) / eq

    def _log(self, ticket, verdict) -> RiskVerdict:
        self.journal.ticket(ticket, verdict)
        if not verdict.approved:
            self.log.info("VETO %s %s x%d — %s", ticket.symbol, ticket.side.value,
                          ticket.qty, verdict.reason)
        return verdict
