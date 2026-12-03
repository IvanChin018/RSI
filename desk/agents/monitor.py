"""Agent 6 — Position Monitor (trade manager).

Runs every ~20 seconds. Responsibilities:

  * Reconcile the desk's internal book against the broker's real positions.
    If the broker shows a position we don't track -> adopt & protect it.
    If our tracked position vanished (stop/target hit at broker) -> journal it.
  * Chandelier trailing stops: ratchet stop up as price makes new highs.
  * Move to breakeven after +1R of profit (free trade psychology).
  * Time-stop stale trades (opportunity cost is a real cost).
  * Kill-switch enforcement: on drawdown halt, flatten everything.
  * Feed Shield the true remaining risk ($ between mark and stop) for heat math.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

from desk.core.types import Config, PositionState, Side


class PositionMonitor:
    name = "PositionMonitor"

    def __init__(self, cfg: Config, gateway, executor, shield, journal, logger):
        self.cfg = cfg
        self.gw = gateway
        self.ex = executor
        self.shield = shield
        self.journal = journal
        self.log = logger.getChild(self.name)
        self.r = cfg["risk"]
        self.book: Dict[str, PositionState] = {}     # symbol -> state

    # -------------------------------------------------------- reconcile ----
    def reconcile(self, broker_positions: List[dict]) -> None:
        if self.gw.offline:
            return   # offline book is simulated locally; no broker to match
        broker_syms = {p["symbol"]: p for p in broker_positions}
        # 1) Positions closed at broker (our bracket stop/target fired).
        for sym in list(self.book.keys()):
            if sym not in broker_syms:
                ps = self.book.pop(sym)
                q = self.gw.get_quote(sym)
                exit_px = q["price"] if q else ps.stop
                pnl = (exit_px - ps.avg_entry) * ps.qty * (1 if ps.side == Side.LONG else -1)
                reason = "bracket_stop_or_target_hit"
                self.journal.trade_closed(sym, ps.side.value, ps.qty, ps.avg_entry,
                                          exit_px, reason, round(pnl, 2))
                self.log.info("BROKER-FIRED %s x%d @~%.2f PnL $%.2f (%s)",
                              sym, ps.qty, exit_px, pnl, reason)
                self.journal.event(self.name, "broker_exit_detected", symbol=sym,
                                   pnl=f"{pnl:.2f}")
        # 2) Broker positions we don't manage (manual/legacy) -> adopt defensively.
        for sym, p in broker_syms.items():
            if sym not in self.book and abs(p["qty"]) > 0:
                side = Side.LONG if p["qty"] > 0 else Side.SHORT
                entry = p["avg_entry"]
                atr_est = entry * 0.02
                stop = entry - self.r["atr_stop_mult"] * atr_est if side == Side.LONG \
                    else entry + self.r["atr_stop_mult"] * atr_est
                ps = PositionState(symbol=sym, side=side, qty=int(abs(p["qty"])),
                                   avg_entry=entry, stop=round(stop, 2),
                                   target=round(entry + (entry - stop) * self.r["take_profit_rr"], 2)
                                   if side == Side.LONG else
                                   round(entry - (stop - entry) * self.r["take_profit_rr"], 2),
                                   initial_stop=round(stop, 2), atr_at_entry=atr_est,
                                   opened_at=datetime.now(timezone.utc).isoformat(),
                                   peak_price=entry, trough_price=entry,
                                   last_action="adopted")
                self.book[sym] = ps
                self.log.warning("ADOPTED unmanaged position %s — attaching protection", sym)
                ok = self.ex.replace_bracket(ps, ps.stop, ps.target)
                if not ok:
                    self.ex.close_position(ps, "adopt_failed_to_protect")
                    self.book.pop(sym, None)

    # ------------------------------------------------------------ manage ---
    def manage(self, regime=None) -> None:
        # Kill switch takes absolute priority.
        if self.shield.dd_halt and self.book:
            for sym in list(self.book.keys()):
                ps = self.book.pop(sym)
                self.ex.close_position(ps, "kill_switch_drawdown")
            return

        for sym, ps in list(self.book.items()):
            q = self.gw.get_quote(sym)
            if q is None:
                self.log.warning("No quote for %s — skipping this cycle (never act blind)", sym)
                continue
            px = q["price"]
            bars = self.gw.get_bars(sym, self.cfg["timeframe_daily"], 100)
            atr_now = float(bars["atr14"].iloc[-1]) if bars is not None and len(bars) else ps.atr_at_entry

            # Track extremes for chandelier logic
            if ps.side == Side.LONG:
                ps.peak_price = max(ps.peak_price, px)
            else:
                ps.trough_price = min(ps.trough_price or px, px)

            R = abs(ps.avg_entry - ps.initial_stop) or 1e-9
            move = (px - ps.avg_entry) if ps.side == Side.LONG else (ps.avg_entry - px)
            r_gain = move / R

            # --- 1. Breakeven after +1R --------------------------------------
            if not ps.breakeven_done and r_gain >= 1.0:
                new_stop = round(ps.avg_entry + (0.05 * R if ps.side == Side.LONG
                                                 else -0.05 * R), 2)
                if self._move_stop(ps, new_stop):
                    ps.breakeven_done = True
                    self.journal.event(self.name, "breakeven", symbol=sym,
                                       stop=f"{new_stop}")
                    continue  # order replaced; next cycle handles trailing

            # --- 2. Chandelier trail after +1.5R ------------------------------
            if ps.breakeven_done and r_gain >= 1.5:
                if ps.side == Side.LONG:
                    trail = ps.peak_price - self.r["trail_atr_mult"] * atr_now
                    new_stop = max(ps.stop, round(trail, 2))
                else:
                    trail = ps.trough_price + self.r["trail_atr_mult"] * atr_now
                    new_stop = min(ps.stop, round(trail, 2))
                if (ps.side == Side.LONG and new_stop > ps.stop + 0.01) or \
                   (ps.side == Side.SHORT and new_stop < ps.stop - 0.01):
                    if self._move_stop(ps, new_stop):
                        self.journal.event(self.name, "trail", symbol=sym,
                                           stop=f"{new_stop}", gainR=f"{r_gain:.2f}")
                    continue

            # --- 3. Time stop ---------------------------------------------------
            try:
                age_days = (datetime.now(timezone.utc) -
                            datetime.fromisoformat(ps.opened_at)).days
            except ValueError:
                age_days = 0
            if age_days >= self.r["time_stop_days"] and r_gain < 0.5:
                self.book.pop(sym)
                self.ex.close_position(ps, f"time_stop_{age_days}d_r{r_gain:.2f}")
                continue

            # --- 4. Publish remaining risk for Shield heat math ---------------
            dist = abs(px - ps.stop)
            ps.last_action = f"mark={px:.2f} stop={ps.stop:.2f} R={r_gain:.2f}"
            self._inject_heat(sym, dist * ps.qty)

    def check_reversals(self, votes_by_symbol: Dict[str, float]) -> None:
        """Called each scan with the Chief's composite score per symbol.
        Exit managed positions whose ensemble flipped strongly against them."""
        for sym, score in votes_by_symbol.items():
            ps = self.book.get(sym)
            if not ps:
                continue
            against = (score < -0.35 and ps.side == Side.LONG) or \
                      (score > 0.35 and ps.side == Side.SHORT)
            if against:
                self.book.pop(sym)
                self.shield_open_risk = getattr(self, "shield_open_risk", {})
                self.shield_open_risk.pop(sym, None)
                self.ex.close_position(ps, f"ensemble_reversal(score={score:.2f})")
                self.journal.event(self.name, "reversal_exit", symbol=sym,
                                   score=f"{score:.2f}")

    def _move_stop(self, ps: PositionState, new_stop: float) -> bool:
        if (ps.side == Side.LONG and new_stop <= ps.stop) or \
           (ps.side == Side.SHORT and new_stop >= ps.stop):
            return False   # stops only ratchet toward profit — never loosened
        ok = self.ex.replace_bracket(ps, new_stop, ps.target)
        return ok

    def _inject_heat(self, sym: str, usd: float) -> None:
        """Shield reads open risk via this hook when computing heat."""
        self.shield_open_risk = getattr(self, "shield_open_risk", {})
        self.shield_open_risk[sym] = usd

    # Expose current open-risk map to orchestrator → Shield
    def open_risk_map(self) -> Dict[str, float]:
        return getattr(self, "shield_open_risk", {})
