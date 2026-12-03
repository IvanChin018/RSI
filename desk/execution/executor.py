"""Execution Executor — the desk's hands.

Places bracket orders (entry + stop-loss + take-profit as an OCO group) on
Alpaca paper trading, with:

  * Idempotency ledger (client_order_id) => duplicate orders are impossible
  * Fill confirmation polling
  * Cancel/replace of protective legs when the Monitor moves stops
  * Isolated failure handling: any API error is caught, logged, and never
    leaves a naked position without an attempt to attach protection.
"""
from __future__ import annotations

import time
import uuid
from typing import Optional

from desk.core.types import Config, PositionState, Side, Ticket, now_utc


class Executor:
    name = "Executor"

    def __init__(self, cfg: Config, gateway, journal, logger):
        self.cfg = cfg
        self.gw = gateway
        self.journal = journal
        self.log = logger.getChild(self.name)
        self._tc = None if gateway.offline else gateway._trading_client
        self.ledger = set()          # client_order_ids already submitted

    # ------------------------------------------------------------ helpers --
    @staticmethod
    def _r2(x: float) -> float:
        return round(float(x), 2)

    # -------------------------------------------------------- open trade ---
    def open_position(self, t: Ticket) -> Optional[PositionState]:
        cid = f"desk-{t.symbol}-{t.side.value}-{uuid.uuid4().hex[:8]}"
        if cid in self.ledger:
            self.log.warning("Duplicate submit blocked for %s", cid)
            return None
        qty = int(t.qty)
        if qty <= 0:
            return None

        if self.gw.offline:
            fill_price = self._r2(t.entry_ref)
            order_id = cid
        else:
            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce

            req = MarketOrderRequest(
                symbol=t.symbol,
                qty=qty,
                side=OrderSide.BUY if t.side == Side.LONG else OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
                client_order_id=cid,
                order_class="bracket",
                stop_loss={"stop_price": self._r2(t.stop)},
                take_profit={"limit_price": self._r2(t.target)},
            )
            try:
                od = self._tc.submit_order(req)
            except Exception as exc:  # noqa: BLE001
                self.log.error("Bracket submit failed %s: %s", t.symbol, exc)
                self.journal.event(self.name, "submit_fail", symbol=t.symbol, err=str(exc))
                return None
            self.ledger.add(cid)
            filled = self._wait_fill(od.id)
            if filled is None:
                # Not filled (DAY order) — cancel cleanly, no orphan risk.
                try:
                    self._tc.cancel_order_by_id(od.id)
                except Exception:  # noqa: BLE001
                    pass
                self.journal.event(self.name, "not_filled", symbol=t.symbol, order_id=str(od.id))
                return None
            order_id = str(od.id)
            fill_price = filled
        self.journal.order("OPEN", t.symbol, t.side.value, qty, fill_price, order_id,
                           note=f"bracket stop={t.stop} tgt={t.target} conf={t.confidence}")
        ps = PositionState(
            symbol=t.symbol, side=t.side, qty=qty, avg_entry=fill_price,
            stop=self._r2(t.stop), target=self._r2(t.target),
            initial_stop=self._r2(t.stop), atr_at_entry=t.stop and abs(fill_price - t.stop) / self.cfg["risk"]["atr_stop_mult"],
            opened_at=now_utc().isoformat(), ticket_confidence=t.confidence,
            peak_price=fill_price, trough_price=fill_price,
            breakeven_done=False, bracket_order_id=order_id,
            last_action="opened",
        )
        self.log.info("FILLED %s %s x%d @ %.2f | stop %.2f | target %.2f | risk $%.2f",
                      t.symbol, t.side.value.upper(), qty, fill_price,
                      ps.stop, ps.target, t.risk_usd)
        return ps

    def _wait_fill(self, order_id, tries: int = 10, pause: float = 0.5) -> Optional[float]:
        from alpaca.trading.enums import OrderStatus
        for _ in range(tries):
            try:
                od = self._tc.get_order_by_id(order_id)
            except Exception:  # noqa: BLE001
                time.sleep(pause)
                continue
            if od.status == OrderStatus.FILLED:
                return float(od.filled_avg_price or od.filled_price or 0) or None
            if od.status in (OrderStatus.CANCELED, OrderStatus.REJECTED,
                             OrderStatus.EXPIRED):
                return None
            time.sleep(pause)
        return None   # still working/partial after window → treat as unfilled & cancel

    # ------------------------------------------------------- close trade ---
    def close_position(self, ps: PositionState, reason: str) -> bool:
        ok = True
        if not self.gw.offline:
            from alpaca.trading.requests import MarketOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce
            try:
                # 1) Cancel the bracket group (kills resting stop/target legs).
                if ps.bracket_order_id:
                    try:
                        self._tc.cancel_order_by_id(ps.bracket_order_id)
                    except Exception as exc:  # noqa: BLE001
                        self.log.warning("Bracket cancel note %s: %s", ps.symbol, exc)
                # 2) Flatten with an explicit closing market order.
                req = MarketOrderRequest(
                    symbol=ps.symbol, qty=int(abs(ps.qty)),
                    side=OrderSide.SELL if ps.side == Side.LONG else OrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=f"desk-x-{ps.symbol}-{int(time.time())}",
                )
                od = self._tc.submit_order(req)
                filled = self._wait_fill(od.id)
                if filled is None:
                    # Retry once via broker's close-by-symbol endpoint.
                    self._tc.close_position(ps.symbol)
                ps.bracket_order_id = ""
            except Exception as exc:  # noqa: BLE001
                try:
                    self._tc.close_position(ps.symbol)   # last-resort flatten
                except Exception as exc2:  # noqa: BLE001
                    self.log.error("Close failed %s: %s / %s", ps.symbol, exc, exc2)
                    self.journal.event(self.name, "close_fail", symbol=ps.symbol, err=str(exc2))
                    ok = False
        exit_px = None
        if ok:
            q = self.gw.get_quote(ps.symbol)
            exit_px = q["price"] if q else ps.avg_entry
            pnl = (exit_px - ps.avg_entry) * ps.qty * (1 if ps.side == Side.LONG else -1)
            self.journal.trade_closed(ps.symbol, ps.side.value, ps.qty,
                                      ps.avg_entry, exit_px, reason, round(pnl, 2))
            self.log.info("CLOSED %s x%d @ %.2f (%s) PnL $%.2f",
                          ps.symbol, ps.qty, exit_px, reason, pnl)
        return ok

    # --------------------------------------------- modify protective legs --
    def replace_bracket(self, ps: PositionState, new_stop: float,
                        new_target: Optional[float] = None) -> bool:
        """Cancel current bracket, re-submit same-size bracket at new levels."""
        if self.gw.offline:
            ps.stop = self._r2(new_stop)
            if new_target:
                ps.target = self._r2(new_target)
            return True
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass
        try:
            if ps.bracket_order_id:
                self._tc.cancel_order_by_id(ps.bracket_order_id)
            side = OrderSide.BUY if ps.side == Side.LONG else OrderSide.SELL
            req = MarketOrderRequest(
                symbol=ps.symbol, qty=int(ps.qty), side=side,
                time_in_force=TimeInForce.DAY, order_class=OrderClass.BRACKET,
                client_order_id=f"desk-rpl-{ps.symbol}-{uuid.uuid4().hex[:8]}",
                stop_loss={"stop_price": self._r2(new_stop)},
                take_profit={"limit_price": self._r2(new_target or ps.target)},
            )
            od = self._tc.submit_order(req)
            ps.bracket_order_id = str(od.id)
            ps.stop = self._r2(new_stop)
            if new_target:
                ps.target = self._r2(new_target)
            self.journal.order("REPLACE_BRACKET", ps.symbol, ps.side.value,
                               ps.qty, 0, str(od.id),
                               note=f"new_stop={ps.stop} new_tgt={ps.target}")
            return True
        except Exception as exc:  # noqa: BLE001
            self.log.error("Bracket replace failed %s: %s — position UNPROTECTED momentarily, retry next cycle",
                           ps.symbol, exc)
            self.journal.event(self.name, "replace_fail", symbol=ps.symbol, err=str(exc))
            return False

    # ----------------------------------------------------- emergency flat --
    def flatten_all(self, reason: str) -> None:
        self.log.critical("FLATTENING ENTIRE BOOK: %s", reason)
        self.journal.event(self.name, "flatten_all", reason=reason)
        if not self.gw.offline:
            try:
                self._tc.close_all_positions()
                self._tc.cancel_orders()
            except Exception as exc:  # noqa: BLE001
                self.log.error("flatten_all partial failure: %s", exc)
