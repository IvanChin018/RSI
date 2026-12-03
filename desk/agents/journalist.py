"""The Journalist — immutable audit trail + performance analytics.

Every decision (signal, ticket, veto, approval, order, exit) is written to
append-only CSVs and a JSONL event stream. Nothing trades without a line in
the journal. This is the desk's memory and its compliance record.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timezone

from desk.core.types import ROOT, Config, now_utc


class Journal:
    def __init__(self, cfg: Config):
        self.dir = os.path.join(ROOT, cfg.get("journal_dir", "journal"))
        os.makedirs(self.dir, exist_ok=True)

    # --------------------------------------------------------- writers -----
    def _append_csv(self, name: str, row: dict, fields: list) -> None:
        path = os.path.join(self.dir, name)
        new = not os.path.exists(path)
        with open(path, "a") as fh:
            if new:
                fh.write(",".join(fields) + "\n")
            vals = []
            for f in fields:
                v = row.get(f, "")
                s = str(v).replace('"', "'").replace(",", ";")
                vals.append(s)
            fh.write(",".join(vals) + "\n")

    def _append_jsonl(self, name: str, obj: dict) -> None:
        with open(os.path.join(self.dir, name), "a") as fh:
            fh.write(json.dumps(obj, default=str) + "\n")

    # ------------------------------------------------------------ API ------
    def event(self, agent: str, kind: str, **kw) -> None:
        self._append_jsonl("events.jsonl", {
            "ts": now_utc().isoformat(), "agent": agent, "kind": kind, **kw})

    def signal(self, sig) -> None:
        self._append_csv("signals.csv", {
            "ts": now_utc().isoformat(), "type": sig.signal_type.value,
            "symbol": sig.symbol, "side": sig.side.value,
            "score": round(sig.score, 3), "atr": round(sig.atr, 2),
            "ref": round(sig.ref_price, 2), "reason": sig.reason},
            ["ts", "type", "symbol", "side", "score", "atr", "ref", "reason"])

    def ticket(self, t, verdict) -> None:
        self._append_csv("tickets.csv", {
            "ts": now_utc().isoformat(), "symbol": t.symbol, "side": t.side.value,
            "qty": t.qty, "entry": round(t.entry_ref, 2), "stop": round(t.stop, 2),
            "target": round(t.target, 2), "conf": round(t.confidence, 3),
            "rr": round(t.rr, 2), "risk_usd": round(t.risk_usd, 2),
            "regime": t.regime.value if t.regime else "",
            "approved": verdict.approved, "verdict": verdict.reason,
            "reasons": " | ".join(t.reasons)},
            ["ts", "symbol", "side", "qty", "entry", "stop", "target", "conf",
             "rr", "risk_usd", "regime", "approved", "verdict", "reasons"])

    def order(self, action: str, symbol: str, side: str, qty, price,
              order_id: str, note: str = "") -> None:
        self._append_csv("orders.csv", {
            "ts": now_utc().isoformat(), "action": action, "symbol": symbol,
            "side": side, "qty": qty, "price": price, "order_id": order_id,
            "note": note},
            ["ts", "action", "symbol", "side", "qty", "price", "order_id", "note"])

    def trade_closed(self, symbol: str, side: str, qty: int, entry: float,
                     exit_: float, reason: str, pnl: float) -> None:
        self._append_csv("trades.csv", {
            "ts": now_utc().isoformat(), "symbol": symbol, "side": side,
            "qty": qty, "entry": round(entry, 2), "exit": round(exit_, 2),
            "pnl": round(pnl, 2), "reason": reason},
            ["ts", "symbol", "side", "qty", "entry", "exit", "pnl", "reason"])

    def equity_mark(self, equity: float, cash: float, exposure_pct: float,
                    drawdown_pct: float) -> None:
        self._append_csv("equity.csv", {
            "ts": now_utc().isoformat(), "equity": round(equity, 2),
            "cash": round(cash, 2), "exposure": round(exposure_pct, 4),
            "drawdown": round(drawdown_pct, 4)},
            ["ts", "equity", "cash", "exposure", "drawdown"])

    # ------------------------------------------------------- analytics -----
    def performance_summary(self) -> dict:
        path = os.path.join(self.dir, "trades.csv")
        if not os.path.exists(path):
            return {"trades": 0}
        rows = [l.split(",") for l in open(path).read().splitlines()[1:]]
        pnls = [float(r[6]) for r in rows if len(r) >= 7]
        if not pnls:
            return {"trades": 0}
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        gross_win = sum(wins)
        gross_loss = abs(sum(losses)) or 1e-9
        eq_curve = [sum(pnls[: i + 1]) for i in range(len(pnls))]
        peak, max_dd = float("-inf"), 0.0
        for v in eq_curve:
            peak = max(peak, v)
            max_dd = max(max_dd, peak - v)
        return {
            "trades": len(pnls),
            "win_rate": round(len(wins) / len(pnls), 3),
            "avg_win": round(gross_win / max(len(wins), 1), 2),
            "avg_loss": round(-gross_loss / max(len(losses), 1), 2),
            "profit_factor": round(gross_win / gross_loss, 2),
            "total_pnl": round(sum(pnls), 2),
            "max_running_dd": round(max_dd, 2),
        }

    def write_report(self) -> str:
        summary = self.performance_summary()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.dir, f"report_{ts}.json")
        with open(path, "w") as fh:
            json.dump({"generated": ts, "performance": summary}, fh, indent=2)
        return path
