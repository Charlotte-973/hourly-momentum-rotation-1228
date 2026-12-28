#!/usr/bin/env python3
"""Hourly paper-trading bot for the agent-fun/bars-replay/v1 harness.

Idea in one breath: rank the whole quoted universe by blended momentum,
hold only the strongest handful, rebalance on a slow clock so fees do not
eat the edge, and let hard exits (stop-loss / trailing give-back) run on
every bar in between. A broad-selloff check keeps new money out of a tape
where everything is falling at once, which is where equal-weight
buy-and-hold bleeds most.

Wire contract: newline JSON on stdin (hello, batch..., done), exactly one
reply line per batch on stdout echoing the batch seq. Orders decided on a
bar fill at the next bar's open, so a sell in a reply never funds a buy in
that same reply, and symbols with an order still in flight are left alone
until the fill (or rejection) shows up. Standard library only; no clock,
no randomness, no network -- identical input, byte-identical replies.
"""

import json
import math
import sys

# --- tuning knobs (fractions, not percent) ---------------------------------
# Hourly bars are noisy and every round trip pays fee + slippage, so the
# portfolio only rotates every REBALANCE_EVERY bars; between rotations the
# protective exits are the only orders allowed.
SLOTS = 5                # most names held at once
FIRST_ROTATION = 6       # first tradable offset with a 6h momentum reading
REBALANCE_EVERY = 12     # bars between rotations
ENTRY_BAR = 0.001        # blended score a name must clear to be bought
LATE_ENTRY_BAR = -0.01   # relaxed bar once the trade-count guard kicks in
BASE_WEIGHT = 0.19       # target slice of equity per new position
WEIGHT_CEILING = 0.24    # stay a buffer under the harness 25% cap
EXPOSURE_CEILING = 0.94  # never deploy the last few percent of equity
STOP_LOSS = -0.045       # exit if down this much versus average cost
TRAIL_ARM = 0.03         # trailing exit arms after this much unrealised gain
TRAIL_GIVEBACK = 0.04    # ...and fires after giving back this much
SELLOFF_MEDIAN = -0.02   # median 6h momentum below this blocks new entries
GUARD_RELAX_AT = 44      # tradable offset where the entry bar relaxes
GUARD_FILLER_AT = 54     # tradable offset where filler buys are forced
GUARD_TARGET = 10        # filled + pending orders wanted by then (min is 8)
FILLER_WEIGHT = 0.05     # small slice for guard filler buys
SLIPPAGE_BPS = 60        # tolerance handed to the harness per order


class Tape:
    """Per-symbol memory: close history plus fast/slow EMA trackers."""

    __slots__ = ("closes", "ema_fast", "ema_slow", "peak_gain")

    def __init__(self):
        self.closes = []
        self.ema_fast = None
        self.ema_slow = None
        self.peak_gain = 0.0

    def note_close(self, price):
        self.closes.append(price)
        if len(self.closes) > 96:
            del self.closes[:-96]
        for attr, span in (("ema_fast", 4), ("ema_slow", 12)):
            prev = getattr(self, attr)
            alpha = 2.0 / (span + 1)
            setattr(self, attr, price if prev is None
                    else prev + alpha * (price - prev))

    def momentum(self, hours):
        """Return over the last `hours` bars, using what history exists."""
        if len(self.closes) < 2:
            return 0.0
        back = min(hours, len(self.closes) - 1)
        old = self.closes[-1 - back]
        if old <= 0:
            return 0.0
        return self.closes[-1] / old - 1.0

    def volatility(self):
        """Stdev of hourly log returns over the recent window."""
        window = self.closes[-19:]
        if len(window) < 4:
            return 0.0
        rets = [math.log(window[i] / window[i - 1])
                for i in range(1, len(window))
                if window[i] > 0 and window[i - 1] > 0]
        if len(rets) < 3:
            return 0.0
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return math.sqrt(var)

    def score(self):
        """Blended strength: 6h + 18h momentum plus an EMA trend tilt."""
        trend = 0.0
        if self.ema_fast and self.ema_slow:
            trend = self.ema_fast / self.ema_slow - 1.0
        return self.momentum(6) + 0.5 * self.momentum(18) + 2.0 * trend


class Bot:
    def __init__(self, hello):
        self.warmup = int(hello.get("warmup_bars", 0) or 0)
        caps = hello.get("caps", {})
        self.max_open = int(caps.get("max_open_positions", SLOTS))
        self.max_orders = int(caps.get("max_orders_per_bar", 16))
        self.max_weight = int(caps.get("max_weight_bps", 2500)) / 10000.0
        fees = hello.get("fees", {})
        self.min_notional = int(fees.get("min_notional_quote_units", 0) or 0)
        capital = hello.get("capital", {})
        self.quote_scale = int(capital.get("quote_scale", 6))
        self.scales = {}
        self.tapes = {}
        for entry in hello.get("symbols", []):
            sym = entry["symbol"]
            self.scales[sym] = (int(entry.get("price_scale", 6)),
                                int(entry.get("qty_scale", 6)))
            self.tapes[sym] = Tape()
        self.pending = {}   # client_id -> (symbol, side, notional_units)
        self.filled = 0     # orders the harness has filled so far
        self.sent = 0       # orders sent, for deterministic client ids

    # -- account helpers -----------------------------------------------------
    def position_value(self, sym, qty_units, price):
        _, qty_scale = self.scales.get(sym, (6, 6))
        return qty_units / (10 ** qty_scale) * price

    def gain_vs_cost(self, sym, qty_units, cost_units, price):
        if qty_units <= 0 or cost_units <= 0:
            return 0.0
        _, qty_scale = self.scales.get(sym, (6, 6))
        avg_cost = (cost_units / (10 ** self.quote_scale)) / (
            qty_units / (10 ** qty_scale))
        if avg_cost <= 0:
            return 0.0
        return price / avg_cost - 1.0

    # -- order plumbing ------------------------------------------------------
    def make_order(self, seq, side, sym, amount):
        self.sent += 1
        cid = "o%d-%d-%s" % (seq, self.sent, sym.lower())
        key = "notional_quote_units" if side == "buy" else "qty"
        order = {"side": side, "client_id": cid, "symbol": sym,
                 key: str(int(amount)), "max_slippage_bps": SLIPPAGE_BPS}
        notional = int(amount) if side == "buy" else 0
        self.pending[cid] = (sym, side, notional)
        return order

    def note_fills(self, fills):
        for fill in fills or []:
            self.pending.pop(fill.get("client_id"), None)
            if fill.get("status") == "filled":
                self.filled += 1

    # -- main decision -------------------------------------------------------
    def decide(self, batch):
        seq = int(batch.get("seq", 0))
        self.note_fills(batch.get("fills"))
        prices = {}
        for bar in batch.get("bars", []):
            sym = bar.get("symbol")
            if sym not in self.tapes:
                self.tapes[sym] = Tape()
                self.scales.setdefault(sym, (6, 6))
            price_scale, _ = self.scales[sym]
            price = int(bar.get("c", 0)) / (10 ** price_scale)
            if price > 0:
                prices[sym] = price
                self.tapes[sym].note_close(price)

        offset = seq - self.warmup
        if offset < 0 or not prices:
            return []  # warm-up bars build history; orders would be rejected

        account = batch.get("account", {})
        cash = int(account.get("cash_quote_units", 0))
        equity = int(account.get("equity_quote_units", 0)) or cash
        held = {}
        for pos in account.get("positions", []):
            qty = int(pos.get("qty", 0))
            if qty > 0:
                held[pos["symbol"]] = (qty, int(pos.get("cost_quote_units", 0)))
        for sym, tape in self.tapes.items():
            if sym not in held:
                tape.peak_gain = 0.0

        pending_syms = {sym for sym, _, _ in self.pending.values()}
        pending_buys = [(sym, notional) for sym, side, notional
                        in self.pending.values() if side == "buy"]
        orders = []

        def room():
            return len(orders) < self.max_orders

        # 1) Protective exits, allowed on every bar.
        exiting = set()
        for sym in sorted(held):
            if sym in pending_syms or sym not in prices or not room():
                continue
            qty, cost = held[sym]
            gain = self.gain_vs_cost(sym, qty, cost, prices[sym])
            tape = self.tapes[sym]
            tape.peak_gain = max(tape.peak_gain, gain)
            trailed = (tape.peak_gain >= TRAIL_ARM
                       and gain <= tape.peak_gain - TRAIL_GIVEBACK)
            if gain <= STOP_LOSS or trailed:
                orders.append(self.make_order(seq, "sell", sym, qty))
                exiting.add(sym)

        # 2) Rotation, only on the slow clock (or immediately after a
        #    warm-up, when history is already deep).
        deepest = max((len(t.closes) for t in self.tapes.values()), default=0)
        rotation = (offset == 0 and deepest > 6) or (
            offset >= FIRST_ROTATION
            and (offset - FIRST_ROTATION) % REBALANCE_EVERY == 0)
        ranked = sorted(prices, key=lambda s: (-self.tapes[s].score(), s))
        bar = LATE_ENTRY_BAR if offset >= GUARD_RELAX_AT else ENTRY_BAR
        desired = [s for s in ranked if self.tapes[s].score() > bar][:SLOTS]

        if rotation:
            for sym in sorted(held):
                if (sym not in desired and sym not in exiting
                        and sym not in pending_syms and room()):
                    orders.append(self.make_order(seq, "sell", sym, held[sym][0]))
                    exiting.add(sym)

        # 3) Entries: at a rotation, plus guard filler late in the window.
        mom6 = sorted(self.tapes[s].momentum(6) for s in prices)
        median_mom6 = mom6[len(mom6) // 2] if mom6 else 0.0
        selloff = median_mom6 < SELLOFF_MEDIAN
        guard_short = (offset >= GUARD_FILLER_AT
                       and self.filled + len(self.pending) < GUARD_TARGET)
        want_entries = (rotation and not selloff) or guard_short
        if want_entries and equity > 0:
            slots_cap = min(SLOTS, self.max_open)
            live = {s for s in held if s not in exiting}
            live |= {sym for sym, _ in pending_buys}
            exposure = sum(
                self.position_value(s, held[s][0], prices[s])
                for s in live if s in held and s in prices)
            exposure += sum(n for _, n in pending_buys) / (10 ** self.quote_scale)
            spent = 0
            candidates = desired if rotation and not selloff else ranked
            for sym in candidates:
                if not room() or len(live) >= slots_cap:
                    break
                if sym in live or sym in pending_syms or sym in exiting:
                    continue
                if not guard_short and sym not in desired:
                    continue
                vol = self.tapes[sym].volatility()
                factor = 1.0
                if vol > 0:
                    # Volatility only ever shrinks a slice (floor 0.8x);
                    # a quiet tape must not inflate it past the base weight.
                    factor = min(1.0, max(0.8, 0.015 / vol))
                weight = FILLER_WEIGHT if guard_short and sym not in desired \
                    else BASE_WEIGHT * factor
                notional = int(equity * weight)
                ceiling = int(equity * min(WEIGHT_CEILING, self.max_weight - 0.01))
                notional = min(notional, ceiling)
                headroom = int(equity * EXPOSURE_CEILING
                               - exposure * (10 ** self.quote_scale))
                notional = min(notional, headroom, int(cash * 0.98) - spent)
                if notional < max(self.min_notional, 1):
                    continue
                orders.append(self.make_order(seq, "buy", sym, notional))
                live.add(sym)
                spent += notional
                exposure += notional / (10 ** self.quote_scale)
                if guard_short and self.filled + len(self.pending) >= GUARD_TARGET:
                    break
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch":
            if bot is None:
                bot = Bot({})
            orders = bot.decide(msg)
            reply = {"type": "reply", "seq": int(msg.get("seq", 0)),
                     "orders": orders}
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
